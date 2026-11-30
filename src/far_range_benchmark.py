"""Optical distance simulation and pixel-height binned evaluation for live camera."""
import io
import math
from PIL import Image, ImageFilter
from src.postprocess import calculate_iou

HEIGHT_BINS = (
    ('tiny_lt_12', 0., 12.),
    ('far_12_24', 12., 24.),
    ('mid_far_24_48', 24., 48.),
    ('medium_48_96', 48., 96.),
    ('near_ge_96', 96., float('inf')),
)

TYPICAL_OBJECT_METERS = {
    'person': 1.70,
    'safety vest': 0.55,
    'helmet': 0.24,
    'head': 0.24,
    'car': 1.55,
    'bus': 3.10,
    'truck': 2.80,
    'cup': 0.14,
    'cell phone': 0.15,
}


def pixels_per_meter(distance_m, width_px=1920, hfov_deg=70.0):
    """Project 1 meter at distance_m onto a rectilinear camera of width_px."""
    if distance_m <= 0 or width_px <= 0 or not 10.0 <= hfov_deg <= 150.0:
        raise ValueError('Invalid optical parameters')
    span_m = 2.0 * float(distance_m) * math.tan(math.radians(hfov_deg / 2.0))
    return float(width_px) / span_m


def expected_pixel_height(label_or_meters, distance_m, width_px=1920, hfov_deg=70.0):
    meters = (TYPICAL_OBJECT_METERS[label_or_meters]
              if isinstance(label_or_meters, str) else float(label_or_meters))
    return meters * pixels_per_meter(distance_m, width_px=width_px, hfov_deg=hfov_deg)


def height_bin_name(height_px):
    for name, low, high in HEIGHT_BINS:
        if low <= height_px < high:
            return name
    return HEIGHT_BINS[-1][0]


def simulate_distance_frame(
    image,
    annotations,
    distance_m,
    canvas_size=(1920, 1080),
    hfov_deg=70.0,
    reference_label='person',
    reference_meters=1.70,
    blur_radius=0.5,
    jpeg_quality=85,
):
    """Scale a labeled image onto a fixed webcam canvas to approximate distance_m."""
    if distance_m <= 0:
        raise ValueError('distance_m must be positive')
    cw, ch = int(canvas_size[0]), int(canvas_size[1])
    source = image.convert('RGB')
    ref_heights = sorted(
        b[3] - b[1] for a in annotations
        if a.get('label') == reference_label for b in [a['bbox']] if b[3] > b[1]
    )
    target_person_px = expected_pixel_height(reference_meters, distance_m, width_px=cw, hfov_deg=hfov_deg)
    if ref_heights:
        median_h = ref_heights[len(ref_heights) // 2]
        scale = target_person_px / max(median_h, 1.0)
    else:
        # Fallback when no reference person is present: treat full image height as ~2.4m at 3m.
        base_ppm = source.height / 2.4
        scale = pixels_per_meter(distance_m, width_px=cw, hfov_deg=hfov_deg) / max(base_ppm, 1.0)
    scale = min(scale, cw / max(source.width, 1), ch / max(source.height, 1))
    nw = max(4, int(round(source.width * scale)))
    nh = max(4, int(round(source.height * scale)))
    resized = source.resize((nw, nh), Image.Resampling.BICUBIC)
    canvas = Image.new('RGB', (cw, ch), (118, 122, 126))
    ox = (cw - nw) // 2
    oy = (ch - nh) // 2
    canvas.paste(resized, (ox, oy))
    if blur_radius and blur_radius > 0:
        canvas = canvas.filter(ImageFilter.GaussianBlur(radius=float(blur_radius)))
    if jpeg_quality is not None:
        buf = io.BytesIO()
        canvas.save(buf, format='JPEG', quality=int(jpeg_quality))
        buf.seek(0)
        with Image.open(buf) as decoded:
            canvas = decoded.convert('RGB').copy()
    projected = []
    for item in annotations:
        x1, y1, x2, y2 = item['bbox']
        box = [ox + x1 * scale, oy + y1 * scale, ox + x2 * scale, oy + y2 * scale]
        if box[2] > box[0] and box[3] > box[1]:
            projected.append({
                **item,
                'bbox': [round(v, 2) for v in box],
                'height_px': round(box[3] - box[1], 2),
                'bin': height_bin_name(box[3] - box[1]),
            })
    return canvas, projected, {'scale': round(scale, 5), 'offset': [ox, oy], 'scaled_size': [nw, nh]}


def match_predictions(predictions, references, iou_threshold=0.5):
    """Greedy one-to-one same-label matching sorted by prediction score."""
    ordered = sorted(enumerate(predictions), key=lambda p: float(p[1].get('score', 0.0)), reverse=True)
    used_refs = set()
    matched_preds = set()
    pairs = []
    for pred_idx, pred in ordered:
        best_idx, best_iou = None, float(iou_threshold)
        for ref_idx, ref in enumerate(references):
            if ref_idx in used_refs or pred.get('label') != ref.get('label'):
                continue
            iou = calculate_iou(pred['bbox'], ref['bbox'])
            if iou >= best_iou:
                best_idx, best_iou = ref_idx, iou
        if best_idx is not None:
            used_refs.add(best_idx)
            matched_preds.add(pred_idx)
            pairs.append({'pred_index': pred_idx, 'ref_index': best_idx, 'iou': round(best_iou, 4)})
    return pairs, used_refs, matched_preds


def evaluate_by_pixel_height(samples, iou_threshold=0.5):
    """Aggregate recall per pixel-height bin and unmatched prediction counts."""
    bins = {name: {'matched': 0, 'total': 0, 'recall': None} for name, _, _ in HEIGHT_BINS}
    by_label = {}
    unmatched_predictions = 0
    total_predictions = 0
    latencies = []
    for sample in samples:
        refs = sample.get('references') or []
        preds = sample.get('predictions') or []
        if sample.get('latency_ms') is not None:
            latencies.append(float(sample['latency_ms']))
        _, used_refs, matched_preds = match_predictions(preds, refs, iou_threshold=iou_threshold)
        total_predictions += len(preds)
        unmatched_predictions += len(preds) - len(matched_preds)
        for idx, ref in enumerate(refs):
            h = ref['bbox'][3] - ref['bbox'][1]
            bname = height_bin_name(h)
            bins[bname]['total'] += 1
            label = ref['label']
            by_label.setdefault(label, {'matched': 0, 'total': 0})
            by_label[label]['total'] += 1
            if idx in used_refs:
                bins[bname]['matched'] += 1
                by_label[label]['matched'] += 1
    for stats in bins.values():
        if stats['total'] > 0:
            stats['recall'] = round(stats['matched'] / stats['total'], 4)
    for stats in by_label.values():
        stats['recall'] = round(stats['matched'] / stats['total'], 4) if stats['total'] else None
    latencies.sort()
    def percentile(p):
        if not latencies:
            return None
        idx = min(len(latencies) - 1, max(0, math.ceil(p * len(latencies)) - 1))
        return round(latencies[idx], 2)
    total_refs = sum(v['total'] for v in bins.values())
    total_matched = sum(v['matched'] for v in bins.values())
    return {
        'iou_threshold': iou_threshold,
        'sample_count': len(samples),
        'matched_total': total_matched,
        'reference_total': total_refs,
        'overall_recall': round(total_matched / total_refs, 4) if total_refs else None,
        'total_predictions': total_predictions,
        'unmatched_predictions': unmatched_predictions,
        'unmatched_per_frame': round(unmatched_predictions / len(samples), 3) if samples else 0.0,
        'latency_ms': {'p50': percentile(0.50), 'p95': percentile(0.95)},
        'height_bins': bins,
        'by_label': by_label,
    }
