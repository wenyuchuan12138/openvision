"""Grounded camera detection with bounded prompts, exact labels, and far-range tiling."""
from functools import lru_cache
import os
from pathlib import Path
from PIL import Image
from src.execution_context import MODEL_LOCK
from src.camera_vocabulary import COMMON_CLASSES, prompts_for, canonical_label
from src.focus_enhancer import enhance_focus_crop, greedy_nmm, sahi_slice_regions
from src.postprocess import nms_by_label, calculate_iou, duplicate_box, label_key
from src.sliced_detection import merge_slice_detections, tile_regions


def magnify_focus_crop(crop, boost='sr_sahi'):
    enhanced, cfg, _ = enhance_focus_crop(crop, boost=boost)
    return enhanced, cfg


def merge_detections(primary, supplementary):
    """Fill uncovered objects without comparing uncalibrated model scores."""
    result = nms_by_label(primary)
    for item in sorted(supplementary, key=lambda d: d['score'], reverse=True):
        if not any(duplicate_box(item['bbox'], other['bbox'])
                   if label_key(item['label']) == label_key(other['label']) else
                   calculate_iou(item['bbox'], other['bbox']) > .75 for other in result):
            result.append(item)
    return result


def gate_small_candidates(grounded, fast, conf, previous_candidates=()):
    """Accept sub-threshold small boxes only when dual-model or two-step corroborated."""
    confirmed = [d for d in grounded if d['score'] >= conf]
    fast_confirmed = [d for d in fast if d['score'] >= conf]
    confirmed = merge_detections(confirmed, fast_confirmed)

    sub_grounded = [d for d in grounded if d['score'] < conf]
    sub_fast = [d for d in fast if d['score'] < conf]
    corroborated = []
    for item in sub_grounded + sub_fast:
        box = item['bbox']
        if min(box[2] - box[0], box[3] - box[1]) > 48:
            continue  # Large objects do not need sub-threshold relaxation.
        dual_agree = (
            any(o['label'] == item['label'] and calculate_iou(box, o['bbox']) >= .40
                for o in (fast if item in sub_grounded else grounded))
        )
        temporal_agree = any(
            o['label'] == item['label'] and calculate_iou(box, o['bbox']) >= .35
            for o in previous_candidates
        )
        if dual_agree or temporal_agree:
            corroborated.append(item)
    next_memory = [dict(d) for d in (sub_grounded + sub_fast)[:32]]
    return merge_detections(confirmed, corroborated), next_memory


class CameraDetector:
    supports_far_range = True

    def __init__(self, detector=None, image_size=800, use_fast=None):
        self.use_fast = detector is None if use_fast is None else use_fast
        if detector is None:
            from src.model_providers import get_detector
            detector = get_detector()
        self.detector = detector
        self.model = detector.model
        self.processor = detector.processor
        self.image_size = image_size
        self.default_classes = COMMON_CLASSES
        self.fast_model = None
        self.fast_prompts = None
        self._tile_cursor = 0
        self._recent_subthreshold = []
        self._recent_key = None

    def _fast_targets(self, image, targets, conf, imgsz=640):
        if self.fast_model is None:
            root = Path(__file__).resolve().parents[1]
            os.environ.setdefault('YOLO_CONFIG_DIR', str(root/'.runtime/yolo'))
            os.environ.setdefault('YOLO_AUTOINSTALL', 'false')
            (root/'.runtime/yolo').mkdir(parents=True, exist_ok=True)
            from ultralytics import YOLOWorld
            weights = root/'.runtime/models/yolov8s-worldv2.pt'
            weights.parent.mkdir(parents=True, exist_ok=True)
            self.fast_model = YOLOWorld(str(weights)).to(self.detector.device)
        requested = set(prompts_for(list(targets), self.default_classes))
        prompts = tuple(dict.fromkeys((*prompts_for(['__all__'], self.default_classes), *sorted(requested))))
        if prompts != self.fast_prompts:
            self.fast_model.set_classes(list(prompts))
            self.fast_prompts = prompts
        result = self.fast_model.predict(image, conf=float(conf), imgsz=int(imgsz),
                                        iou=.5, agnostic_nms=False, verbose=False)[0]
        found = [dict(bbox=row[:4], score=row[4], label=canonical_label(result.names[int(row[5])], targets))
                 for row in result.boxes.data.cpu().tolist() if result.names[int(row[5])] in requested]
        return nms_by_label(found, iou_threshold=.5)

    @lru_cache(maxsize=16)
    def _batches(self, labels):
        # Grounding DINO has a 256-token text limit. Pack whole category names;
        # never silently truncate the tail of an all-object scan.
        batches, current = [], []
        for label in labels:
            candidate = '. '.join([*current, label])+'.'
            if len(self.processor.tokenizer(candidate)['input_ids']) > 200:
                if not current:
                    raise ValueError('物体名称过长，请使用简短的类别名称。')
                batches.append(current)
                current = []
                if len(self.processor.tokenizer(label+'.')['input_ids']) > 200:
                    raise ValueError('物体名称过长，请使用简短的类别名称。')
            current.append(label)
        if current:
            batches.append(current)
        result = []
        for group in batches:
            text = '. '.join(group)+'.'
            offsets = self.processor.tokenizer(text, return_offsets_mapping=True)['offset_mapping']
            spans, start = [], 0
            for label in group:
                end = start+len(label)
                spans.append([i for i, (a, b) in enumerate(offsets) if b > start and a < end])
                start = end+2
            result.append((group, text, spans))
        return result

    def _next_tiles(self, width, height, tile_size=640, tiles_per_step=2):
        regions = tile_regions(width, height, size=tile_size, overlap=.2, max_tiles=25)
        if len(regions) <= 1 or tiles_per_step <= 0:
            return []
        count = min(int(tiles_per_step), len(regions))
        start = self._tile_cursor % len(regions)
        self._tile_cursor = (start + count) % len(regions)
        return [regions[(start + i) % len(regions)] for i in range(count)]

    def _map_tile_boxes(self, items, region, image_size):
        left, top, right, bottom = region
        width, height = image_size
        mapped = []
        for item in items:
            x1, y1, x2, y2 = item['bbox']
            if ((left and x1 <= 2) or (top and y1 <= 2) or
                    (right < width and x2 >= right - left - 2) or
                    (bottom < height and y2 >= bottom - top - 2)):
                continue
            box = [max(left, left + x1), max(top, top + y1),
                   min(right, left + x2), min(bottom, top + y2)]
            if box[2] > box[0] and box[3] > box[1]:
                mapped.append({**item, 'bbox': box})
        return mapped

    def _map_sahi_slice(self, items, region):
        left, top, right, bottom = region
        mapped = []
        for item in items:
            x1, y1, x2, y2 = item['bbox']
            box = [max(left, left + x1), max(top, top + y1),
                   min(right, left + x2), min(bottom, top + y2)]
            if (box[2] - box[0]) >= 3.0 and (box[3] - box[1]) >= 3.0:
                mapped.append({**item, 'bbox': box})
        return mapped

    def predict_focus_region(self, focus_crop, focus_box, frame_size, targets, conf, boost='sr_sahi'):
        """Run Swin2SR super-resolution + SAHI overlapping slice + GreedyNMM (IOS) on boxed zone."""
        on_cuda = str(getattr(getattr(self, 'detector', None), 'device', 'cpu')).startswith('cuda')
        is_all = list(targets) == ['__all__']
        magnified, cfg, _ = enhance_focus_crop(focus_crop, boost=boost)
        deep_conf = max(.11, round(float(conf) * cfg['conf_factor'], 4))

        # On CPU with all-object scan, multi-batch GroundingDINO at 1024px takes >4s per pass;
        # use high-res YOLO-World on CPU '__all__' while running full dual-model on CUDA or targeted queries.
        if not on_cuda and is_all and self.use_fast:
            grounded = []
            fast = self._fast_targets(magnified, targets, deep_conf, imgsz=960)
        else:
            short_edge = max(self.image_size, 960) if on_cuda else min(self.image_size, 800)
            long_edge = 1440 if on_cuda else 1120
            grounded = self._grounded_targets(
                magnified, targets, deep_conf, shortest_edge=short_edge, longest_edge=long_edge
            )
            fast = self._fast_targets(magnified, targets, deep_conf, imgsz=960 if on_cuda else 640) if self.use_fast else []
        candidates = list(merge_detections(grounded, fast))

        # Only run SAHI sub-slices when the native crop is wide enough to contain multiple distinct sub-regions
        # (slicing an already-small <320px box after upscaling only re-slices interpolated pixels and adds latency).
        need_subtiles = (
            cfg['subtile']
            and (focus_crop.width > 320 or focus_crop.height > 320)
            and (magnified.width > cfg['tile_size'] * 1.15 or magnified.height > cfg['tile_size'] * 1.15)
            and (on_cuda or cfg['key'] == 'ultra_sr')
        )
        if need_subtiles:
            max_slices = (6 if cfg['key'] == 'ultra_sr' else 4) if on_cuda else 2
            sub_g, sub_f = [], []
            for region in sahi_slice_regions(
                magnified.width, magnified.height,
                slice_size=cfg['tile_size'], overlap_ratio=cfg['overlap'], max_slices=max_slices,
            ):
                sub = magnified.crop(region)
                if not is_all or not self.use_fast:
                    sub_g.extend(self._map_sahi_slice(
                        self._grounded_targets(
                            sub, targets, deep_conf,
                            shortest_edge=800 if on_cuda else 640,
                            longest_edge=1200 if on_cuda else 960,
                        ),
                        region,
                    ))
                if self.use_fast:
                    sub_f.extend(self._map_sahi_slice(
                        self._fast_targets(sub, targets, deep_conf, imgsz=640),
                        region,
                    ))
            candidates.extend(merge_detections(sub_g, sub_f))

        merged = greedy_nmm(candidates, match_threshold=.5, match_metric='IOS')

        fw, fh = frame_size
        fx1, fy1, fx2, fy2 = focus_box
        ox, oy = fx1 * fw, fy1 * fh
        rw, rh = (fx2 - fx1) * fw, (fy2 - fy1) * fh
        mw, mh = max(1, magnified.width), max(1, magnified.height)
        projected = []
        for item in merged:
            bx1, by1, bx2, by2 = item['bbox']
            # Discard tiny fragments clipped right against user crop edges unless box spans half of crop
            if ((fx1 > .01 and bx1 <= 1.5 and (bx2 - bx1) < mw * .5) or
                    (fy1 > .01 and by1 <= 1.5 and (by2 - by1) < mh * .5) or
                    (fx2 < .99 and bx2 >= mw - 1.5 and (bx2 - bx1) < mw * .5) or
                    (fy2 < .99 and by2 >= mh - 1.5 and (by2 - by1) < mh * .5)):
                continue
            box = [
                max(0., ox + bx1 * (rw / mw)),
                max(0., oy + by1 * (rh / mh)),
                min(float(fw), ox + bx2 * (rw / mw)),
                min(float(fh), oy + by2 * (rh / mh)),
            ]
            if box[2] - box[0] >= 2.5 and box[3] - box[1] >= 2.5:
                projected.append({
                    **item,
                    'bbox': box,
                    'detail': f"框选强度识别（{cfg['method_tag']}）",
                })
        return greedy_nmm(projected, match_threshold=.5, match_metric='IOS')

    def predict_targets(self, image, targets, conf, far_range=False, tiles_per_step=4,
                        focus_box=None, focus_image=None, focus_boost='sr_sahi'):
        conf = float(conf)
        with MODEL_LOCK:
            if not far_range:
                primary = self._grounded_targets(image, targets, conf)
                base_result = (primary if not self.use_fast
                               else merge_detections(primary, self._fast_targets(image, targets, conf)))
            else:
                key = tuple(targets)
                if key != self._recent_key:
                    self._recent_subthreshold = []
                    self._recent_key = key
                relaxed = max(.18, round(conf * .78, 4))
                grounded_full = self._grounded_targets(
                    image, targets, relaxed, shortest_edge=max(self.image_size, 1024), longest_edge=1600
                )
                fast_full = self._fast_targets(image, targets, relaxed, imgsz=1280) if self.use_fast else []
                full_merged, next_mem = gate_small_candidates(
                    grounded_full, fast_full, conf, self._recent_subthreshold
                )

                tiles = self._next_tiles(image.width, image.height, tile_size=640, tiles_per_step=tiles_per_step)
                tile_grounded, tile_fast = [], []
                for region in tiles:
                    crop = image.crop(region)
                    if list(targets) != ['__all__'] or not self.use_fast:
                        raw_g = self._grounded_targets(crop, targets, relaxed, shortest_edge=800, longest_edge=1333)
                        tile_grounded.extend(self._map_tile_boxes(raw_g, region, image.size))
                    if self.use_fast:
                        raw_f = self._fast_targets(crop, targets, relaxed, imgsz=640)
                        tile_fast.extend(self._map_tile_boxes(raw_f, region, image.size))

                if tile_grounded or tile_fast:
                    tile_merged, tile_mem = gate_small_candidates(
                        tile_grounded, tile_fast, conf, self._recent_subthreshold
                    )
                    next_mem = (next_mem + tile_mem)[:32]
                    self._recent_subthreshold = next_mem
                    base_result = merge_slice_detections(
                        sorted(tile_merged, key=lambda d: d['score'], reverse=True), primary=full_merged
                    )
                else:
                    self._recent_subthreshold = next_mem
                    base_result = full_merged

            if focus_box is not None:
                fx1, fy1, fx2, fy2 = focus_box
                crop = focus_image if focus_image is not None else image.crop((
                    max(0, round(fx1 * image.width)),
                    max(0, round(fy1 * image.height)),
                    min(image.width, round(fx2 * image.width)),
                    min(image.height, round(fy2 * image.height)),
                ))
                if crop.width >= 8 and crop.height >= 8:
                    deep_found = self.predict_focus_region(
                        crop, focus_box, image.size, targets, conf, boost=focus_boost
                    )
                    base_result = merge_slice_detections(
                        sorted(deep_found, key=lambda d: d['score'], reverse=True), primary=base_result
                    )
                    base_result = greedy_nmm(base_result, match_threshold=.5, match_metric='IOS')
            return base_result

    def _grounded_targets(self, image, targets, conf, shortest_edge=None, longest_edge=1333):
        import torch
        shortest_edge = self.image_size if shortest_edge is None else int(shortest_edge)
        requested = tuple(prompts_for(list(targets), self.default_classes))
        # Competing scene categories help distinguish an object from its wearer
        # or background. Requested phrases come first and are never truncated.
        labels = requested if list(targets) == ['__all__'] else tuple(dict.fromkeys(
            (*requested, *prompts_for(list(self.default_classes)))))
        detections = []
        with MODEL_LOCK, torch.inference_mode():
            for group, text, spans in self._batches(labels):
                if not any(label in requested for label in group):
                    continue
                inputs = self.processor(images=image, text=text, return_tensors='pt',
                    size={'shortest_edge': shortest_edge, 'longest_edge': int(longest_edge)}).to(self.detector.device)
                output = self.model(**inputs)
                probabilities = output.logits[0].sigmoid()
                # Score complete phrases, not token fragments or joined labels.
                scores = torch.stack([probabilities[:, span].mean(-1) for span in spans], dim=-1)
                confidence, classes = scores.max(-1)
                keep = confidence >= float(conf)
                for score, cls, box in zip(confidence[keep].tolist(), classes[keep].tolist(),
                                           output.pred_boxes[0][keep].tolist()):
                    if group[cls] not in requested:
                        continue
                    x, y, w, h = box
                    bbox = [max(0, (x-w/2)*image.width), max(0, (y-h/2)*image.height),
                            min(image.width, (x+w/2)*image.width), min(image.height, (y+h/2)*image.height)]
                    if bbox[2] > bbox[0] and bbox[3] > bbox[1]:
                        detections.append(dict(bbox=bbox, score=score,
                            label=canonical_label(group[cls], targets)))
        detections = nms_by_label(detections, iou_threshold=.5)
        kept = []
        for item in sorted(detections, key=lambda d: d['score'], reverse=True):
            if not any(calculate_iou(item['bbox'], other['bbox']) > .85 for other in kept):
                kept.append(item)
        return kept


@lru_cache(maxsize=1)
def get_camera_detector():
    return CameraDetector()
