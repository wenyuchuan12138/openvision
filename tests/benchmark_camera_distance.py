"""Distance benchmark for construction PPE and general multi-category camera detection."""
import argparse
import json
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.far_range_benchmark import evaluate_by_pixel_height, simulate_distance_frame

CONSTRUCTION_PPE_URL = 'https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip'
CONSTRUCTION_PPE_CLASSES = {0: 'helmet', 2: 'safety vest', 6: 'person', 7: 'head'}


def download_construction_ppe(target_dir):
    """Download official Ultralytics construction-ppe dataset (research/eval only; not committed)."""
    target_dir = Path(target_dir)
    if (target_dir / 'images/test').is_dir():
        return target_dir
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    archive = target_dir.parent / 'construction-ppe.zip'
    if not archive.is_file():
        print(f'Downloading {CONSTRUCTION_PPE_URL} -> {archive} ...', flush=True)
        urllib.request.urlretrieve(CONSTRUCTION_PPE_URL, archive)
    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():
            dest = (target_dir.parent / member.filename).resolve()
            if not dest.is_relative_to(target_dir.parent.resolve()):
                raise ValueError('Unsafe path in archive')
        zf.extractall(target_dir.parent)
    return target_dir


def load_yolo_split(dataset_dir, split='test', class_map=None, limit=30):
    class_map = class_map or CONSTRUCTION_PPE_CLASSES
    img_dir = Path(dataset_dir) / 'images' / split
    lbl_dir = Path(dataset_dir) / 'labels' / split
    items = []
    if not img_dir.is_dir():
        return items
    for img_path in sorted(img_dir.glob('*.*'))[:limit]:
        lbl_path = lbl_dir / (img_path.stem + '.txt')
        if not lbl_path.is_file():
            continue
        with Image.open(img_path) as im:
            rgb = im.convert('RGB').copy()
        w, h = rgb.size
        refs = []
        for line in lbl_path.read_text(encoding='utf-8').splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            cid = int(parts[0])
            if cid not in class_map:
                continue
            cx, cy, bw, bh = map(float, parts[1:5])
            refs.append({
                'label': class_map[cid],
                'bbox': [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h],
            })
        if refs:
            items.append((img_path.name, rgb, refs))
    return items


def load_builtin_cases():
    cases_path = ROOT / 'data/evaluation_general/camera_cases.json'
    raw = json.loads(cases_path.read_text(encoding='utf-8'))
    grouped = {}
    for entry in raw:
        grouped.setdefault(entry['image'], []).extend(
            {'label': r['label'], 'bbox': r['bbox']} for r in entry.get('expected', [])
        )
    items = []
    for rel, refs in grouped.items():
        if not refs:
            continue
        path = ROOT / rel
        if path.is_file():
            with Image.open(path) as im:
                items.append((Path(rel).name, im.convert('RGB').copy(), refs))
    return items


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('construction', 'general', 'both'), default='both')
    parser.add_argument('--distances', type=float, nargs='+', default=[5.0, 10.0, 15.0, 20.0])
    parser.add_argument('--canvas', default='1920x1080', help='Simulated sensor WxH, e.g. 1920x1080 or 1280x720')
    parser.add_argument('--transfer', default='远距离（1600）')
    parser.add_argument('--ppe-dir', type=Path, default=ROOT / '.runtime/datasets/construction-ppe')
    parser.add_argument('--download-public', action='store_true')
    parser.add_argument('--limit', type=int, default=16)
    parser.add_argument('--threshold', type=float, default=0.25)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/camera_distance_baseline.json')
    args = parser.parse_args()

    cw, ch = (int(v) for v in args.canvas.lower().split('x', 1))
    max_w = 480 if '480' in args.transfer else 640 if '640' in args.transfer else 960 if '960' in args.transfer else 1600
    report = {'canvas': [cw, ch], 'transfer': args.transfer, 'distances': args.distances, 'modes': {}}

    def resize_like_browser(frame):
        scale = min(1.0, max_w / frame.width, (max_w * 0.75) / frame.height)
        if scale >= 1.0:
            return frame, 1.0
        nw, nh = max(1, round(frame.width * scale)), max(1, round(frame.height * scale))
        return frame.resize((nw, nh), Image.Resampling.BILINEAR), scale

    if args.mode in ('construction', 'both'):
        if args.download_public:
            download_construction_ppe(args.ppe_dir)
        sources = load_yolo_split(args.ppe_dir, 'test', limit=args.limit)
        if not sources:
            sources = [item for item in load_builtin_cases()
                       if any(r['label'] in ('helmet', 'safety vest') for r in item[2])]
        from src.camera_construction import inspect_frame
        samples_by_d = {}
        for d in args.distances:
            bucket = []
            for name, img, refs in sources:
                canvas, proj_refs, _ = simulate_distance_frame(img, refs, d, canvas_size=(cw, ch))
                sent, scale = resize_like_browser(canvas)
                t0 = time.perf_counter()
                out = inspect_frame(sent, args.threshold, far_range=max_w > 960, details=True)
                elapsed = (time.perf_counter() - t0) * 1000.0
                boxes = out[2] if len(out) >= 3 and out[2] is not None else []
                preds = [{**b, 'bbox': [v / scale for v in b['bbox']]} for b in boxes]
                eval_refs = [r for r in proj_refs if r['label'] in ('person', 'helmet', 'safety vest')]
                bucket.append({'name': f'{name}@{d}m', 'references': eval_refs,
                               'predictions': preds, 'latency_ms': elapsed})
            samples_by_d[f'{d:g}m'] = evaluate_by_pixel_height(bucket)
        report['modes']['construction'] = samples_by_d

    if args.mode in ('general', 'both'):
        sources = load_builtin_cases()[:args.limit]
        from src.camera_detector import get_camera_detector
        detector = get_camera_detector()
        samples_by_d = {}
        for d in args.distances:
            bucket = []
            for name, img, refs in sources:
                targets = sorted({r['label'] for r in refs})
                canvas, proj_refs, _ = simulate_distance_frame(img, refs, d, canvas_size=(cw, ch))
                sent, scale = resize_like_browser(canvas)
                t0 = time.perf_counter()
                raw_preds = detector.predict_targets(sent, targets, conf=args.threshold, far_range=max_w > 960)
                elapsed = (time.perf_counter() - t0) * 1000.0
                preds = [{**b, 'bbox': [v / scale for v in b['bbox']]} for b in raw_preds]
                bucket.append({'name': f'{name}@{d}m', 'references': proj_refs,
                               'predictions': preds, 'latency_ms': elapsed})
            samples_by_d[f'{d:g}m'] = evaluate_by_pixel_height(bucket)
        report['modes']['general'] = samples_by_d

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Saved distance benchmark report to {args.output}')


if __name__ == '__main__':
    main()
