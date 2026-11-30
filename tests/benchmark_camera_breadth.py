"""Opt-in multi-category regression on COCO128; never a held-out accuracy claim.

Requires an already downloaded COCO128 directory. A deterministic greedy set
covers every available category, independent of model predictions.
"""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from PIL import Image
from src.camera_detector import CameraDetector
from src.camera_vocabulary import COMMON_CLASSES, canonical_label
from src.postprocess import calculate_iou


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT/'outputs/camera_breadth.json')
    parser.add_argument('--threads', type=int, default=4, help='Local CPU evaluation threads')
    args = parser.parse_args()
    import torch
    torch.set_num_threads(args.threads)
    annotations = {}
    for path in sorted((args.dataset/'labels/train2017').glob('*.txt')):
        annotations[path.stem] = [list(map(float, line.split())) for line in path.read_text().splitlines()]
    if not annotations:
        parser.error('No COCO128 annotations found')
    labels = {key:{int(row[0]) for row in rows} for key,rows in annotations.items()}
    remaining = set().union(*labels.values())
    selected = []
    while remaining:
        key = max(labels, key=lambda k: len(labels[k]&remaining))
        selected.append(key)
        remaining -= labels.pop(key)
    detector = CameraDetector()
    reports = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for key in selected:
        image = Image.open(args.dataset/'images/train2017'/f'{key}.jpg').convert('RGB')
        image.thumbnail((640,480))
        expected = []
        for cls,x,y,w,h in annotations[key]:
            expected.append(dict(label=canonical_label(COMMON_CLASSES[int(cls)],['__all__']),
                bbox=[(x-w/2)*image.width,(y-h/2)*image.height,(x+w/2)*image.width,(y+h/2)*image.height],
                size='small' if w*h*image.width*image.height<32**2 else 'medium' if w*h*image.width*image.height<96**2 else 'large'))
        started = time.monotonic()
        detections = detector.predict_targets(image,['__all__'],.25)
        available = set(range(len(detections)))
        for item in expected:
            score,index = max(((calculate_iou(item['bbox'], detections[i]['bbox']),i)
                for i in available if item['label']==detections[i]['label']),default=(0,None))
            item.update(iou=score,matched=score>=.5)
            if item['matched']:
                available.remove(index)
        report = dict(image=f'{key}.jpg',elapsed=time.monotonic()-started,expected=expected,
                      detections=detections,unmatched=len(available))
        reports.append(report)
        # Write after every frame so interruption never discards evidence.
        args.output.write_text(json.dumps(dict(note='COCO128 development regression, not held-out accuracy.',
            selected=selected,complete=len(reports)==len(selected),cases=reports),indent=2),encoding='utf-8')
        print(json.dumps(dict(completed=len(reports),total=len(selected),image=report['image'],
            matched=sum(x['matched'] for x in expected),expected=len(expected),
            unmatched=len(available),elapsed=report['elapsed'])),flush=True)


if __name__ == '__main__':
    main()
