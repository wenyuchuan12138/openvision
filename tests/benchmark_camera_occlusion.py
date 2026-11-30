"""Paired clean/20%-covered object checks, selected independently of predictions."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from PIL import Image, ImageDraw
from src.camera_detector import CameraDetector
from src.camera_vocabulary import COMMON_CLASSES, canonical_label
from src.postprocess import calculate_iou

CATEGORIES = ('cell phone', 'laptop', 'scissors', 'book', 'bottle', 'chair', 'backpack', 'cat')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT/'outputs/camera_occlusion.json')
    args = parser.parse_args()
    import torch
    torch.set_num_threads(4)
    selected = {}
    for path in sorted((args.dataset/'labels/train2017').glob('*.txt')):
        for line in path.read_text().splitlines():
            cls,x,y,w,h = map(float,line.split())
            label = COMMON_CLASSES[int(cls)]
            # Visually reviewed: this COCO "phone" is a handheld game console.
            # Keep the exclusion explicit; do not grade phone recognition on it.
            if label == 'cell phone' and path.stem == '000000000387':
                continue
            if label in CATEGORIES and w*h > selected.get(label, (0,))[0]:
                selected[label] = (w*h,path.stem,x,y,w,h)
    if set(selected) != set(CATEGORIES):
        parser.error('Dataset must contain all evaluation categories')
    detector = CameraDetector()
    reports = []
    args.output.parent.mkdir(parents=True,exist_ok=True)
    for label in CATEGORIES:
        _,key,x,y,w,h = selected[label]
        image = Image.open(args.dataset/'images/train2017'/f'{key}.jpg').convert('RGB')
        image.thumbnail((640,480))
        box = [(x-w/2)*image.width,(y-h/2)*image.height,(x+w/2)*image.width,(y+h/2)*image.height]
        for fraction in (0,.2):
            frame = image.copy()
            if fraction:
                x1,y1,x2,y2 = box
                ImageDraw.Draw(frame).rectangle((x1,y2-(y2-y1)*fraction,x2,y2),fill=(100,100,100))
            started = time.monotonic()
            found = detector.predict_targets(frame,[label],.25)
            score = max((calculate_iou(box,d['bbox']) for d in found
                         if d['label']==canonical_label(label,[label])),default=0)
            report = dict(image=f'{key}.jpg',label=label,covered=fraction,reference=box,
                          iou=score,matched=score>=.5,detections=found,elapsed=time.monotonic()-started)
            reports.append(report)
            args.output.write_text(json.dumps(dict(note='Synthetic occlusion, specified-target mode; not real video. COCO phone in image 387 excluded after visual review: handheld game console.',
                complete=len(reports)==2*len(CATEGORIES),cases=reports),indent=2),encoding='utf-8')
            print(json.dumps({k:v for k,v in report.items() if k not in ('detections','reference')}),flush=True)


if __name__ == '__main__':
    main()
