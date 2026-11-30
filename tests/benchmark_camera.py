"""Opt-in real camera-model evaluation. Keeps misses and false positives visible."""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from PIL import Image
from src.camera_detector import CameraDetector
from src.camera_vocabulary import camera_plan
from src.postprocess import calculate_iou


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cases', type=Path, default=ROOT / 'data/evaluation_general/camera_cases.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/camera_generalization.json')
    parser.add_argument('--model-id', help='Compare another Grounding DINO checkpoint')
    parser.add_argument('--image-size', type=int, choices=(640,800,960,1280), default=800)
    args = parser.parse_args()
    dataset = json.loads(args.cases.read_text(encoding='utf-8'))
    if args.model_id:
        from src.detector import GroundingDINODetector
        detector = CameraDetector(GroundingDINODetector(args.model_id), image_size=args.image_size)
    else:
        detector = CameraDetector(image_size=args.image_size)
    reports = []
    for case in dataset['cases']:
        with Image.open(ROOT / case['image']) as source:
            image = source.convert('RGB')
        width, height = image.size
        image.thumbnail((640, 480))
        expected = [[v * (image.width/width if i%2==0 else image.height/height)
                     for i,v in enumerate(box)] for box in case['boxes']]
        started = time.monotonic()
        detections = detector.predict_targets(image, camera_plan(case['query']).targets, .25)
        available = set(range(len(detections)))
        matches = []
        for box in expected:
            scores = [(calculate_iou(box,detections[i]['bbox']),i) for i in available
                      if detections[i]['label']==case['label']]
            score,index = max(scores,default=(0,None))
            matched = score>=.4
            if matched: available.remove(index)
            matches.append(dict(iou=score,matched=matched))
        reports.append(dict(image=case['image'],query=case['query'],elapsed=time.monotonic()-started,
                            matches=matches,misses=sum(not m['matched'] for m in matches),
                            unmatched_detections=len(available),detections=detections))
        print(json.dumps(reports[-1],ensure_ascii=True),flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(dict(note=dataset['note'],device=str(detector.model.device),image_size=args.image_size,
                                         cases=reports),ensure_ascii=False,indent=2),encoding='utf-8')


if __name__ == '__main__':
    main()
