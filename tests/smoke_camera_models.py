"""Opt-in real-model check against the reported two-thermos image.

Pass the screenshot path. This checks detection robustness, not live Colab FPS.
"""
import argparse
import json
import time
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image, ImageDraw, ImageEnhance
from src.camera_detector import CameraDetector
from src.postprocess import calculate_iou


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('screenshot')
    args = parser.parse_args()
    image = Image.open(args.screenshot).crop((66, 200, 919, 740)).convert('RGB')
    image.thumbnail((640, 480))
    expected = [[207, 90, 395, 405], [344, 109, 542, 405]]
    detector = CameraDetector()
    reports = []
    output = Path(__file__).resolve().parents[1] / 'outputs'
    output.mkdir(exist_ok=True)
    for target in ('cup', 'thermos', '__all__'):
        for brightness in (.8, 1., 1.2):
            frame = ImageEnhance.Brightness(image).enhance(brightness)
            start = time.monotonic()
            items = detector.predict_targets(frame, [target], .25)
            matches = [max((calculate_iou(box, d['bbox']) for d in items
                            if d['label'] in ('cup','thermos')), default=0) for box in expected]
            report = dict(target=target, brightness=brightness, elapsed=time.monotonic()-start,
                          matches=matches, items=items)
            reports.append(report)
            print(json.dumps(report), flush=True)
            if target == 'cup' and brightness == 1:
                draw = ImageDraw.Draw(frame)
                for d in items:
                    draw.rectangle(d['bbox'], outline='lime', width=3)
                frame.save(output / 'camera_joint_cups.jpg')
    blank = detector.predict_targets(Image.new('RGB', image.size, 'gray'), ['cup'], .25)
    (output / 'camera_joint_smoke.json').write_text(json.dumps(dict(
        device=str(detector.model.device), frames=reports, blank=blank),indent=2),encoding='utf-8')
    assert not blank, 'False positives on empty image'
    assert all(min(r['matches'])>.6 for r in reports), 'At least one cup was missed or poorly localized'
    print('PASS: two separate cups across three brightness levels and three target modes; blank negative')


if __name__ == '__main__':
    main()
