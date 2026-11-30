"""Re-score cached real detections with the production fusion rule.

This validates fusion over the complete sample set, not joint inference speed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.camera_detector import merge_detections
from src.postprocess import calculate_iou


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('primary',type=Path)
    parser.add_argument('supplementary',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    primary = json.loads(args.primary.read_text())
    supplementary = json.loads(args.supplementary.read_text())
    assert primary['complete'] and supplementary['complete']
    assert len(primary['cases']) == len(supplementary['cases'])
    reports = []
    for left,right in zip(primary['cases'],supplementary['cases']):
        for key in ('image','label','covered'):
            assert left.get(key) == right.get(key)
        found = merge_detections(left['detections'],right['detections'])
        row = {k:v for k,v in left.items() if k not in ('detections','elapsed','unmatched')}
        row['detections'] = found
        if 'expected' in row:
            available = set(range(len(found)))
            for item in row['expected']:
                score,index = max(((calculate_iou(item['bbox'],found[i]['bbox']),i)
                    for i in available if found[i]['label']==item['label']),default=(0,None))
                item.update(iou=score,matched=score>=.5)
                if item['matched']:
                    available.remove(index)
            row['unmatched'] = len(available)
        else:
            score = max((calculate_iou(row['reference'],d['bbox']) for d in found
                         if d['label']==row['label']),default=0)
            row.update(iou=score,matched=score>=.5)
        reports.append(row)
    args.output.write_text(json.dumps(dict(complete=True,
        note='Cached real-model detections combined with production fusion. Not an end-to-end speed measurement.',
        inputs={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.primary,args.supplementary)},
        cases=reports),indent=2),encoding='utf-8')
    print(args.output)


if __name__ == '__main__':
    main()
