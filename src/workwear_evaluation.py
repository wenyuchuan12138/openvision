"""Evaluate reviewed garment crops, not end-to-end person detection accuracy."""
from collections import defaultdict
from .workwear_labels import STATES


def evaluate_crops(truth, predictions):
    if len({r['id'] for r in truth}) != len(truth):
        raise ValueError('duplicate truth id')
    ids = {r['id'] for r in truth}
    if set(predictions) - ids:
        raise ValueError('prediction id not in truth')
    groups = defaultdict(list)
    for row in truth:
        actual = row['workwear']
        predicted = predictions.get(row['id'], 'unknown')
        if actual not in STATES or predicted not in STATES:
            raise ValueError('invalid state')
        for key in ('overall', 'style:' + row.get('style', 'unknown'),
                    'region:' + row.get('visible_region', 'unknown'),
                    'color:' + row.get('color', 'unknown')):
            groups[key].append((actual, predicted))
    result = {}
    for key, pairs in groups.items():
        known = [(a, p) for a, p in pairs if a != 'unknown']
        tp = sum(a == p == 'present' for a, p in known)
        fp = sum(a == 'absent' and p == 'present' for a, p in known)
        positives = sum(a == 'present' for a, p in known)
        negatives = sum(a == 'absent' for a, p in known)
        result[key] = dict(samples=len(pairs), evaluated=len(known), tp=tp, fp=fp,
                           missed_or_unknown_positive=positives-tp,
                           precision=tp/(tp+fp) if tp+fp else None,
                           recall=tp/positives if positives else None,
                           false_positive_rate=fp/negatives if negatives else None,
                           unknown_rate=sum(p == 'unknown' for a, p in known)/len(known) if known else None)
    return {'scope': 'reviewed_garment_crops_only', 'groups': result}
