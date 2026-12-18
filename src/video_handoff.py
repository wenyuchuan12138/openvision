"""Suggest a disjoint track for review without mutating saved identities."""
from collections import deque
import json
from statistics import median

import cv2

from src.query_plan import ALIASES
from src.video_analysis import _appearance


def compatible(a, b):
    for dim in (0, 1):
        size = a[dim+2] - a[dim]
        other = b[dim+2] - b[dim]
        shift = abs(a[dim] + size/2 - b[dim] - other/2)
        if not .5*size <= other <= 2*size or shift > max(size, other):
            return False
    return True


def suggest(record, folder, track, *, max_gap=6):
    source = next(folder.glob("source.*"), None)
    timeline = folder / "tracks.jsonl"
    if not source or not timeline.is_file():
        return None
    labels = {}
    for frame in record["frames"]:
        for item in frame.get("objects", frame.get("persons", [])):
            if not item.get("pending_confirmation"):
                label = item.get("label", "person").lower()
                labels.setdefault(str(item["track_id"]), set()).add(ALIASES.get(label, label))
    if len(labels.get(track, ())) != 1:
        return None
    candidates = {k: [] for k in labels if k != track and labels[k] == labels[track]
                  and k.split(":")[0] == track.split(":")[0]}
    prior = deque(maxlen=12)
    with timeline.open(encoding="utf8") as stream:
        for index, line in enumerate(stream):
            time, boxes = json.loads(line)
            if track in boxes:
                prior.append((index, time, boxes[track]))
            for key in boxes.keys() & candidates.keys():
                if len(candidates[key]) < 12:
                    candidates[key].append((index, time, boxes[key]))
    if len(prior) < 6:
        return None
    _, end, last = prior[-1]
    nearby = [(key, seq) for key, seq in candidates.items() if seq
              and 0 < seq[0][1] - end <= max_gap + 1e-9 and compatible(last, seq[0][2])]
    # Even a short competing arrival makes the handoff ambiguous.
    if len(nearby) != 1 or len(nearby[0][1]) < 6:
        return None
    key, after = nearby[0]
    capture = cv2.VideoCapture(str(source))
    try:
        def sample(seq):
            features = []
            for index, _, box in (seq[0], seq[len(seq)//2], seq[-1]):
                if not capture.set(cv2.CAP_PROP_POS_FRAMES, index):
                    return []
                ok, image = capture.read()
                if not ok:
                    return []
                h, w = image.shape[:2]
                feature = _appearance(image, [v*s for v, s in zip(box, (w, h, w, h))])
                if feature is None:
                    return []
                features.append(feature)
            return features
        left, right = sample(prior), sample(after)
    finally:
        capture.release()
    if left and right and median(float(a @ b) for a in left for b in right) >= .9:
        return key
    return None
