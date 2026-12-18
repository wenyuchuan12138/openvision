"""Compare construction search hits to sampled manual observations at matching times."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.safety_geometry import calculate_iou
from src.video_search import search_video


def audit(folder, annotations):
    record = json.loads((folder / "record.json").read_text(encoding="utf8"))
    truth = json.loads(annotations.read_text(encoding="utf-8-sig"))
    assert truth["sha256"] == record["source_sha256"]
    rows = [json.loads(line) for line in (folder / "tracks.jsonl").read_text().splitlines()]
    aligned = []
    for row in truth["frames"]:
        if row["frame"] >= len(rows):
            continue
        time = rows[row["frame"]][0]
        index = min(range(len(record["frames"])), key=lambda i: abs(record["frames"][i]["time"] - time))
        frame = record["frames"][index]
        if abs(frame["time"] - time) > .001:
            continue
        people = frame["persons"]
        targets = [o for o in row["items"] if o["visibility"] in ("visible", "partly_occluded")]
        scores = np.zeros((len(targets), len(people)))
        for i, target in enumerate(targets):
            for j, person in enumerate(people):
                overlap = calculate_iou(target["bbox"], person["bbox"])
                if overlap >= .5:
                    scores[i,j] = 1 + overlap/(1+min(scores.shape))
        pairs = {i:people[j]["track_id"] for i,j in zip(*linear_sum_assignment(-scores)) if scores[i,j]}
        aligned.append((index, targets, pairs))
    assert aligned
    results = {}
    for noun, key, verb in [("安全帽","helmet","戴"), ("反光背心","vest","穿")]:
        for question, state in [(noun+"看不清", "unknown"), (verb+noun, "present"), ("没"+verb+noun, "absent")]:
            _, hits = search_video(record, "只看"+question+"的人")
            predicted = {(int(k.split("|")[1]), k.split("|")[2]) for _, k in hits}
            expected, errors = 0, []
            for index, targets, pairs in aligned:
                for i, target in enumerate(targets):
                    requested = target[key] == state
                    expected += requested
                    found = (index, pairs.get(i)) in predicted
                    if requested != found:
                        errors.append(dict(index=index, person=target["id"], kind="miss" if requested else "extra"))
                for j, track in predicted:
                    if j == index and track not in pairs.values():
                        errors.append(dict(index=index, track=track, kind="unmatched"))
            results[question] = dict(expected=expected, errors=errors)
    return dict(source=truth["sha256"], frames=len(aligned), results=results)


if __name__ == "__main__":
    print(json.dumps(audit(*map(Path, sys.argv[1:])), ensure_ascii=False, indent=2))
