"""Audit person-distance playback against a person-only timeline, independently of the renderer."""
import json
import math
import shutil
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from pathlib import Path

import av
import cv2
import numpy as np


def expected_track(boxes, anchor, size, query):
    w, h = size
    centers = {k: ((x+r)*w/2, (y+b)*h/2) for k, (x,y,r,b) in boxes.items()}
    expected = None
    if anchor in centers:
        if "左边" in query or "右侧" in query:
            direction = -1 if "左边" in query else 1
            matches = [k for k, (x, _) in centers.items()
                       if (x - centers[anchor][0]) * direction >= 1]
            return matches[0] if len(matches) == 1 else None
        ranked = sorted((math.dist(centers[anchor], center), k)
                        for k, center in centers.items() if k != anchor)
        if "最远" in query:
            ranked.reverse()
        if ranked and (len(ranked) == 1 or abs(ranked[1][0]-ranked[0][0]) >= 1):
            expected = ranked[0][1]
    return expected


def visible_tracks(pixels, boxes):
    green = cv2.inRange(pixels, (0, 140, 85), (125, 255, 255))
    near = cv2.dilate(green, np.ones((5, 5), np.uint8))
    height, width = green.shape
    visible = []
    for key, box in boxes.items():
        x,y,r,b = (round(v*s) for v,s in zip(box, (width,height,width,height)))
        border = np.zeros_like(green)
        cv2.rectangle(border, (x,y), (r,b), 255, 1)
        if border.any() and (near[border > 0] > 0).mean() >= .85:
            visible.append(key)
    return visible


def audit(folder, source):
    from replay_clothing import frozen_record
    from src.video_search import render_track, search_video

    record, timeline = frozen_record(source, folder)
    rows = [json.loads(line) for line in timeline.read_text().splitlines()]
    with av.open(str(source)) as video:
        stream = video.streams.video[0]
        size = stream.width, stream.height
    report = {}
    with TemporaryDirectory() as tmp:
        record["id"] = "replay"
        job = Path(tmp) / "replay"
        job.mkdir()
        shutil.copyfile(source, job / "source.mp4")
        shutil.copyfile(timeline, job / "tracks.jsonl")
        video = SimpleNamespace(record=record, active=False, directory=job.parent)
        for anchor in ("1:1", "1:2", "1:3"):
            queries = ["每一帧看看谁跟他挨得最近", "只看离他最远的人", "谁跟他挨得最近就一直跟着谁"]
            if anchor == "1:2":
                queries.extend(["别跟他了，改跟他左边那个人", "别跟他了，只看他右侧的工人"])
            for query in queries:
                _, items = search_video(record, query, video=video, selected_track=anchor)
                path = render_track(video, [key for _, key in items])
                locked = None
                start = 0
                if "一直" in query or "改跟" in query:
                    for frame in record["frames"]:
                        boxes = {o["track_id"]: o["bbox"] for o in frame["objects"]
                                 if not o.get("pending_confirmation")}
                        locked = expected_track(boxes, anchor, (1, 1), query)
                        if locked:
                            start = frame["time"]
                            break
                    assert locked
                errors = []
                targets = 0
                segment = [(t, b) for t, b in rows if t >= start]
                with av.open(path) as movie:
                    for frame, (timestamp, boxes) in zip(movie.decode(video=0), segment, strict=True):
                        if locked:
                            expected = locked if locked in boxes else None
                        else:
                            expected = expected_track(boxes, anchor, size, query)
                        visible = visible_tracks(frame.to_ndarray(format="bgr24"), boxes)
                        targets += expected is not None
                        if visible != ([expected] if expected else []):
                            errors.append(dict(time=timestamp, expected=expected, visible=visible))
                report[anchor + query] = dict(frames=len(segment), targets=targets, errors=errors)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return any(item["errors"] for item in report.values())


if __name__ == "__main__":
    sys.exit(audit(Path(sys.argv[1]), Path(sys.argv[2])))
