"""Score two spoken requests against hand-labelled people in the frozen indoor clip."""
import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import av
from audit_distance import visible_tracks
from replay_clothing import frozen_record
from src.safety_geometry import calculate_iou
from src.video_search import search_video, render_track


def audit(source, folder, annotation):
    record, timeline = frozen_record(source, folder)
    truth = json.loads(annotation.read_text(encoding="utf-8-sig"))
    assert truth["video"] == "indoor" and truth["size"] == [1280, 720]
    frames = {f["frame"]: f["items"] for f in truth["frames"]}
    rows = [json.loads(line) for line in timeline.read_text().splitlines()]
    results = {}
    with TemporaryDirectory() as tmp:
        record["id"] = "sample"
        video = SimpleNamespace(directory=Path(tmp), record=record, active=False)
        root = video.directory / record["id"]
        root.mkdir()
        shutil.copyfile(source, root / "source.mp4")
        shutil.copyfile(timeline, root / "tracks.jsonl")
        short = "遮挡后重新找回他，最多断四秒"
        summary, choices = search_video(record, short, selected_track="1:3", video=video)
        assert not choices and "最长中断 4 秒" in summary
        results[short] = dict(summary=summary, samples=[])
        for query in ("只看他右侧的工人", "跟住他右侧的工人", "跟住轨迹1:3，换号后接着跟1:4",
                      "遮挡后重新找回他，最多断四秒半"):
            anchor = "1:3" if "找回" in query else "1:2"
            summary, choices = search_video(record, query, selected_track=anchor, video=video)
            keys = [key for _, key in choices]
            start = 0 if query.startswith("只看") else record["frames"][int(keys[0].split("|")[1])]["time"]
            if "换号" in query or "找回" in query:
                start = min(float(key.split("|")[-1]) for key in keys)
            playback = render_track(video, keys)
            samples = []
            with av.open(playback) as movie:
                indices = [i for i, (t, _) in enumerate(rows) if t >= start]
                for i, frame in zip(indices, movie.decode(video=0), strict=True):
                    if i not in frames:
                        continue
                    samples.append(score(i, rows[i][1], frames[i], frame.to_ndarray(format="bgr24")))
            results[query] = dict(summary=summary, samples=samples)
    return results


def score(i, boxes, items, pixels):
    # Worker B is the selected anchor. C is the only worker to B's right
    # throughout the labelled observations of C, including after the gap.
    people = {o["id"]: o for o in items}
    actual = visible_tracks(pixels, boxes)
    if "worker-C" not in people:
        return dict(frame=i, status="extra" if actual else "empty")
    c = people["worker-C"]
    if c["visibility"] == "ignore":
        return dict(frame=i, status="ignored")
    def x(item):
        return item["bbox"][0] + item["bbox"][2]
    assert x(people["worker-A"]) < x(people["worker-B"]) < x(c)
    matches = [k for k, box in boxes.items() if calculate_iou(
        [v*s for v, s in zip(box, [1280, 720]*2)], c["bbox"]) >= .5]
    status = ("correct" if len(actual) == 1 and actual[0] in matches else
              "wrong" if actual else "no_box" if not matches else "not_selected")
    return dict(frame=i, status=status, expected_tracks=matches, drawn=actual)


if __name__ == "__main__":
    print(json.dumps(audit(*map(Path, sys.argv[1:])), ensure_ascii=False, indent=2))
