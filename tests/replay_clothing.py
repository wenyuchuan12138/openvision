"""Run against the frozen T4 recording with %run tests/replay_clothing.py <clip> <folder>."""
import hashlib
import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import av
import cv2
import numpy as np

from src.video_search import render_track, search_video


def check_overlay(path, boxes, track):
    """Check rendered stroke coverage against the frozen track, not detector accuracy."""
    missed = []
    count = 0
    with av.open(str(path)) as clip:
        for count, frame in enumerate(clip.decode(video=0), 1):
            box = boxes[count-1].get(track) if count <= len(boxes) else None
            if not box:
                missed.append(count)
                continue
            pixels = frame.to_ndarray(format="bgr24")
            h, w = pixels.shape[:2]
            x, y, r, b = (round(v * scale) for v, scale in zip(box, (w, h, w, h)))
            border = np.zeros((h, w), np.uint8)
            cv2.rectangle(border, (x, y), (r, b), 255, 1)
            # The H.264 conversion and resizing can shift the green stroke by two pixels.
            green = cv2.inRange(pixels, (0, 140, 85), (125, 255, 255))
            near = cv2.dilate(green, np.ones((5, 5), np.uint8))
            if not border.any() or (near[border > 0] > 0).mean() < .85:
                missed.append(count)
    return count, missed


def frozen_record(source, folder):
    raw = (folder / "record.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != "9f3cafc527d3cca2d0ec3b60517472335acac2495a696d0760f748439ea5ad38":
        raise ValueError("需要冻结的 T4 关键帧记录")
    record = json.loads(raw)
    timeline = folder / "tracks.jsonl"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != record["source_sha256"] or digest != "678ddf823b59152f9893fda497ae1cd2baba93223b2f1c4aef4bf223fa5fef9b":
        raise ValueError("需要原始 04 室内交叉遮挡样片")
    if hashlib.sha256(timeline.read_bytes()).hexdigest() != "9281f29d8370e6ca885630c5fb3ca5a687cf69c1e59f510e5b699355a13258f6":
        raise ValueError("轨迹编号仅适用于冻结的 T4 记录")
    return record, timeline


def main(source, folder, *, rank_only=False):
    record, timeline = frozen_record(source, folder)
    boxes = [row for t, row in map(json.loads, timeline.read_text().splitlines())
             if record["frames"][3]["time"] <= t <= 5.5]
    if len(boxes) != 38:
        raise ValueError("冻结轨迹时段不完整")
    with TemporaryDirectory() as tmp:
        record["id"] = "replay"
        job = Path(tmp) / record["id"]
        job.mkdir()
        shutil.copyfile(source, job / "source.mp4")
        shutil.copyfile(timeline, job / "tracks.jsonl")
        capture = cv2.VideoCapture(str(source))

        def frame_path(index, original=True):
            path = job / f"{index}.png"
            if not path.exists():
                capture.set(cv2.CAP_PROP_POS_FRAMES, round(record["frames"][index]["time"] * capture.get(cv2.CAP_PROP_FPS)))
                ok, image = capture.read()
                if not ok or not cv2.imwrite(str(path), image):
                    raise OSError(f"无法读取关键帧 {index}")
            return path

        video = SimpleNamespace(active=False, record=record, directory=Path(tmp), frame_path=frame_path)
        output = Path("outputs/language_replay") / Path(tmp).name
        output.mkdir(parents=True)
        print(output.resolve(), flush=True)
        failures = []
        try:
            cases = [
                ("rightmost", "三秒到五秒半，帮我跟住最右边工人", "1:2"),
                ("second_right", "三秒到五秒半，帮我跟住从右往左数第二个工人", "1:1"),
            ] if rank_only else [
                ("overalls", "第3秒到第5.5秒，帮我跟住在画面中向左移动的那个穿背带裤的师傅", "1:2"),
                ("black", "第3秒到第5.5秒，帮我跟住在画面中向左移动的那个穿黑色上衣的师傅", "1:1"),
            ]
            for name, question, track in cases:
                expected = [f"replay|{i}|{track}|5.5" for i in (3, 4, 5)]
                report = dict(question=question, expected=expected, matches=[], decoded=0)
                try:
                    report["summary"], choices = search_video(record, question, video=video)
                    keys = report["matches"] = [key for _, key in choices]
                    if keys:
                        path = shutil.copyfile(render_track(video, keys), output / f"{name}.mp4")
                        report["decoded"], report["overlay_errors"] = check_overlay(path, boxes, track)
                except ValueError as error:
                    report["error"] = str(error)
                print(report, flush=True)
                (output / f"{name}.json").write_text(json.dumps(report, ensure_ascii=False), encoding="utf8")
                if report["matches"] != expected or report["decoded"] != 38 or report.get("overlay_errors") or "error" in report:
                    failures.append(name)
        finally:
            capture.release()
        if failures:
            raise AssertionError(f"未达到完整跟踪要求 {failures}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), rank_only="--rank-only" in sys.argv[3:])
