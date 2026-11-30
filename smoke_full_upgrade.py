"""Real local model integration across rules, reviewed fixtures and sampled video."""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["YOLO_AUTOINSTALL"] = "false"
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch
torch.set_num_threads(8)
from src.recognition_api import RecognitionAPI
from src.scene_rules import run_rules
from src.evaluation import save_review, benchmark
from src.video_analysis import analyze_video
from src.workbench import archive


def main():
    root = Path(__file__).resolve().parent
    directory = root / "outputs/full_upgrade"
    directory.mkdir(parents=True, exist_ok=True)
    fixture_root = root / "data/evaluation_general"
    fixtures = json.loads((fixture_root / "acceptance.json").read_text(encoding="utf-8"))
    api, paths = RecognitionAPI(), []
    for i, item in enumerate(fixtures["samples"]):
        image_path = fixture_root / item["image"]
        result = api.run(item["scene"], str(image_path), item["query"])
        result.picture.save(directory / f"sample_{i}.png")
        path = directory / f"reference_{i}.zip"
        save_review(path, image_path, item["query"], item["scene"], result.details,
                    json.dumps(item["expected"]), fixtures["note"], fixtures["annotation_provenance"])
        paths.append(path)
    report = benchmark(api, paths, directory)
    (directory / "benchmark.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    assert report["aggregate"]["current"]["tp"] == 4
    print("REAL BENCHMARK", report["aggregate"], flush=True)
    image_path = fixture_root / "cats.png"
    rules = {"version": 1, "name": "回归规则", "rules": [
        {"name": "两只猫", "query": "框出所有猫", "min": 2, "max": None},
        {"name": "猫最多一只", "query": "框出所有猫", "min": 0, "max": 1}]}
    decisions, pictures = run_rules(api, str(image_path), json.dumps(rules))
    assert [r["status"] for r in decisions["rules"]] == ["satisfied", "not_satisfied"]
    archive(directory / "rules.zip", decisions, pictures)
    print("REAL RULES PASSED", flush=True)
    # Explicitly synthetic repeated-frame clip: validates decoding/inference/tracking,
    # not robustness to real-world motion or identity switches.
    with Image.open(image_path) as image:
        frame = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    clip = str(directory / "synthetic_static_clip.avi")
    writer = cv2.VideoWriter(clip, cv2.VideoWriter_fourcc(*"MJPG"), 2, (frame.shape[1], frame.shape[0]))
    assert writer.isOpened()
    for _ in range(6):
        writer.write(frame)
    writer.release()
    video, pictures = analyze_video(api, clip, "general", "框出所有猫", directory, 1, 3)
    assert len(video["events"]) == 2 and all(t["persistent"] for t in video["events"])
    video["test_source"] = "synthetic_static_clip_not_real_motion_validation"
    archive(directory / "video_results.zip", video, pictures)
    print("REAL MODEL / SYNTHETIC VIDEO PASSED", flush=True)


if __name__ == "__main__":
    main()
