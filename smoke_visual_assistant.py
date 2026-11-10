"""Real local inference smoke test; never claims that mock VLM tests prove accuracy."""
import os
from pathlib import Path
import json
ROOT = Path(__file__).resolve().parent
os.environ["YOLO_CONFIG_DIR"] = str(ROOT / ".venv/evaluation_config")
os.environ["HF_HUB_OFFLINE"] = "1"
import torch
torch.set_num_threads(8)
import app


def main():
    output = ROOT / "outputs/assistant_upgrade"
    output.mkdir(parents=True, exist_ok=True)
    image = str(ROOT / "data/images/test.jpg")
    state = {}
    results = []
    for index, query in enumerate(("框出所有人", "只保留左边的", "有几个", "第1个是什么"), 1):
        picture, messages, details, state = app.general_submit(image, query, .3, .25, state)
        picture.save(output / f"step_{index}.jpg")
        results.append({"query": query, "answer": messages[-1]["content"], "details": details})
        print(query, messages[-1]["content"], flush=True)
    assert results[0]["details"]["matched_count"] == 6
    assert results[1]["details"]["matched_count"] == 3
    assert results[2]["details"]["matched_count"] == 3
    before = set((ROOT / "outputs/runs").iterdir()) if (ROOT / "outputs/runs").exists() else set()
    picture, _, report, detections = app.construction_submit(image, .3, .25, "仅目标检测", True)
    picture.save(output / "construction.jpg")
    created = set((ROOT / "outputs/runs").iterdir())-before
    assert len(created) == 1
    construction = json.loads((created.pop() / "spatial_report.json").read_text(encoding="utf-8"))
    assert (construction["total_persons"], construction["worn_helmet_count"], construction["worn_vest_count"]) == (6, 4, 3)
    payload = {"general": results, "construction": construction,
               "vlm_real_inference_tested": False, "cloud_deployed": False,
               "limitations": "Real local Grounding DINO and construction tested. Qwen/ZeroGPU integration requires a free GPU session; rule tests use stubs."}
    (output / "smoke_results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SMOKE PASSED", flush=True)


if __name__ == "__main__":
    main()
