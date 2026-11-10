"""Actual cross-scene visual assistant smoke test on a public documentation image."""
import os
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parent
os.environ["YOLO_CONFIG_DIR"] = str(ROOT / ".venv/evaluation_config")
os.environ["HF_HUB_OFFLINE"] = "1"
import torch
torch.set_num_threads(8)
import app


def main():
    output = ROOT / "outputs/assistant_upgrade"
    output.mkdir(parents=True, exist_ok=True)
    source = str(ROOT / "data/evaluation_general/cats.png")
    results, state = [], {}
    for name, query in [("cats", "框出所有猫"), ("cats_left", "只保留左边的"),
                        ("cats_count", "有几个"), ("remotes", "框出遥控器")]:
        picture, messages, details, state = app.general_submit(source, query, .3, .25, state)
        picture.save(output / f"{name}.jpg")
        results.append({"query": query, "answer": messages[-1]["content"], "details": details})
        print(query, messages[-1]["content"], flush=True)
    (output / "general_scene_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    assert results[0]["details"]["matched_count"] == 2
    assert results[1]["details"]["matched_count"] == 1
    assert results[2]["details"]["matched_count"] == 1
    print("CROSS-SCENE PASSED", flush=True)


if __name__ == "__main__":
    main()
