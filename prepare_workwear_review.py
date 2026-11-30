"""Import user sample decisions without promoting them to training annotations."""
import argparse
import hashlib
import json
from pathlib import Path


def prepare(review_path, image_root, destination):
    review = json.loads(Path(review_path).read_text(encoding="utf-8-sig"))
    samples = []
    corrections = {
        "S02": "局部反光长袖工作服：袖子和部分衣身；独立背心状态未知。",
        "S04": "橙色反光背心叠穿迷彩长袖；迷彩内搭不自动视为工作服。",
        "S06": "局部安全背心：胸肩、领口包边和反光条；手持安全带另记。",
    }
    root = Path(image_root).resolve()
    for sample in review["samples"]:
        path = (root / sample["path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("image path escapes review directory")
        if hashlib.sha256(path.read_bytes()).hexdigest() != sample["sha256"]:
            raise ValueError(f"image changed: {sample['sample_id']}")
        if sample["review_status"] not in {"approved", "excluded", "pending"}:
            raise ValueError("invalid review status")
        samples.append({**sample,
            "scope_note": corrections.get(sample["sample_id"], sample.get("reviewed_description", "")),
            "annotation_status": "needs_person_or_garment_annotation" if sample["review_status"] == "approved" else "not_selected",
            "training_eligible": False,
            "source_image_id": sample["sha256"], "scene_group": None,
            "annotations": [], "split": "unassigned"})
    result = {"schema_version": 2, "task": "construction_workwear",
              "scope": "multiple_colors_styles_and_partial_visible_garments",
              "samples": samples}
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("review")
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = prepare(args.review, args.image_root, args.output)
    print(json.dumps({"samples": len(result["samples"]), "approved": sum(s["review_status"] == "approved" for s in result["samples"]), "training_eligible": 0}))
