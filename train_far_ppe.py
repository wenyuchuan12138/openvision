"""CLI wrapper to train and benchmark the YOLOv8s-P2 far-range PPE model on Colab GPU."""
import argparse
import json
import os
import shutil
from pathlib import Path
from src.far_ppe_trainer import check_promotion_gate, train_far_ppe_on_colab
from src.ppe_detector import DEFAULT_PPE_WEIGHTS, FAR_PPE_WEIGHTS

ROOT = Path(__file__).resolve().parent


def _run_distance_eval(weights_path, ppe_dir, limit=20):
    from tests.benchmark_camera_distance import download_construction_ppe, load_yolo_split
    from src.far_range_benchmark import evaluate_by_pixel_height, simulate_distance_frame
    from src.ppe_detector import PPEDetector

    download_construction_ppe(ppe_dir)
    sources = load_yolo_split(ppe_dir, "test", limit=limit)
    detector = PPEDetector(weights_path)
    results = {}
    for dist in (5.0, 10.0, 15.0, 20.0):
        samples = []
        for name, img, refs in sources:
            canvas, proj_refs, _ = simulate_distance_frame(img, refs, dist, canvas_size=(1920, 1080))
            preds = [p for p in detector.predict(canvas, conf=0.25, imgsz=1280)
                     if p["label"] in ("person", "helmet", "safety vest")]
            eval_refs = [r for r in proj_refs if r["label"] in ("person", "helmet", "safety vest")]
            samples.append({"name": f"{name}@{dist:g}m", "references": eval_refs, "predictions": preds})
        results[f"{dist:g}m"] = evaluate_by_pixel_height(samples)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--eval-limit", type=int, default=20)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/far_ppe_training/gate_report.json")
    args = parser.parse_args()

    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".runtime/yolo"))
    if not DEFAULT_PPE_WEIGHTS.is_file():
        from download_ppe_evaluation import main as prepare_ppe
        prepare_ppe()

    ppe_dir = ROOT / ".runtime/far_ppe_build/raw/construction-ppe"
    train_info = train_far_ppe_on_colab(ROOT, epochs=args.epochs, imgsz=args.imgsz,
                                        batch=args.batch, promote_if_passed=False)
    candidate_pt = Path(train_info["checkpoint"])
    baseline_eval = _run_distance_eval(DEFAULT_PPE_WEIGHTS, ppe_dir, limit=args.eval_limit)
    candidate_eval = _run_distance_eval(candidate_pt, ppe_dir, limit=args.eval_limit)
    gate = check_promotion_gate(baseline_eval, candidate_eval)

    if gate["passed"]:
        FAR_PPE_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(candidate_pt, FAR_PPE_WEIGHTS)
        print(f"PROMOTED -> {FAR_PPE_WEIGHTS}")
    else:
        print("NOT PROMOTED (baseline retained):", gate["reasons"])

    report = {
        "training": train_info,
        "gate": gate,
        "baseline_sh17": baseline_eval,
        "candidate_yolov8s_p2": candidate_eval,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved gate report to {args.output}")


if __name__ == "__main__":
    main()
