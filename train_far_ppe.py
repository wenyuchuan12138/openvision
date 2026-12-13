"""CLI wrapper to train (or evaluate an already-trained) YOLOv8s-P2 far-PPE model on Colab GPU."""
import argparse
import gc
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.far_ppe_trainer import check_promotion_gate, prepare_far_ppe_training_data, train_far_ppe_on_colab
from src.ppe_detector import DEFAULT_PPE_WEIGHTS, FAR_PPE_WEIGHTS


def _free_cuda():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _resolve_ppe_test_dir(hint_dir):
    candidates = [
        Path(hint_dir),
        ROOT / "data/construction_ppe/construction-ppe",
        ROOT / "data/construction_ppe",
        ROOT / ".runtime/far_ppe_build/raw/construction-ppe",
        ROOT / ".runtime/far_ppe_build/raw",
        ROOT / ".runtime/far_ppe_build/dataset_corrected_labels",
    ]
    for c in candidates:
        if any((c / f"labels/{s}").is_dir() and any((c / f"labels/{s}").glob("*.txt")) for s in ("test", "val")):
            return c
    from src.far_range_benchmark import download_construction_ppe
    target = ROOT / ".runtime/far_ppe_build/raw/construction-ppe"
    return download_construction_ppe(target)


def _run_distance_eval(weights_path, ppe_dir, limit=20, eval_imgsz=960):
    from src.far_range_benchmark import evaluate_by_pixel_height, load_yolo_split, simulate_distance_frame
    from src.ppe_detector import PPEDetector

    resolved_dir = _resolve_ppe_test_dir(ppe_dir)
    sources = load_yolo_split(resolved_dir, "test", limit=limit)
    detector = PPEDetector(weights_path)
    results = {}
    try:
        for dist in (5.0, 10.0, 15.0, 20.0):
            samples = []
            for name, img, refs in sources:
                canvas, proj_refs, _ = simulate_distance_frame(img, refs, dist, canvas_size=(1920, 1080))
                preds = [p for p in detector.predict(canvas, conf=0.25, imgsz=eval_imgsz)
                         if p["label"] in ("person", "helmet", "safety vest")]
                eval_refs = [r for r in proj_refs if r["label"] in ("person", "helmet", "safety vest")]
                samples.append({"name": f"{name}@{dist:g}m", "references": eval_refs, "predictions": preds})
            results[f"{dist:g}m"] = evaluate_by_pixel_height(samples)
    finally:
        del detector
        _free_cuda()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--eval-limit", type=int, default=50)
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="Skip training and evaluate/promote an existing best.pt directly.")
    parser.add_argument("--prepare-only", type=Path, metavar="RAW_DATASET",
                        help="Validate and prepare the local dataset without a GPU.")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/far_ppe_training/gate_report.json")
    args = parser.parse_args()
    if args.prepare_only is not None:
        if args.checkpoint is not None:
            parser.error("--prepare-only and --checkpoint are mutually exclusive")
        source = args.prepare_only.resolve()
        for split in ("train", "val"):
            if not (source / "images" / split).is_dir() or not (source / "labels" / split).is_dir():
                parser.error(f"{source} is missing the {split} images or labels")
        yaml_path, manifest = prepare_far_ppe_training_data(source, ROOT / ".runtime/far_ppe_build")
        print(json.dumps({"dataset": str(yaml_path), **manifest}, indent=2))
        return
    if args.checkpoint is not None and not args.checkpoint.is_file():
        parser.error(f"checkpoint does not exist: {args.checkpoint}")

    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".runtime/yolo"))
    if not DEFAULT_PPE_WEIGHTS.is_file():
        from download_ppe_evaluation import main as prepare_ppe
        prepare_ppe()

    if args.checkpoint and args.checkpoint.is_file():
        candidate_pt = args.checkpoint
        train_info = {"checkpoint": str(candidate_pt), "reused_existing": True}
        ppe_dir = ROOT / ".runtime/far_ppe_build/raw/construction-ppe"
    else:
        train_info = train_far_ppe_on_colab(ROOT, epochs=args.epochs, imgsz=args.imgsz,
                                            batch=args.batch)
        candidate_pt = Path(train_info["checkpoint"])
        ppe_dir = Path(train_info["evaluation_root"])

    _free_cuda()
    print("Running 5m-20m baseline & candidate distance evaluation...", flush=True)
    baseline_eval = _run_distance_eval(DEFAULT_PPE_WEIGHTS, ppe_dir, limit=args.eval_limit, eval_imgsz=args.imgsz)
    candidate_eval = _run_distance_eval(candidate_pt, ppe_dir, limit=args.eval_limit, eval_imgsz=args.imgsz)
    gate = check_promotion_gate(baseline_eval, candidate_eval)
    train_info["promoted"] = gate["passed"]

    if gate["passed"]:
        FAR_PPE_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(candidate_pt, FAR_PPE_WEIGHTS)
        print(f"PROMOTED -> {FAR_PPE_WEIGHTS}", flush=True)
    else:
        print("NOT PROMOTED (baseline retained):", gate["reasons"], flush=True)

    report = {
        "training": train_info,
        "evaluation": {"dataset": str(_resolve_ppe_test_dir(ppe_dir)),
                       "limit": args.eval_limit, "imgsz": args.imgsz, "threshold": .25},
        "gate": gate,
        "baseline_sh17": baseline_eval,
        "candidate_yolov8s_p2": candidate_eval,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved gate report to {args.output}", flush=True)


if __name__ == "__main__":
    main()
