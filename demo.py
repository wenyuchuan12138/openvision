"""Command-line construction evaluation using the same refinement as the app."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default="data/images/test.jpg")
    parser.add_argument("--output", default="outputs/demo")
    parser.add_argument("--threshold", type=float, default=.3)
    parser.add_argument("--text-threshold", type=float, default=.25)
    parser.add_argument("--no-specialist", action="store_true", help="geometry-only ablation")
    args = parser.parse_args()
    image_path = Path(args.image)
    if not image_path.is_file():
        parser.error(f"Image not found: {image_path}")
    from src.detector import GroundingDINODetector
    from src.yolo_detector import YOLODetector
    from src.pose_detector import YOLOPoseDetector
    from src.ppe_detector import PPEDetector
    from src.robust_detector import run_prompt_ensemble
    from src.fusion import fuse_detections
    from src.safety_geometry import filter_equipment
    from src.local_verifier import refine_with_local_ppe
    from src.spatial_analyzer import analyze_person_safety_by_spatial_relation
    from src.report import generate_report
    from src.summary_report import build_summary_report
    from src.visualizer import draw_detections
    prompts = ["person. worker. construction worker.", "helmet. hard hat. safety helmet.",
               "safety vest. reflective vest. high visibility vest."]
    ds, image = run_prompt_ensemble(GroundingDINODetector(), str(image_path), prompts,
                                   threshold=args.threshold, text_threshold=args.text_threshold)
    yd = [d for d in YOLODetector().predict(str(image_path), conf=args.threshold) if d["label"] == "person"]
    ds = fuse_detections(ds, yd)
    raw = ds
    poses = YOLOPoseDetector().predict(str(image_path))
    verification = None
    if args.no_specialist:
        ds, rejected = filter_equipment(ds, poses)
        audit = {"rejected": rejected}
    else:
        ds, verification, audit = refine_with_local_ppe(image, ds, poses, PPEDetector(), args.threshold)
    report = generate_report(ds, image.size)
    spatial = analyze_person_safety_by_spatial_relation(ds, poses, verification)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    for name, value in [("report", report), ("spatial_report", spatial),
                        ("audit", {"raw_detections": raw, "details": audit, "verification": verification})]:
        (output / f"{name}.json").write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    draw_detections(image, ds, str(output / "result.jpg"))
    print(build_summary_report(report, "工地安全检测", " | ".join(prompts), spatial))
    print(f"Saved to {output.resolve()}")


if __name__ == "__main__":
    main()
