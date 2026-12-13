"""Colab GPU training & promotion gate for far-range construction PPE (YOLOv8s-P2)."""
import hashlib
import json
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from PIL import Image

CONSTRUCTION_PPE_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip"
# Source construction-ppe class IDs -> unified 4-class IDs compatible with PPEDetector
SOURCE_TO_TARGET_CLASS = {
    5: 0,  # Person -> person
    0: 1,  # helmet -> helmet
    2: 2,  # vest -> safety vest
    6: 3,  # no_helmet -> head (explicit bare-head negative evidence)
}
TARGET_NAMES = {0: "person", 1: "helmet", 2: "safety vest", 3: "head"}


def construction_source_class_map(source_dir):
    metadata = Path(source_dir) / "data.yaml"
    if not metadata.is_file():
        return SOURCE_TO_TARGET_CLASS
    import yaml

    names = yaml.safe_load(metadata.read_text(encoding="utf-8"))["names"]
    names = enumerate(names) if isinstance(names, list) else names.items()
    target_ids = {"person": 0, "helmet": 1, "vest": 2, "no_helmet": 3}
    class_map = {int(index): target_ids[key] for index, name in names
                 if (key := str(name).strip().lower()) in target_ids}
    if set(class_map.values()) != set(TARGET_NAMES):
        raise ValueError("construction-ppe metadata is missing a required PPE class")
    return class_map


def download_public_ppe_zip(archive_path, url=CONSTRUCTION_PPE_URL):
    archive_path = Path(archive_path)
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    if not archive_path.is_file():
        urllib.request.urlretrieve(url, archive_path)
    return archive_path


def extract_safe_zip(archive_path, extract_root):
    extract_root = Path(extract_root).resolve()
    extract_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as zf:
        for member in zf.infolist():
            dest = (extract_root / member.filename).resolve()
            if not dest.is_relative_to(extract_root):
                raise ValueError(f"Unsafe zip member path: {member.filename}")
        zf.extractall(extract_root)
    return extract_root


def remap_yolo_label_lines(lines, class_map=None):
    class_map = SOURCE_TO_TARGET_CLASS if class_map is None else class_map
    remapped = []
    for raw in lines:
        parts = raw.strip().split()
        if len(parts) < 5:
            continue
        cid = int(parts[0])
        if cid not in class_map:
            continue
        coords = [float(v) for v in parts[1:5]]
        if any(v < 0.0 or v > 1.0 for v in coords) or coords[2] <= 0 or coords[3] <= 0:
            continue
        remapped.append(f"{class_map[cid]} {coords[0]:.6f} {coords[1]:.6f} {coords[2]:.6f} {coords[3]:.6f}")
    return remapped


def _make_distant_training_tile(img_path, label_lines, out_img_path, out_lbl_path, scale=0.32, canvas_px=960):
    """Create a train-only downscaled copy simulating 12-20m small PPE targets; never used on val/test."""
    with Image.open(img_path) as im:
        src = im.convert("RGB")
    nw = max(16, int(round(src.width * scale)))
    nh = max(16, int(round(src.height * scale)))
    if nw >= canvas_px or nh >= canvas_px:
        return False
    resized = src.resize((nw, nh), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (canvas_px, canvas_px), (116, 120, 124))
    ox = (canvas_px - nw) // 2
    oy = (canvas_px - nh) // 2
    canvas.paste(resized, (ox, oy))
    new_lines = []
    for line in label_lines:
        parts = line.split()
        cid = int(parts[0])
        cx, cy, bw, bh = map(float, parts[1:5])
        ncx = (ox + cx * nw) / canvas_px
        ncy = (oy + cy * nh) / canvas_px
        nbw = (bw * nw) / canvas_px
        nbh = (bh * nh) / canvas_px
        if nbw * canvas_px >= 4.0 and nbh * canvas_px >= 4.0:
            new_lines.append(f"{cid} {ncx:.6f} {ncy:.6f} {nbw:.6f} {nbh:.6f}")
    if not new_lines:
        return False
    canvas.save(out_img_path, format="JPEG", quality=88)
    out_lbl_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    return True


def prepare_far_ppe_dataset(source_dir, output_dir, augment_distant_train=True, distant_every=2,
                            reserve_holdout=False):
    """Convert raw construction-ppe directory into a clean 4-class dataset with train-only far tiles."""
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)
    class_map = construction_source_class_map(source_dir)
    counts = {"train": 0, "val": 0, "test": 0, "distant_train_tiles": 0}
    reserved = set()
    if reserve_holdout and not any((source_dir / "labels/test").glob("*.txt")):
        names = [p.stem for p in (source_dir / "images/val").glob("*.*")]
        names.sort(key=lambda stem: (hashlib.sha256(stem.encode()).digest(), stem))
        reserved = set(names[:len(names) // 4])
        (output_dir / "images/test").mkdir(parents=True, exist_ok=True)
        (output_dir / "labels/test").mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        src_img_dir = source_dir / "images" / split
        src_lbl_dir = source_dir / "labels" / split
        dst_img_dir = output_dir / "images" / split
        dst_lbl_dir = output_dir / "labels" / split
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)
        if not src_img_dir.is_dir():
            continue
        for idx, img_path in enumerate(sorted(src_img_dir.glob("*.*"))):
            lbl_path = src_lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.is_file():
                continue
            remapped = remap_yolo_label_lines(lbl_path.read_text(encoding="utf-8").splitlines(), class_map)
            if not remapped:
                continue
            target_split = "test" if split == "val" and img_path.stem in reserved else split
            if target_split == "test":
                target_img = output_dir / "images/test" / img_path.name
                target_label = output_dir / "labels/test" / lbl_path.name
            else:
                target_img = dst_img_dir / img_path.name
                target_label = dst_lbl_dir / lbl_path.name
            if target_img != img_path:
                shutil.copy2(img_path, target_img)
            target_label.write_text("\n".join(remapped) + "\n", encoding="utf-8")
            counts[target_split] += 1
            if split == "train" and augment_distant_train and idx % max(1, int(distant_every)) == 0:
                far_img = dst_img_dir / f"{img_path.stem}_far20m.jpg"
                far_lbl = dst_lbl_dir / f"{img_path.stem}_far20m.txt"
                if _make_distant_training_tile(img_path, remapped, far_img, far_lbl):
                    counts["distant_train_tiles"] += 1

    yaml_path = output_dir / "far_ppe.yaml"
    yaml_text = "\n".join([
        f"path: {output_dir.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "names:",
        *(f"  {k}: {v}" for k, v in TARGET_NAMES.items()),
        "",
    ])
    yaml_path.write_text(yaml_text, encoding="utf-8")
    manifest = {
        "source_url": CONSTRUCTION_PPE_URL,
        "license_note": "Ultralytics construction-ppe dataset (research/evaluation use; do not commit raw images).",
        "classes": TARGET_NAMES,
        "source_class_map": class_map,
        "reserved_validation_stems": sorted(reserved),
        "counts": counts,
    }
    (output_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return yaml_path, manifest


def prepare_far_ppe_training_data(source_dir, work):
    """Use a fresh output so a previous split cannot leak into this run."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    destination = tempfile.mkdtemp(prefix="dataset_", dir=work)
    yaml_path, manifest = prepare_far_ppe_dataset(source_dir, destination, reserve_holdout=True)
    if not all(manifest["counts"][split] for split in ("train", "val", "test")):
        raise ValueError("Training, validation and promotion holdout must each contain labeled images")
    return yaml_path, manifest


def build_far_ppe_train_args(data_yaml, project_dir, epochs=45, imgsz=960, batch=8, device=0, workers=2):
    return {
        "data": str(data_yaml),
        "epochs": int(epochs),
        "imgsz": int(imgsz),
        "batch": int(batch),
        "workers": int(workers),
        "device": device,
        "amp": True,
        "scale": 0.8,
        "mosaic": 1.0,
        "copy_paste": 0.25,
        "close_mosaic": min(10, max(1, int(epochs) // 4)),
        "cos_lr": True,
        "project": str(project_dir),
        "name": "yolov8s_p2_far_ppe_corrected_labels",
        "exist_ok": True,
    }


def _aggregate_bins(distance_dict, bin_names):
    matched = total = 0
    for entry in distance_dict.values():
        bins = entry.get("height_bins") or {}
        for b in bin_names:
            matched += bins.get(b, {}).get("matched", 0)
            total += bins.get(b, {}).get("total", 0)
    return matched, total, (matched / total if total else 0.0)


def check_promotion_gate(baseline_distances, candidate_distances, max_fp_ratio=1.30, max_near_drop=0.02):
    """Gate promotion on improved far/small recall without near regression or FP explosion."""
    base_far_m, base_far_t, base_far_r = _aggregate_bins(baseline_distances, ("far_12_24", "mid_far_24_48"))
    cand_far_m, cand_far_t, cand_far_r = _aggregate_bins(candidate_distances, ("far_12_24", "mid_far_24_48"))
    _, base_near_t, base_near_r = _aggregate_bins(baseline_distances, ("medium_48_96", "near_ge_96"))
    _, cand_near_t, cand_near_r = _aggregate_bins(candidate_distances, ("medium_48_96", "near_ge_96"))
    base_fp = sum(v.get("unmatched_predictions", 0) for v in baseline_distances.values())
    cand_fp = sum(v.get("unmatched_predictions", 0) for v in candidate_distances.values())
    frames = max(1, sum(v.get("sample_count", 0) for v in candidate_distances.values()))
    fp_limit = max(base_fp * float(max_fp_ratio), base_fp + 0.5 * frames)

    reasons = []
    if not base_far_t or base_far_t != cand_far_t or not base_near_t or base_near_t != cand_near_t:
        reasons.append("missing_or_mismatched_validation_annotations")
    if base_far_t > 0 and cand_far_r <= base_far_r:
        reasons.append(f"far_recall_not_improved ({cand_far_r:.4f} <= {base_far_r:.4f})")
    if base_near_t > 0 and (base_near_r - cand_near_r) > float(max_near_drop):
        reasons.append(f"near_recall_regressed ({cand_near_r:.4f} < {base_near_r:.4f} - {max_near_drop})")
    if cand_fp > fp_limit:
        reasons.append(f"unmatched_predictions_exceeded ({cand_fp} > {fp_limit:.1f})")
    by_label = {}
    for label in ("person", "helmet", "safety vest"):
        base_rows = [r.get("by_label", {}).get(label, {}) for r in baseline_distances.values()]
        cand_rows = [r.get("by_label", {}).get(label, {}) for r in candidate_distances.values()]
        base_total = sum(row.get("total", 0) for row in base_rows)
        cand_total = sum(row.get("total", 0) for row in cand_rows)
        if not base_total and not cand_total:
            continue
        if base_total != cand_total:
            reasons.append(f"label_annotation_mismatch ({label})")
            continue
        base_recall = sum(row.get("matched", 0) for row in base_rows) / base_total
        cand_recall = sum(row.get("matched", 0) for row in cand_rows) / cand_total
        by_label[label] = {"baseline": round(base_recall, 4), "candidate": round(cand_recall, 4),
                           "total": base_total}
        if base_recall - cand_recall > max_near_drop + 1e-9:
            reasons.append(f"label_recall_regressed ({label}: {cand_recall:.4f} < {base_recall:.4f} - {max_near_drop})")
    small_helmet = {}
    if any("by_label_height" in row for results in (baseline_distances, candidate_distances)
           for row in results.values()):
        small_bins = ("far_12_24", "mid_far_24_48")
        def helmet_bins(results):
            return {key: {"height_bins": row.get("by_label_height", {}).get("helmet", {})}
                    for key, row in results.items()}
        base_m, base_t, base_r = _aggregate_bins(helmet_bins(baseline_distances), small_bins)
        cand_m, cand_t, cand_r = _aggregate_bins(helmet_bins(candidate_distances), small_bins)
        small_helmet = {"baseline_matched": base_m, "candidate_matched": cand_m,
                        "baseline_total": base_t, "candidate_total": cand_t,
                        "baseline": round(base_r, 4), "candidate": round(cand_r, 4)}
        if not base_t or base_t != cand_t:
            reasons.append("missing_or_mismatched_small_helmet_annotations")
        elif cand_m <= base_m:
            reasons.append(f"small_helmet_recall_not_improved ({cand_m} <= {base_m})")
    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "far_recall": {"baseline": round(base_far_r, 4), "candidate": round(cand_far_r, 4),
                       "baseline_matched": base_far_m, "candidate_matched": cand_far_m, "total": cand_far_t},
        "near_recall": {"baseline": round(base_near_r, 4), "candidate": round(cand_near_r, 4)},
        "recall_by_label": by_label,
        "small_helmet_recall": small_helmet,
        "unmatched_predictions": {"baseline": base_fp, "candidate": cand_fp, "limit": round(fp_limit, 2)},
    }


def train_far_ppe_on_colab(root=None, epochs=45, imgsz=960, batch=8):
    """Prepare the corrected dataset and train a candidate checkpoint."""
    import gc
    import torch
    from ultralytics import YOLO

    if not torch.cuda.is_available():
        raise RuntimeError("Far-PPE training requires a CUDA GPU (run on Colab free GPU, not local CPU).")
    free_bytes, _ = torch.cuda.mem_get_info()
    free_gb = free_bytes / (1024 ** 3)
    if free_gb < 7.5 and batch > 4:
        print(f"GPU 空闲显存仅 {free_gb:.1f} GB，自动将 batch 调整为 4 防止显存溢出。", flush=True)
        batch = 4
    if free_gb < 5.0 and imgsz > 800:
        print(f"GPU 空闲显存不足 5 GB（{free_gb:.1f} GB），自动将 imgsz 调整为 800。", flush=True)
        imgsz = 800

    root = Path(root or Path(__file__).resolve().parents[1])
    work = root / ".runtime/far_ppe_build"
    archive = download_public_ppe_zip(work / "construction-ppe.zip")
    extracted = extract_safe_zip(archive, work / "raw")
    raw_root = extracted / "construction-ppe" if (extracted / "construction-ppe").is_dir() else extracted
    yaml_path, manifest = prepare_far_ppe_training_data(raw_root, work)

    model = YOLO("yolov8s-p2.yaml").load("yolov8s.pt")
    train_args = build_far_ppe_train_args(
        yaml_path, project_dir=root / "outputs/far_ppe_training",
        epochs=epochs, imgsz=imgsz, batch=batch, device=0, workers=2,
    )
    train_args["name"] = f'{train_args["name"]}_{yaml_path.parent.name}'
    train_args["exist_ok"] = False
    model.train(**train_args)
    trainer_best = getattr(getattr(model, "trainer", None), "best", None)
    fallback_dir = Path(train_args["project"]) / train_args["name"] / "weights"
    candidates = [Path(trainer_best)] if trainer_best else []
    candidates.extend([fallback_dir / "best.pt", fallback_dir / "last.pt"])
    best_pt = next((p for p in candidates if p.is_file()), None)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    if best_pt is None:
        raise FileNotFoundError(f"Expected trained checkpoint not found in {fallback_dir}")

    return {"manifest": manifest, "raw_root": str(raw_root), "evaluation_root": str(yaml_path.parent),
            "checkpoint": str(best_pt)}
