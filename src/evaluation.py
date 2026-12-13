"""Portable human-reviewed samples and reproducible box-level regression metrics."""
import hashlib
import io
import json
import math
import zipfile
from collections import defaultdict
from datetime import datetime, timezone

from PIL import Image, ImageOps
from scipy.optimize import linear_sum_assignment
from src.safety_geometry import calculate_iou
from src.run_manifest import run_manifest


def predicted_objects(details):
    rows = details.get("objects", details.get("detections", []))
    return [{"label": r["label"], "bbox": list(r["bbox"])} for r in rows
            if r.get("verification", {}).get("status", "match") == "match"]


def validate_boxes(rows, size):
    if not isinstance(rows, list) or len(rows) > 500:
        raise ValueError("标注应为最多 500 个目标的列表。")
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"label", "bbox"}:
            raise ValueError("每条标注仅包含 label 和 bbox。")
        if not isinstance(row["label"], str) or not row["label"].strip() or len(row["label"]) > 80:
            raise ValueError("目标类别不能为空或过长。")
        box = row["bbox"]
        if not isinstance(box, list) or len(box) != 4 or any(type(v) not in (int, float) or not math.isfinite(v) for v in box):
            raise ValueError("bbox 应为四个有限坐标 [左, 上, 右, 下]。")
        if not (0 <= box[0] < box[2] <= size[0] and 0 <= box[1] < box[3] <= size[1]):
            raise ValueError("框必须位于图像内且面积大于零。")
    return rows


def metrics(predictions, expected, threshold=.5):
    if not 0 < threshold <= 1:
        raise ValueError("IoU 阈值应在 (0,1]。")
    import numpy as np
    scores = np.zeros((len(predictions), len(expected)))
    for i, p in enumerate(predictions):
        for j, e in enumerate(expected):
            if p["label"].strip().lower() == e["label"].strip().lower():
                overlap = calculate_iou(p["bbox"], e["bbox"])
                if overlap >= threshold:
                    scores[i, j] = 1 + overlap / (1 + min(scores.shape))
    pairs = []
    if scores.size:
        left, right = linear_sum_assignment(-scores)
        pairs = [(int(i), int(j)) for i, j in zip(left, right) if scores[i, j] > 0]
    tp = len(pairs)
    return summarize(tp, len(predictions) - tp, len(expected) - tp)


def summarize(tp, fp, fn):
    return {"tp": tp, "fp": fp, "fn": fn, "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None}


def metrics_by_label(predictions, expected, threshold):
    groups = defaultdict(list), defaultdict(list)
    for rows, grouped in zip((predictions, expected), groups):
        for row in rows:
            grouped[row["label"].strip().lower()].append(row)
    predicted, truth = groups
    return {label: metrics(predicted[label], truth[label], threshold)
            for label in sorted(predicted.keys() | truth.keys())}


def save_review(path, image_path, query, scene, details, expected_text, note="", provenance="user_confirmed"):
    if len(expected_text) > 200000:
        raise ValueError("标注过大。")
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    expected = validate_boxes(json.loads(expected_text), image.size)
    predictions = validate_boxes(predicted_objects(details), image.size)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    content = buffer.getvalue()
    record = {"schema_version": 1, "query": query, "scene": scene, "expected": expected,
              "baseline": predictions, "baseline_details": details, "note": note[:2000],
              "annotation_provenance": provenance,
              "baseline_manifest": run_manifest(),
              "reviewed_at": datetime.now(timezone.utc).isoformat(), "image_sha256": hashlib.sha256(content).hexdigest()}
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("image.png", content)
        bundle.writestr("review.json", json.dumps(record, ensure_ascii=False, indent=2))
    return path


def read_review(path):
    with zipfile.ZipFile(path) as bundle:
        if set(bundle.namelist()) != {"image.png", "review.json"} or len(bundle.infolist()) != 2:
            raise ValueError("请选择系统导出的人工复核样本 ZIP。")
        if bundle.getinfo("image.png").file_size > 40 * 1024**2 or bundle.getinfo("review.json").file_size > 2 * 1024**2:
            raise ValueError("样本文件过大。")
        content = bundle.read("image.png")
        record = json.loads(bundle.read("review.json"))
    if record.get("schema_version") != 1 or record.get("image_sha256") != hashlib.sha256(content).hexdigest():
        raise ValueError("样本版本或图像校验不符。")
    if record.get("scene") not in ("general", "construction") or not isinstance(record.get("query"), str) or len(record["query"]) > 1000:
        raise ValueError("样本查询或场景无效。")
    with Image.open(io.BytesIO(content)) as image:
        if image.width * image.height > 25_000_000:
            raise ValueError("样本图片过大。")
        validate_boxes(record["expected"], image.size)
        validate_boxes(record["baseline"], image.size)
    return record, content


def benchmark(api, paths, directory, threshold=.5):
    from pathlib import Path
    if not paths or len(paths) > 30:
        raise ValueError("选择 1～30 个复核样本。")
    samples = [read_review(p) for p in paths]  # validate before inference
    rows = []
    for index, (record, content) in enumerate(samples):
        image_path = Path(directory) / f"sample_{index}.png"
        image_path.write_bytes(content)
        try:
            result = api.run(record["scene"], str(image_path), record["query"], state={})
            predictions = predicted_objects(result.details)
            current = metrics(predictions, record["expected"], threshold)
            baseline = metrics(record["baseline"], record["expected"], threshold)
            rows.append({"sample": index + 1, "image_sha256": record["image_sha256"], "query": record["query"],
                         "scene": record["scene"],
                         "annotation_provenance": record.get("annotation_provenance", "unspecified"),
                         "baseline_manifest": record.get("baseline_manifest"),
                         "current": current, "baseline": baseline, "unknown_count": result.details.get("unknown_count"),
                         "by_label": {"current": metrics_by_label(predictions, record["expected"], threshold),
                                      "baseline": metrics_by_label(record["baseline"], record["expected"], threshold)},
                         "result": result.report()})
        except Exception as error:
            rows.append({"sample": index + 1, "error": str(error)})
    aggregate = {}
    aggregate_by_scene = {}
    for kind in ("baseline", "current"):
        aggregate[kind] = summarize(*(sum(row[kind][key] for row in rows if kind in row) for key in ("tp", "fp", "fn")))
    for row in rows:
        if "error" in row:
            continue
        scene = aggregate_by_scene.setdefault(row["scene"], {"scored_samples": 0, "by_label": {}})
        scene["scored_samples"] += 1
        for kind, labels in row["by_label"].items():
            for label, values in labels.items():
                totals = scene["by_label"].setdefault(label, {}).setdefault(kind, summarize(0, 0, 0))
                scene["by_label"][label][kind] = summarize(*(totals[k] + values[k] for k in ("tp", "fp", "fn")))
    for scene in aggregate_by_scene.values():
        for label in scene["by_label"].values():
            for kind in ("baseline", "current"):
                label.setdefault(kind, summarize(0, 0, 0))
    return {"schema_version": 1, "manifest": run_manifest(), "iou_threshold": threshold, "samples": rows, "aggregate": aggregate,
            "aggregate_by_scene": aggregate_by_scene,
            "failed_samples": sum("error" in row for row in rows),
            "note": "框级指标仅比较人工标注范围；两版均排除执行失败样本，类别按文本匹配。不是穿戴归属或整体安全准确率。"}
