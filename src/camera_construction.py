"""Live construction safety inspection with merged single-person state boxes and deep focus boost."""
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image
from src.execution_context import OUTPUT_ROOT
from src.focus_enhancer import calculate_ios, enhance_focus_crop
from src.postprocess import duplicate_box
from src.spatial_analyzer import STATUS_TEXT


@lru_cache(maxsize=1)
def _shared_api():
    from src.recognition_api import RecognitionAPI
    return RecognitionAPI()


def _format_item_status(status, reason):
    base = STATUS_TEXT.get(status, "无法判断")
    if reason == "distance_or_resolution_insufficient":
        return f"{base}（像素过小·待复核）"
    return base


def build_live_construction_boxes(details, include_equipment=False):
    """Build single-person state boxes (merging helmet/vest into detail text) for clean display."""
    details = details or {}
    detections = details.get("detections") or []
    spatial = details.get("spatial_report") or {}
    boxes = []
    persons = [d for d in detections if d.get("label") == "person"]
    helmets = [d for d in detections if d.get("label") == "helmet"]
    vests = [d for d in detections if d.get("label") == "safety vest"]
    score_by_idx = {i: float(d.get("score", 0.85)) for i, d in enumerate(persons)}
    matched_helmets = set()
    matched_vests = set()

    for i, p in enumerate(spatial.get("person_results") or []):
        pid = p.get("person_id", i + 1)
        if p.get("helmet_match_index") is not None:
            matched_helmets.add(p["helmet_match_index"])
        if p.get("vest_match_index") is not None:
            matched_vests.add(p["vest_match_index"])
        h_status, v_status = p.get("helmet_status"), p.get("vest_status")
        h_reason, v_reason = p.get("helmet_reason"), p.get("vest_reason")
        if h_status == "present" and v_status == "present":
            state = "compliant"
            label = f"人员#{pid} · 穿戴齐全"
        elif h_status == "absent" or v_status == "absent":
            missing = []
            if h_status == "absent":
                missing.append("未戴安全帽")
            if v_status == "absent":
                missing.append("未穿背心")
            state = "violation"
            label = f"人员#{pid} · {'/'.join(missing)}"
        else:
            low_res = "distance_or_resolution_insufficient" in (h_reason, v_reason)
            state = "uncertain"
            label = f"人员#{pid} · {'像素过小待复核' if low_res else '待复核'}"
        detail = (
            f"安全帽：{_format_item_status(h_status, h_reason)} ｜ "
            f"反光背心：{_format_item_status(v_status, v_reason)}"
        )
        boxes.append({
            "bbox": [round(float(v), 2) for v in p["person_bbox"]],
            "label": label,
            "detail": detail,
            "score": round(score_by_idx.get(i, 0.85), 4),
            "state": state,
        })

    if include_equipment:
        for d in detections:
            if d.get("label") in ("helmet", "safety vest"):
                boxes.append({
                    "bbox": [round(float(v), 2) for v in d["bbox"]],
                    "label": d["label"],
                    "detail": "装备候选框",
                    "score": round(float(d.get("score", 0.8)), 4),
                    "state": "compliant",
                })
    else:
        for idx, h in enumerate(helmets):
            if idx not in matched_helmets:
                boxes.append({
                    "bbox": [round(float(v), 2) for v in h["bbox"]],
                    "label": "未归属安全帽",
                    "detail": "未匹配到对应人员头部",
                    "score": round(float(h.get("score", 0.8)), 4),
                    "state": "uncertain",
                })
        for idx, v in enumerate(vests):
            if idx not in matched_vests:
                boxes.append({
                    "bbox": [round(float(v), 2) for v in v["bbox"]],
                    "label": "未归属反光背心",
                    "detail": "未匹配到对应人员躯干",
                    "score": round(float(v.get("score", 0.8)), 4),
                    "state": "uncertain",
                })
    return boxes


def _merge_focus_construction_boxes(base_boxes, focus_boxes, focus_box, frame_size, crop_size, boost_label):
    fw, fh = frame_size
    mw, mh = max(1, crop_size[0]), max(1, crop_size[1])
    fx1, fy1, fx2, fy2 = focus_box
    ox, oy = fx1 * fw, fy1 * fh
    rw, rh = (fx2 - fx1) * fw, (fy2 - fy1) * fh
    merged = [dict(b) for b in base_boxes]
    next_pid = sum(1 for b in merged if str(b.get("label", "")).startswith("人员#")) + 1
    added = 0

    for item in focus_boxes:
        bx1, by1, bx2, by2 = item["bbox"]
        box = [
            round(max(0., ox + bx1 * (rw / mw)), 2),
            round(max(0., oy + by1 * (rh / mh)), 2),
            round(min(float(fw), ox + bx2 * (rw / mw)), 2),
            round(min(float(fh), oy + by2 * (rh / mh)), 2),
        ]
        if box[2] - box[0] < 2.5 or box[3] - box[1] < 2.5:
            continue
        is_person = str(item.get("label", "")).startswith("人员#")
        # Match existing full-frame worker via IoU or SAHI IOS so super-resolved crop upgrades uncertain state
        overlap_idx = next(
            (i for i, existing in enumerate(merged)
             if str(existing.get("label", "")).startswith("人员#") == is_person
             and (duplicate_box(box, existing["bbox"], iou_threshold=.42)
                  or calculate_ios(box, existing["bbox"]) >= .65)),
            None,
        )
        suffix = f" ｜ 框选强度识别（{boost_label}）"
        if overlap_idx is not None:
            existing = merged[overlap_idx]
            if existing.get("state") == "uncertain" and item.get("state") in ("compliant", "violation"):
                old_prefix = existing["label"].split("·", 1)[0].strip()
                new_status = item["label"].split("·", 1)[-1].strip()
                merged[overlap_idx] = {
                    **existing,
                    "label": f"{old_prefix} · {new_status}",
                    "detail": (item.get("detail") or "") + suffix,
                    "state": item["state"],
                }
            continue
        label = item["label"]
        if is_person and "·" in label:
            label = f"人员#{next_pid} · {label.split('·', 1)[1].strip()}"
            next_pid += 1
        merged.append({
            **item,
            "bbox": box,
            "label": label,
            "detail": (item.get("detail") or "") + suffix,
        })
        added += 1
    return merged, added


def inspect_frame(
    frame,
    threshold,
    far_range=False,
    details=False,
    include_equipment=False,
    focus_box=None,
    focus_image=None,
    focus_boost='sr_sahi',
):
    from src.ppe_detector import resolve_ppe_weights
    if not resolve_ppe_weights().is_file():
        from download_ppe_evaluation import main as prepare_ppe
        prepare_ppe()
    with TemporaryDirectory(prefix='openvision-camera-') as directory:
        root = Path(directory)
        source = root / 'frame.png' if far_range else root / 'frame.jpg'
        if far_range:
            frame.save(source, format='PNG')
        else:
            frame.save(source, format='JPEG', quality=92)
        token = OUTPUT_ROOT.set(str(root / 'reports'))
        try:
            result = _shared_api().run(
                'construction',
                str(source),
                threshold=threshold,
                use_ppe=True,
                small_objects=bool(far_range),
            )
            if isinstance(result.picture, Image.Image):
                picture = result.picture.copy()
            else:
                with Image.open(result.picture) as image:
                    picture = image.convert('RGB').copy()
            message = result.message
            boxes = build_live_construction_boxes(result.details, include_equipment=include_equipment)

            if focus_box is not None:
                fx1, fy1, fx2, fy2 = focus_box
                crop = focus_image if focus_image is not None else frame.crop((
                    max(0, round(fx1 * frame.width)),
                    max(0, round(fy1 * frame.height)),
                    min(frame.width, round(fx2 * frame.width)),
                    min(frame.height, round(fy2 * frame.height)),
                ))
                if crop.width >= 8 and crop.height >= 8:
                    magnified, cfg, _ = enhance_focus_crop(crop, boost=focus_boost)
                    focus_src = root / 'focus_zone.png'
                    magnified.save(focus_src, format='PNG')
                    deep_thresh = max(.12, round(float(threshold) * cfg['conf_factor'], 4))
                    deep_text_thresh = max(.14, round(.25 * cfg['conf_factor'], 4))
                    deep_res = _shared_api().run(
                        'construction',
                        str(focus_src),
                        threshold=deep_thresh,
                        text_threshold=deep_text_thresh,
                        use_ppe=True,
                        small_objects=True,
                    )
                    deep_boxes = build_live_construction_boxes(
                        deep_res.details, include_equipment=include_equipment
                    )
                    boxes, added = _merge_focus_construction_boxes(
                        boxes, deep_boxes, focus_box, frame.size, magnified.size, cfg['method_tag']
                    )
                    message = f"框选强度识别（{cfg['method_tag']}）：区域内新增 {added} 个远距目标\n" + message

            if not details:
                return picture, message
            return picture, message, boxes
        finally:
            OUTPUT_ROOT.reset(token)
