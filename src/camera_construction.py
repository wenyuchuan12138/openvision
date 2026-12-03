"""Live construction safety inspection with merged single-person state boxes and hover details."""
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image
from src.execution_context import OUTPUT_ROOT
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
        # Only show unmatched orphan equipment so matched workers stay a single clean box.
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


def inspect_frame(frame, threshold, far_range=False, details=False, include_equipment=False):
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
            if not details:
                return picture, result.message
            return picture, result.message, build_live_construction_boxes(
                result.details, include_equipment=include_equipment
            )
        finally:
            OUTPUT_ROOT.reset(token)
