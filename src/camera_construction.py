"""Live construction safety inspection with far-range slicing and structured tracking boxes."""
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image
from src.execution_context import OUTPUT_ROOT


@lru_cache(maxsize=1)
def _shared_api():
    from src.recognition_api import RecognitionAPI
    return RecognitionAPI()


def build_live_construction_boxes(details):
    """Convert spatial safety report and PPE detections into browser-trackable boxes."""
    details = details or {}
    detections = details.get("detections") or []
    spatial = details.get("spatial_report") or {}
    boxes = []
    persons = [d for d in detections if d.get("label") == "person"]
    score_by_idx = {i: float(d.get("score", 0.85)) for i, d in enumerate(persons)}
    for i, p in enumerate(spatial.get("person_results") or []):
        pid = p.get("person_id", i + 1)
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
        boxes.append({
            "bbox": [round(float(v), 2) for v in p["person_bbox"]],
            "label": label,
            "score": round(score_by_idx.get(i, 0.85), 4),
            "state": state,
        })
    label_cn = {"helmet": "安全帽", "safety vest": "反光背心"}
    for d in detections:
        if d.get("label") in label_cn:
            boxes.append({
                "bbox": [round(float(v), 2) for v in d["bbox"]],
                "label": label_cn[d["label"]],
                "score": round(float(d.get("score", 0.8)), 4),
                "state": "compliant",
            })
    return boxes


def inspect_frame(frame, threshold, far_range=False, details=False):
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
            return picture, result.message, build_live_construction_boxes(result.details)
        finally:
            OUTPUT_ROOT.reset(token)
