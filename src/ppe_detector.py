"""SH17 / Far-PPE specialist detector; labels are normalized from checkpoint names."""
import os
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PPE_WEIGHTS = ROOT / ".venv/models/sh17-yolo8s.pt"
FAR_PPE_WEIGHTS = ROOT / ".runtime/models/far-ppe-yolov8s-p2-corrected-labels.pt"

PPE_LABEL_MAP = {
    "person": "person",
    "Person": "person",
    "helmet": "helmet",
    "hard-hat": "helmet",
    "safety-vest": "safety vest",
    "safety_vest": "safety vest",
    "safety vest": "safety vest",
    "vest": "safety vest",
    "head": "head",
    "no_helmet": "head",
    "no-helmet": "head",
}


def resolve_ppe_weights(model_path=None):
    if model_path is not None:
        return Path(model_path)
    override = os.environ.get("OPENVISION_PPE_WEIGHTS")
    if override and Path(override).is_file():
        return Path(override)
    if FAR_PPE_WEIGHTS.is_file():
        return FAR_PPE_WEIGHTS
    return DEFAULT_PPE_WEIGHTS


class PPEDetector:
    def __init__(self, model_path=None):
        path = resolve_ppe_weights(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"PPE weights not found: {path}. Run download_ppe_evaluation.py first.")
        self.model_path = path
        self.model = YOLO(str(path))
        self.names = self.model.names
        self.source_tag = "FarPPE" if path == FAR_PPE_WEIGHTS else "SH17"

    def predict(self, image, conf=.3, imgsz=None):
        if imgsz is None:
            from src.execution_context import SMALL_OBJECTS
            has_hd = hasattr(image, "size") and min(image.size) >= 680
            imgsz = 960 if (SMALL_OBJECTS.get() or has_hd) else 640
        result = self.model(image, conf=conf, imgsz=int(imgsz), verbose=False)[0]
        found = []
        for b in result.boxes:
            raw_name = self.names[int(b.cls.item())]
            mapped = PPE_LABEL_MAP.get(raw_name) or PPE_LABEL_MAP.get(str(raw_name).lower())
            if mapped:
                found.append({
                    "label": mapped,
                    "score": round(float(b.conf.item()), 4),
                    "bbox": b.xyxy[0].tolist(),
                    "source": self.source_tag,
                })
        return found
