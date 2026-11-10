"""Optional SH17 research detector; labels are read from the actual checkpoint."""
from pathlib import Path
from ultralytics import YOLO

DEFAULT_PPE_WEIGHTS = Path(__file__).resolve().parents[1] / ".venv/models/sh17-yolo8s.pt"


class PPEDetector:
    def __init__(self, model_path=DEFAULT_PPE_WEIGHTS):
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"SH17 weights not found: {path}. Run download_ppe_evaluation.py first.")
        self.model = YOLO(str(path))
        self.names = self.model.names

    def predict(self, image, conf=.3):
        result = self.model(image, conf=conf, verbose=False)[0]
        mapping = {"person": "person", "helmet": "helmet", "safety-vest": "safety vest", "head": "head"}
        return [{"label": mapping[self.names[int(b.cls.item())]],
                 "score": round(float(b.conf.item()), 4), "bbox": b.xyxy[0].tolist(), "source": "SH17"}
                for b in result.boxes if self.names[int(b.cls.item())] in mapping]
