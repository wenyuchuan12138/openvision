import os
os.environ.setdefault("YOLO_CONFIG_DIR", str(__import__('pathlib').Path(__file__).resolve().parents[1] / ".venv/evaluation_config"))
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from src import recognition_service as app


class AppSessionTests(unittest.TestCase):
    def test_request_outputs_and_click_state_are_isolated(self):
        with tempfile.TemporaryDirectory() as directory:
            original = Path.cwd()
            try:
                os.chdir(directory)
                image = Image.new("RGB", (100, 80))
                cup = {"label": "cup", "score": .8, "bbox": [10, 10, 30, 30]}
                with patch.object(app, "run_detection", return_value=([cup], image)):
                    a = app.openvision_predict("unused", "cup.", .3, .25, "通用检测", "仅目标检测", return_state=True)
                with patch.object(app, "run_detection", return_value=([], image)):
                    b = app.openvision_predict("unused", "cup.", .3, .25, "通用检测", "检测 + SAM分割", return_state=True)
                self.assertEqual(a[3], [cup])
                self.assertEqual(b[3], [])
                folders = list(Path("outputs/runs").iterdir())
                self.assertEqual(len(folders), 2)
                for folder in folders:
                    saved = json.loads((folder / "report.json").read_text(encoding="utf-8"))
                    self.assertEqual(saved["prompt"], "cup.")
                    self.assertEqual(saved["detection_mode"], "通用检测")
            finally:
                os.chdir(original)

    def test_generic_sam_accepts_non_construction_classes(self):
        with tempfile.TemporaryDirectory() as directory:
            original = Path.cwd()
            try:
                os.chdir(directory)
                cup = {"label": "cup", "score": .8, "bbox": [10, 10, 30, 30]}
                with patch.object(app, "run_detection", return_value=([cup], Image.new("RGB", (100, 80)))), patch.object(app, "get_segmenter") as getter:
                    getter.return_value.segment.return_value = []
                    output = app.openvision_predict("unused", "cup.", .3, .25, "通用检测", "检测 + SAM分割")
                self.assertEqual(len(output), 3)  # legacy callback contract
                self.assertEqual(getter.return_value.segment.call_args.kwargs["detections"], [cup])
            finally:
                os.chdir(original)


if __name__ == "__main__":
    unittest.main()
