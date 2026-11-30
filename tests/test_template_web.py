import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image
from src.check_templates import EXAMPLE
from src.recognition_api import RecognitionResult
from src.template_web import form_text, form_values, execute


class TemplateWebTests(unittest.TestCase):
    def test_round_trip_disabled_rows_and_construction(self):
        name, *values = form_values(EXAMPLE)
        self.assertEqual(json.loads(form_text(name, values)), EXAMPLE)
        values[6] = "construction"
        self.assertEqual(json.loads(form_text(name, values))["checks"][1]["query"], "")
        values[4] = False
        self.assertEqual(len(json.loads(form_text(name, values))["checks"]), 1)

    def test_invalid_form_does_not_invoke_model(self):
        api = Mock()
        name, *values = form_values(EXAMPLE)
        values[3] = ""
        with self.assertRaises(ValueError):
            execute("image.png", name, values, api)
        api.run.assert_not_called()

    def test_partial_results_export_matches_gallery(self):
        api = Mock()
        api.run.side_effect = [RecognitionResult(Image.new("RGB", (2, 2)), "发现人员", {}), ValueError("无法识别")]
        name, *values = form_values(EXAMPLE)
        with tempfile.TemporaryDirectory() as directory, patch("src.template_web.output_directory", return_value=Path(directory)):
            gallery, summary, report, path = execute("image.png", name, values, api)
            self.assertEqual(len(gallery), 1)
            self.assertIn("执行失败", summary)
            with zipfile.ZipFile(path) as bundle:
                self.assertEqual(json.loads(bundle.read("report.json")), report)
                self.assertIn("check_1.png", bundle.namelist())
