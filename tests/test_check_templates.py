import copy
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import Mock

from PIL import Image
from src.check_templates import EXAMPLE, parse_template, run_template, export_results
from src.recognition_api import RecognitionResult


class CheckTemplateTests(unittest.TestCase):
    def test_invalid_templates_never_start_inference(self):
        invalid = [[], {**EXAMPLE, "version": True}, {**EXAMPLE, "checks": []},
                   {**EXAMPLE, "checks": EXAMPLE["checks"] * 5}]
        for field, value in [("scene", "unknown"), ("query", ""), ("name", "")]:
            data = copy.deepcopy(EXAMPLE)
            data["checks"][1][field] = value
            invalid.append(data)
        data = copy.deepcopy(EXAMPLE)
        data["checks"][1] = {"name": "工地", "scene": "construction", "query": "只检测红帽"}
        invalid.append(data)
        for data in invalid:
            api = Mock()
            with self.subTest(data=data), self.assertRaises(ValueError):
                run_template(api, "image.png", json.dumps(data))
            api.run.assert_not_called()

    def test_checks_have_independent_state_and_keep_partial_success(self):
        states = []
        def recognize(scene, image, query, state):
            self.assertEqual(state, {})
            states.append(state)
            state["objects"] = ["previous detection"]
            if query == "框出汽车":
                raise ValueError("模型暂不可用")
            return RecognitionResult(Image.new("RGB", (3, 3)), "未检出", {"count": 0})
        api = Mock()
        api.run.side_effect = recognize
        report, pictures = run_template(api, "image.png", json.dumps(EXAMPLE))
        self.assertIsNot(states[0], states[1])
        self.assertEqual([r["execution"] for r in report["checks"]], ["completed", "error"])
        self.assertEqual(set(pictures), {"check_1.png"})
        self.assertNotIn("compliant", report["checks"][0])
        with tempfile.TemporaryDirectory() as directory:
            path = export_results(Path(directory) / "checks.zip", report, pictures)
            with zipfile.ZipFile(path) as bundle:
                self.assertEqual(set(bundle.namelist()), {"report.json", "template.json", "check_1.png"})
                self.assertEqual(json.loads(bundle.read("report.json")), report)
                with bundle.open("check_1.png") as stream:
                    self.assertEqual(Image.open(stream).size, (3, 3))

    def test_construction_uses_explicit_empty_query(self):
        data = {"version": 1, "name": "工地", "checks": [
            {"name": "穿戴", "scene": "construction", "query": ""}]}
        api = Mock()
        api.run.return_value = RecognitionResult(Image.new("RGB", (1, 1)), "待确认", {}, scene="construction")
        report, _ = run_template(api, "image.png", json.dumps(data))
        api.run.assert_called_once_with("construction", "image.png", "", state={})
        self.assertEqual(report["checks"][0]["scene"], "construction")

    def test_duplicate_names_and_oversized_input_rejected(self):
        data = copy.deepcopy(EXAMPLE)
        data["checks"][1]["name"] = data["checks"][0]["name"]
        for text in [json.dumps(data), " " * 20001, "not json"]:
            with self.assertRaises(ValueError):
                parse_template(text)
