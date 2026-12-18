import ast
import io
import json
import re
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from src.colab_runner import NotebookSession
from src.vision_language import QwenVisionLanguage


class Backend:
    @staticmethod
    def general_submit(image, query, threshold, text_threshold, state):
        count = state.get("calls", 0)+1
        return Image.new("RGB", (20, 20)), [{"role": "assistant", "content": str(count)}], {"count": count}, {"calls": count}

    @staticmethod
    def construction_submit(*args):
        return Image.new("RGB", (20, 20)), None, "工地报告", []


class ColabTests(unittest.TestCase):
    def test_old_notebook_cell_opens_unified_workbench(self):
        from src.colab_runner import show_notebook_ui

        with patch('src.web_launch.launch_web') as launch:
            self.assertIs(show_notebook_ui(), launch.return_value)
        launch.assert_called_once_with()

    def setUp(self):
        self.session = NotebookSession(Backend())
        self.addCleanup(self.session.close)
        buffer = io.BytesIO()
        Image.new("RGB", (20, 20)).save(buffer, format="PNG")
        self.data = buffer.getvalue()

    def test_upload_followup_and_mode_switch_reset(self):
        self.session.load_image(self.data)
        self.assertEqual(self.session.ask("杯子")["details"]["count"], 1)
        self.assertEqual(self.session.ask("有几个")["details"]["count"], 2)
        self.session.ask("", mode="工地安全检测")
        self.assertEqual(self.session.ask("杯子")["details"]["count"], 1)
        self.session.load_image(self.data)
        self.assertEqual(self.session.state, {})

    def test_invalid_upload_cannot_reuse_old_image(self):
        self.session.load_image(self.data)
        self.session.ask("杯子")
        with self.assertRaises(Exception):
            self.session.load_image(b"not an image")
        with self.assertRaises(ValueError):
            self.session.ask("有几个")
        with self.assertRaises(ValueError):
            self.session.export()

    def test_download_contains_only_result_and_report(self):
        self.session.load_image(self.data)
        self.session.ask("杯子")
        with zipfile.ZipFile(self.session.export()) as bundle:
            self.assertEqual(set(bundle.namelist()), {"result.png", "report.json"})
            self.assertEqual(json.loads(bundle.read("report.json"))["query"], "杯子")

    def test_notebook_cells_parse_and_repository_pattern_accepts_configured_repo(self):
        notebook = json.loads((Path(__file__).resolve().parents[1] / "notebooks/openvision_colab.ipynb").read_text(encoding="utf-8"))
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            tree = ast.parse("".join(cell["source"]))
            self.assertEqual(cell["outputs"], [])
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "fullmatch":
                    self.assertTrue(re.fullmatch(node.args[0].value, "https://github.com/wenyuchuan12138/openvision.git"))

    def test_language_probe_records_failed_cases_without_uploads(self):
        import runpy
        rows = []
        with patch("src.video_search.search_video", side_effect=ValueError("模型未确认")), patch("builtins.print"):
            probe = runpy.run_path("tests/colab_video_language.py")
            with self.assertRaises(AssertionError):
                probe["main"](rows)
        self.assertEqual(len(rows), 28)
        self.assertTrue(all(not row["passed"] and row["error"] == "模型未确认" for row in rows))
        self.assertEqual(rows[0]["expected"], ["order|0|1:2|1.0", "order|1|1:3"])
        self.assertEqual(rows[-7]["selected"], "1:2")
        self.assertEqual(rows[-6]["previous"], ["probe|0|1:2|0.75"])

    def test_t4_profile_uses_fp16_without_loading_weights(self):
        import torch
        with patch("torch.cuda.is_available", return_value=True), patch("torch.cuda.is_bf16_supported", return_value=False), patch("transformers.AutoProcessor.from_pretrained"), patch("transformers.Qwen3VLForConditionalGeneration.from_pretrained") as loader:
            QwenVisionLanguage("mock-model")
            self.assertEqual(loader.call_args.kwargs["dtype"], torch.float16)

    def test_offline_language_probe_checks_inputs_and_keeps_original_answers(self):
        import runpy
        from src import model_providers
        replay = runpy.run_path("tests/language_replay.py")["run_suite"]
        model = object.__new__(QwenVisionLanguage)
        model.generate = lambda *args: {"visual": "穿蓝衣"}
        image = Image.new("RGB", (5, 5))
        def exercise(rows):
            response = model_providers.get_vlm().generate("prompt", {"id": 1}, [image])
            self.assertEqual(response.pop("visual"), "穿蓝衣")
            return False
        data = {}
        with patch("runpy.run_path", return_value={"main": exercise}):
            with self.assertRaisesRegex(AssertionError, "未全部通过"):
                replay(data, model=model)
            saved = json.loads(json.dumps(data))
            self.assertEqual(saved["calls"][0]["answer"], {"visual": "穿蓝衣"})
            with self.assertRaisesRegex(AssertionError, "未全部通过"):
                replay({}, recorded=saved)
            image.putpixel((0, 0), (1, 0, 0))
            with self.assertRaisesRegex(AssertionError, "输入已变化"):
                replay({}, recorded=saved)
            with self.assertRaisesRegex(ValueError, "旧报告"):
                replay({}, recorded={"cases": []})


if __name__ == "__main__":
    unittest.main()
