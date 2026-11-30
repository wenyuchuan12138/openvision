import json
import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace, ModuleType
from unittest.mock import Mock, patch

from PIL import Image

try:
    import ipywidgets
except ImportError:
    ipywidgets = None

from src.template_editor import TemplateEditor
from src.check_templates import EXAMPLE
from src.recognition_api import RecognitionResult


@unittest.skipIf(ipywidgets is None, "Install requirements-colab.txt for widget tests")
class TemplateEditorTests(unittest.TestCase):
    def test_import_round_trip_and_invalid_import_preserves_edits(self):
        editor = TemplateEditor()
        editor.rows[0]["query"].value = "框出猫"
        saved = editor.text()
        with self.assertRaises(ValueError):
            editor.load('{"version": 1}')
        self.assertEqual(editor.text(), saved)
        other = TemplateEditor()
        other.load(saved)
        self.assertEqual(other.text(), saved)

    def test_scene_switch_omits_query_but_restores_general_text(self):
        editor = TemplateEditor()
        row = editor.rows[0]
        original = row["query"].value
        row["scene"].value = "construction"
        self.assertTrue(row["query"].disabled)
        self.assertEqual(json.loads(editor.text())["checks"][0]["query"], "")
        row["scene"].value = "general"
        self.assertFalse(row["query"].disabled)
        self.assertEqual(row["query"].value, original)

    def test_add_delete_limit_and_busy_state(self):
        editor = TemplateEditor()
        for _ in range(10):
            editor.add.click()
        self.assertEqual(len(editor.rows), 8)
        self.assertTrue(editor.add.disabled)
        editor.rows[-1]["remove"].click()
        self.assertEqual(len(editor.rows), 7)
        self.assertFalse(editor.add.disabled)
        editor.set_busy(True)
        self.assertTrue(all(r["scene"].disabled and r["remove"].disabled for r in editor.rows))
        editor.set_busy(False)
        self.assertFalse(editor.name.disabled)

    def test_empty_form_and_blank_checks_cannot_run(self):
        editor = TemplateEditor()
        editor.add.click()
        with self.assertRaises(ValueError):
            editor.text()
        for row in list(editor.rows):
            row["remove"].click()
        with self.assertRaises(ValueError):
            editor.text()
        editor.load(json.dumps(EXAMPLE))
        self.assertEqual(json.loads(editor.text()), EXAMPLE)

    def test_panel_runs_form_and_downloads_bundle(self):
        from src.template_widgets import template_widgets
        colab = ModuleType("google.colab")
        colab.files = SimpleNamespace(download=Mock())
        api = Mock()
        api.run.return_value = RecognitionResult(Image.new("RGB", (2, 2)), "完成", {})
        upload, single = ipywidgets.FileUpload(), ipywidgets.Button()
        with tempfile.TemporaryDirectory() as directory:
            session = SimpleNamespace(api=api, image_path="image.png", directory=Path(directory))
            with patch.dict("sys.modules", {"google.colab": colab}), patch("IPython.display.display"), patch("IPython.display.clear_output"):
                panel = template_widgets(session, upload, single)
                run = panel.children[0].children[2].children[2]
                run.click()
            self.assertEqual(api.run.call_count, 2)
            self.assertTrue((Path(directory) / "checks.zip").is_file())
            colab.files.download.assert_called_once()
            self.assertFalse(run.disabled or upload.disabled or single.disabled)
