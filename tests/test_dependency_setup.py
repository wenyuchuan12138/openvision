import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from src.dependency_setup import ensure_dependencies
from importlib.metadata import version as real_version


class DependencySetupTests(unittest.TestCase):
    def test_build_suffix_does_not_require_restart(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "requirements.txt"
            path.write_text("torch>=2", encoding="utf-8")
            with patch("src.dependency_setup.metadata.version", return_value="2.13.0"), patch("src.dependency_setup.sys", SimpleNamespace(modules={"torch": SimpleNamespace(__version__="2.13.0+cu128")}, executable="python")), patch("src.dependency_setup.subprocess.run") as run:
                self.assertEqual(ensure_dependencies(path), "ready")
                run.assert_not_called()

    def test_already_loaded_matching_version_skips_install(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "requirements.txt"
            path.write_text("transformers>=5,<6", encoding="utf-8")
            with patch("src.dependency_setup.metadata.version", side_effect=lambda name: "5.13.1" if name == "transformers" else real_version(name)), patch("src.dependency_setup.sys", SimpleNamespace(modules={"transformers": SimpleNamespace(__version__="5.13.1")}, executable="python")), patch("src.dependency_setup.subprocess.run") as run:
                self.assertEqual(ensure_dependencies(path), "ready")
                run.assert_not_called()

    def test_actual_loaded_version_mismatch_requires_restart(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "requirements.txt"
            path.write_text("transformers>=5,<6", encoding="utf-8")
            with patch("src.dependency_setup.metadata.version", side_effect=lambda name: "5.13.1" if name == "transformers" else real_version(name)), patch("src.dependency_setup.sys", SimpleNamespace(modules={"transformers": SimpleNamespace(__version__="4.50.0")}, executable="python")), patch("src.dependency_setup.subprocess.run") as run:
                with self.assertRaisesRegex(RuntimeError, "磁盘与内存"):
                    ensure_dependencies(path)
                run.assert_not_called()
