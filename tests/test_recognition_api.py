import unittest
from src.recognition_api import RecognitionAPI, RecognitionResult
from src.execution_context import SMALL_OBJECTS


class RecognitionAPITests(unittest.TestCase):
    def test_small_object_setting_is_scoped_and_restored_on_failure(self):
        api = RecognitionAPI(backend=object())
        observed = []
        def handle(*args):
            observed.append(SMALL_OBJECTS.get())
            return RecognitionResult(None, '', {}, scene='probe')
        api.register('probe', handle)
        api.run('probe', 'unused', small_objects=True)
        api.run('probe', 'unused')
        self.assertEqual(observed, [True, False])
        self.assertFalse(SMALL_OBJECTS.get())
        def fail(*args):
            self.assertTrue(SMALL_OBJECTS.get())
            raise RuntimeError('inference failed')
        api.register('failure', fail)
        with self.assertRaises(RuntimeError):
            api.run('failure', 'unused', small_objects=True)
        self.assertFalse(SMALL_OBJECTS.get())

    def test_registered_scene_appears_in_catalog_and_resolves_title(self):
        api = RecognitionAPI(backend=object())
        api.register("warehouse", lambda *args: RecognitionResult(None, "", {}, scene="warehouse"), title="仓库检查")
        self.assertEqual(api.resolve_scene("仓库检查"), "warehouse")
        self.assertIn("warehouse", [s.key for s in api.available_scenes()])
        self.assertEqual(api.resolve_scene("通用图片理解"), "general")

    def test_mismatched_scene_result_is_rejected(self):
        api = RecognitionAPI(backend=object())
        api.register("custom", lambda *args: RecognitionResult(None, "", {}))
        with self.assertRaises(TypeError):
            api.run("custom", "unused")

    def test_extension_and_serializable_report_exclude_picture(self):
        api = RecognitionAPI(backend=object())
        api.register("custom", lambda *args: RecognitionResult(object(), "done", {"count": 1}, scene="custom"))
        result = api.run("custom", "unused")
        self.assertEqual(result.report(), {"schema_version": 1, "scene": "custom", "message": "done", "details": {"count": 1}})
        with self.assertRaises(ValueError):
            api.register("custom", lambda *args: None)
        with self.assertRaises(ValueError):
            api.run("missing", "unused")
