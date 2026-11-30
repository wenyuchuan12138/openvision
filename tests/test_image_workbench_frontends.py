import tempfile
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from src.recognition_api import RecognitionResult
from src.image_workbench import ImageWorkbench


class Backend:
    def run(self, scene, image, query, state, *parameters):
        return RecognitionResult(Image.open(image).convert('RGB'), '目标已识别',
            {'objects': [{'object_id': 1, 'label': 'person', 'bbox': [1, 1, 30, 30]}]},
            {'history': []}, scene=scene)


class FrontendTests(unittest.TestCase):
    def test_gradio_registered_callbacks_complete_workflow(self):
        import gradio as gr
        from src.image_workbench_web import build_image_workbench
        with tempfile.TemporaryDirectory() as directory:
            c = ImageWorkbench(Path(directory)/'records', Backend())
            path = Path(directory)/'a.png'; Image.new('RGB', (40, 40)).save(path)
            with gr.Blocks() as demo:
                callbacks = build_image_workbench()
            params = ['site', ['helmet', 'vest'], ['vest'], .3, .25, False]
            list(callbacks['run'](c, [str(path)], 'general', 'person', *params))
            identity = c.ids[0]
            image, summary, evidence, boxes, persons, record = callbacks['show'](c, identity, 'result', '', 'all')
            self.assertEqual(image.size, (40, 40))
            self.assertEqual(boxes[0][0], 'person')
            callbacks['review'](c, identity, boxes, persons, 'review')
            callbacks['save_all'](c)
            self.assertEqual(len(c.store.records()), 1)
            callbacks['open_history'](c, [identity])
            self.assertEqual(c.workspace.tasks[c.ids[0]]['reviews'][0]['note'], 'review')
            self.assertTrue(demo.config['dependencies'])
            c.close()

    def test_notebook_buttons_execute_review_save_history(self):
        from src.image_workbench_widgets import image_workbench_widgets
        with tempfile.TemporaryDirectory() as directory:
            c = ImageWorkbench(Path(directory)/'records', Backend())
            path = Path(directory)/'a.png'; Image.new('RGB', (40, 40)).save(path)
            with patch('src.image_workbench_widgets.ImageWorkbench', return_value=c), patch('IPython.display.display'), patch('IPython.display.clear_output'):
                panel = image_workbench_widgets()
                controls = panel.controls
                controls['upload'].value = ({'name': 'a.png', 'type': 'image/png', 'size': path.stat().st_size,
                    'last_modified': datetime.now(timezone.utc), 'content': memoryview(path.read_bytes())},)
                controls['run'].click()
                deadline = time.monotonic()+10
                while controls['run'].disabled and time.monotonic() < deadline:
                    time.sleep(.01)
                self.assertFalse(controls['run'].disabled)
                self.assertEqual(c.workspace.tasks[c.ids[0]]['status'], 'success')
                controls['review'].click()
                self.assertEqual(len(c.workspace.tasks[c.ids[0]]['reviews']), 1)
                controls['save'].click(); controls['refresh'].click()
                self.assertEqual(len(controls['history'].options), 1)
                self.assertIn('已保存', controls['message'].value)
                controls['history'].value = (c.ids[0],)
                controls['open'].click()
                self.assertEqual(c.workspace.tasks[c.ids[0]]['reviews'][0]['version'], 1)
            c.close()


if __name__ == '__main__':
    unittest.main()
