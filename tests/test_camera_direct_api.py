"""Exercise the same non-queued HTTP route used by the camera browser."""
import base64
import io
import json
import unittest
from types import SimpleNamespace

import gradio as gr
from fastapi.testclient import TestClient
from PIL import Image

from src.camera_workbench import CameraSession, build_camera_workbench


class CameraDirectApiTests(unittest.TestCase):
    def test_start_frame_pause_and_resume_share_one_session(self):
        with gr.Blocks() as page:
            build_camera_workbench()
        client = TestClient(page.app)
        session = 'camera-direct-test'

        def call(name, data):
            response = client.post('/gradio_api/run/' + name,
                                   json={'data': data, 'session_hash': session})
            self.assertEqual(response.status_code, 200, response.text)
            return response.json()['data']

        call('CameraSession', [])
        state_id = next(i for i, block in page.blocks.items() if isinstance(block, gr.State))
        state = page.state_holder[session][state_id]
        self.assertIsInstance(state, CameraSession)
        state.detector = SimpleNamespace(
            model=SimpleNamespace(names={0: 'person'}),
            predict_targets=lambda image, targets, conf: [{'label': 'person', 'bbox': [2, 2, 16, 16]}])
        buffer = io.BytesIO()
        Image.new('RGB', (20, 20), 'white').save(buffer, format='JPEG')
        frame = json.dumps(dict(epoch='test',seq=1,captured_ms=123,
            image='data:image/jpeg;base64,' + base64.b64encode(buffer.getvalue()).decode()))

        self.assertTrue(call('configure', [None, '人', '通用识别'])[2]['active'])
        output = call('received', [None, frame, .35, '清晰（640）'])
        self.assertIn('data-ov-detection', output[0])
        self.assertIn('1 个目标', output[1])
        self.assertFalse(call('lambda_1', [None])[2]['active'])
        for output in call('received', [None, frame, .35, '清晰（640）']):
            self.assertEqual(output['__type__'], 'update')
            self.assertNotIn('value', output)
            self.assertNotIn('value', output.get('props', {}))
        call('configure', [None, '人', '通用识别'])
        self.assertIn('1 个目标', call('received', [None, frame, .35, '清晰（640）'])[1])
        client.close()


if __name__ == '__main__':
    unittest.main()

