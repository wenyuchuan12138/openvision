import unittest
import base64
import io
import json
from unittest.mock import patch
from types import SimpleNamespace
from PIL import Image
from src.camera_workbench import CameraSession, build_camera_workbench, camera_plan, unpack_camera_payload, decode_camera_frame


class Detector:
    model=SimpleNamespace(names={0:'person',1:'cup'})
    def __init__(self): self.items=[]
    def predict_targets(self, image, targets, conf):
        return self.items if targets == ['__all__'] else [d for d in self.items if d['label'] in targets]


class CameraTests(unittest.TestCase):
    def test_construction_dispatch_and_stop(self):
        session = CameraSession()
        session.configure('', mode='工地检查')
        frame = Image.new('RGB',(30,30))
        with patch('src.camera_construction.inspect_frame', return_value=(frame,'无法确认')) as inspect:
            _, message = session.process(frame)
            self.assertIn('无法确认',message)
            inspect.assert_called_once()
        def stopping(*args):
            session.close()
            return frame, 'late'
        session.configure('', mode='工地检查')
        with patch('src.camera_construction.inspect_frame',side_effect=stopping):
            self.assertEqual(session.process(frame),(None,None))
    def test_all_objects_returns_multiple_supported_classes(self):
        detector = Detector()
        detector.items = [{'label':'person','bbox':[2,2,15,15]}, {'label':'cup','bbox':[25,25,40,40]}]
        session = CameraSession(detector)
        session.configure('所有物体')
        frame, message = session.process(Image.new('RGB',(50,50),'white'))
        self.assertIn('2 个目标',message)
        self.assertNotEqual(frame.getpixel((2,2)),(255,255,255))
        self.assertNotEqual(frame.getpixel((25,25)),(255,255,255))
    def test_timestamp_validation(self):
        for timestamp in ['<script>', float('nan'), -1, True]:
            with self.assertRaises(ValueError):
                unpack_camera_payload(json.dumps({'captured_ms':timestamp,'image':'x','epoch':'test','seq':1}))
    def test_camera_control_words_and_conditions(self):
        for query in ['人', '实时识别人', '请持续追踪杯子', '寻找手机']:
            self.assertTrue(camera_plan(query).targets)
        self.assertEqual(camera_plan('实时识别红色杯子').attributes, ['red'])
        self.assertEqual(camera_plan('笔').targets, ['pen'])
        self.assertEqual(camera_plan('保温杯').targets, ['thermos'])

    def test_pen_uses_open_vocabulary_detector(self):
        class OpenDetector:
            def predict_targets(self, image, targets, conf):
                self.targets = targets
                return [{'label':'pen','bbox':[2,2,15,15]}]
        detector = OpenDetector()
        session = CameraSession(detector)
        session.configure('笔')
        frame, message = session.process(Image.new('RGB',(20,20),'white'))
        self.assertEqual(detector.targets, ['pen'])
        self.assertIn('1 个目标', message)
        self.assertNotEqual(frame.getpixel((2,2)), (255,255,255))

    def test_found_absent_and_changed_target(self):
        detector=Detector();c=CameraSession(detector);c.configure('杯子')
        image=Image.new('RGB',(100,100),'white')
        detector.items=[{'label':'cup','bbox':[10,10,40,40]}]
        found,_=c.process(image)
        self.assertNotEqual(found.getpixel((10,10)),(255,255,255))
        detector.items=[]
        absent,message=c.process(image)
        self.assertEqual(absent.tobytes(),image.tobytes())
        self.assertIn('未发现',message)
        c.configure('人');detector.items=[{'label':'cup','bbox':[10,10,40,40]}]
        self.assertEqual(c.process(image)[0].tobytes(),image.tobytes())

    def test_stop_during_inference_discards_result(self):
        c=CameraSession(Detector());c.configure('人')
        def predict(image,targets,conf):
            c.close()
            return [{'label':'person','bbox':[1,1,20,20]}]
        c.detector.predict_targets=predict
        self.assertEqual(c.process(Image.new('RGB',(30,30))),(None,None))

    def test_unsupported_and_conditions_do_not_draw(self):
        c=CameraSession(Detector());image=Image.new('RGB',(30,30),'white')
        for query in ['安全帽','红色杯子','']:
            c.configure(query)
            pic,message=c.process(image)
            self.assertEqual(pic.tobytes(),image.tobytes())
            self.assertTrue(message)

    def test_frontend_builds_and_sessions_are_independent(self):
        import gradio as gr
        with gr.Blocks() as ui: callbacks=build_camera_workbench()
        a,b=CameraSession(),CameraSession()
        _, _, active_timer, configured = callbacks['configure'](a,'杯子')
        self.assertIs(configured, a)
        self.assertTrue(active_timer.active)
        self.assertTrue(a.enabled);self.assertFalse(b.enabled)
        a.detector = Detector()
        a.detector.items = [{'label':'cup','bbox':[2,2,15,15]}]
        buffer = io.BytesIO()
        Image.new('RGB',(20,20),'white').save(buffer,format='JPEG')
        data = json.dumps(dict(epoch='test',seq=1,captured_ms=123456,
            image='data:image/jpeg;base64,' + base64.b64encode(buffer.getvalue()).decode()))
        pic, message = callbacks['received'](a,data,.35)
        self.assertIn('1 个目标',message)
        self.assertIn('识别目标：杯子', message)
        self.assertIn('data-ov-detection', pic)
        a.detector.items = []
        pic, message = callbacks['received'](a,data,.35)
        self.assertIn('未发现',message)
        self.assertIsNotNone(pic)
        self.assertIn('尚未收到画面',callbacks['received'](a,'',.35)[1])
        self.assertIn('接收失败',callbacks['received'](a,'invalid',.35)[1])
        _, _, paused_timer = callbacks['suspend'](a, 'paused')
        self.assertFalse(paused_timer.active)
        self.assertEqual(callbacks['received'](a,'invalid',.35),(gr.skip(),gr.skip()))
        self.assertTrue(any(d.get('targets') for d in ui.config['dependencies']))
        frame_event = next(d for d in ui.config['dependencies'] if d.get('js') and 'capture(maxWidth)' in d['js'])
        self.assertFalse(frame_event['queue'])
        self.assertEqual(frame_event['trigger_mode'], 'once')

    def test_tracking_packet_no_return_video_and_empty_frame_clears(self):
        import gradio as gr
        import html
        with gr.Blocks(): callbacks=build_camera_workbench()
        c=CameraSession(Detector());c.configure('杯子')
        buffer=io.BytesIO();Image.new('RGB',(30,30)).save(buffer,format='JPEG')
        packet=json.dumps(dict(epoch='cups-1',seq=12,captured_ms=123,
            image='data:image/jpeg;base64,'+base64.b64encode(buffer.getvalue()).decode()))
        c.detector.items=[{'label':'cup','bbox':[1,1,20,20],'score':.8}]
        result,_=callbacks['received'](c,packet,.25)
        self.assertIn('data-ov-detection',result)
        self.assertNotIn('data:image/jpeg',result)
        decoded=json.loads(html.unescape(result.split('>',1)[1].rsplit('<',1)[0]))
        self.assertEqual((decoded['epoch'],decoded['seq']),('cups-1',12))
        self.assertEqual(decoded['boxes'][0]['label'],'cup')
        c.detector.items=[]
        result,_=callbacks['received'](c,packet,.25)
        self.assertIn('"boxes": []',html.unescape(result))

    def test_busy_model_is_not_an_empty_detection(self):
        import gradio as gr
        with gr.Blocks():
            callbacks = build_camera_workbench()
        session = CameraSession(Detector())
        session.configure('杯子')
        buffer = io.BytesIO()
        Image.new('RGB', (20,20)).save(buffer, format='JPEG')
        packet = json.dumps(dict(epoch='busy', seq=1, captured_ms=100,
            image='data:image/jpeg;base64,'+base64.b64encode(buffer.getvalue()).decode()))
        with patch('src.camera_workbench.MODEL_LOCK') as lock:
            lock.acquire.return_value = False
            result, message = callbacks['received'](session, packet, .25)
        self.assertEqual(result, gr.skip())
        self.assertIn('模型忙', message)

    def test_hd_frame_coordinates_and_size_limits(self):
        import gradio as gr
        import html
        with gr.Blocks():
            callbacks = build_camera_workbench()
        session = CameraSession(Detector())
        session.configure('杯子')
        box = [800,350,940,520]
        session.detector.items = [dict(label='cup',bbox=box,score=.8)]
        def encoded(size):
            buffer = io.BytesIO()
            Image.new('RGB',size).save(buffer,format='JPEG')
            return 'data:image/jpeg;base64,'+base64.b64encode(buffer.getvalue()).decode()
        packet = json.dumps(dict(epoch='hd',seq=1,captured_ms=100,image=encoded((960,540))))
        result,_ = callbacks['received'](session,packet,.25,'高清（960）')
        decoded = json.loads(html.unescape(result.split('>',1)[1].rsplit('<',1)[0]))
        self.assertEqual((decoded['width'],decoded['height']),(960,540))
        self.assertEqual(decoded['boxes'][0]['bbox'],box)
        for size in [(961,1),(1,721)]:
            with self.assertRaises(ValueError):
                decode_camera_frame(encoded(size))
