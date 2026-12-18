import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from src.studio import Studio
from src.video_reports import event_rows, event_target, runtime_report


def record():
    person=lambda key,status: {'track_id':key,'bbox':[2,2,20,20],
        'decision':{'status':status,'checks':{'helmet':status}},'evidence':{},'association_reliable':False}
    return {'id':'test','status':'success','filename':'test.avi','progress':1.,'processed_seconds':3.,'error':None,'profile':{'checks':['helmet']},
        'frames':[{'time':2.,'image':'f0.png','original':'o0.png','persons':[person('1:1','unknown'),person('1:2','not_satisfied')]},
                  {'time':3.,'image':'f1.png','original':'o1.png','persons':[person('1:2','unknown')]}],
        'events':[{'id':1,'track_id':'1:2','check':'helmet','start':0.,'confirmed_at':2.,'last_observed':3.,
                   'end_reason':'task_ended','keyframes':['f0.png','f1.png']}],
        'reviews':[], 'elapsed_seconds':8.,'decoded_seconds':4.,'tracking_calls':20,'processing_fps':2.5}


class VideoReportTests(unittest.TestCase):
    def test_follow_up_respects_explicit_review_selection(self):
        from src.video_search import search_video
        with tempfile.TemporaryDirectory() as directory:
            ctrl = Studio(directory)
            self.addCleanup(ctrl.close)
            ctrl.kind = 'video'
            ctrl.video.record = record()
            ctrl.select('0')
            question = '帮我继续跟着刚才那个人'
            with self.assertRaisesRegex(ValueError, '请先'):
                search_video(ctrl.video.record, question)
            ctrl.select_track('1:2')
            _, hits = search_video(ctrl.video.record, question, selected_track=ctrl.selected_track)
            self.assertEqual([value for _, value in hits], ['test|0|1:2', 'test|1|1:2'])
            ctrl.select('1')
            self.assertIsNone(ctrl.selected_track)
            with self.assertRaises(ValueError):
                ctrl.select_track('1:1')

    def test_construction_search_response(self):
        import asyncio
        import gradio as gr
        from gradio.state_holder import SessionState
        from src.studio_web import build_studio

        with gr.Blocks() as demo:
            build_studio()
        fn = next(f for f in demo.fns.values() if f.fn.__name__ == 'search_frames')
        self.assertTrue(fn.queue)  # Visual verification may span many frames.
        with tempfile.TemporaryDirectory() as directory:
            ctrl = Studio(directory)
            self.addCleanup(ctrl.close)
            ctrl.kind = 'video'
            ctrl.video.record = record()
            session = SessionState(demo)
            session[fn.inputs[0]._id] = ctrl
            image = Path(directory) / 'frame.png'
            Image.new('RGB', (32, 32)).save(image)
            with patch.object(ctrl.video, 'frame_path', return_value=str(image)):
                response = asyncio.run(demo.process_api(
                    fn, [None, '追踪1： 1', 'result'], state=session))
            data = response['data']
            self.assertEqual(data[1]['value'], 'test|0|1:1')
            self.assertEqual(data[3], '0')
            self.assertNotIn('frames', data[-6].model_dump_json())
            self.assertEqual(fn.trigger_mode, 'once')
            self.assertIn('inert = true', fn.js)
            for event in demo.fns.values():
                if getattr(event.fn, '__name__', '') in {'focus_track', 'locate_hit', 'reset_search'}:
                    self.assertEqual(event.concurrency_id, fn.concurrency_id)
                    self.assertEqual(event.concurrency_limit, 1)
            with patch.object(ctrl.video, 'frame_path', return_value=str(image)):
                group = fn.fn(ctrl, '只看工人', 'result')
                self.assertIsNone(group[1]['value'])
                self.assertIsNone(ctrl.selected_track)
                self.assertEqual(len(ctrl.video_matches), 3)
                previous = ctrl.video_matches
                for question in ('继续跟着他', '找离他最近的人', '找走近他的人'):
                    result = fn.fn(ctrl, question, 'result')
                    self.assertIn('选择具体轨迹', result[0])
                    self.assertEqual(result[1], gr.skip())
                    self.assertFalse(result[2]['visible'])
                    self.assertIs(ctrl.video_matches, previous)
                locate = next(f.fn for f in demo.fns.values() if f.fn.__name__ == 'locate_hit')
                with self.assertRaises(gr.Error):
                    locate(ctrl, 'test|0|1:99', 'result')
                locate(ctrl, 'test|0|1:2', 'result')
                self.assertEqual(fn.fn(ctrl, '继续跟着他', 'result')[1]['value'], 'test|0|1:2')

    def test_general_report_counts_object_observations(self):
        from src.video_reports import report_html
        r = record()
        r.update(scene='general', query='杯子', events=[])
        for frame in r['frames']:
            frame['persons'] = []
            frame['objects'] = [{'label': 'cup', 'verification': {'status': 'unknown'}}]
        result = runtime_report(r)
        self.assertEqual(result['object_observations'], 2)
        self.assertEqual(result['person_observations'], 0)
        self.assertEqual(result['unknown_observation_fraction'], 1)
        self.assertNotIn('疑似事件', report_html(r))

    def test_event_target_uses_matching_person_and_evidence(self):
        r=record()
        self.assertEqual(event_target(r,'1'),('0','1:2'))
        r['frames'][0]['persons']=r['frames'][0]['persons'][:1]
        self.assertEqual(event_target(r,'1'),('1','1:2'))
        r['events'][0]['keyframes']=[]
        with self.assertRaises(ValueError): event_target(r,'1')
        with self.assertRaises(ValueError): event_target(r,'missing')

    def test_review_summary_is_frame_scoped_and_latest(self):
        r=record()
        r['reviews']=[{'frame_index':0,'track_id':'1:2','decision':'not_satisfied'},
                      {'frame_index':0,'track_id':'1:2','decision':'satisfied'}]
        before=copy.deepcopy(r)
        self.assertEqual(event_rows(r)[0][-1],'2.00秒：符合')
        self.assertEqual(r,before)

    def test_metrics_do_not_claim_accuracy_or_invent_old_coverage(self):
        r=record();report=runtime_report(r)
        self.assertAlmostEqual(report['unknown_observation_fraction'],2/3)
        self.assertEqual(report['wall_seconds_per_source_second'],2)
        self.assertEqual(report['mean_confirmation_delay_seconds'],2)
        self.assertIsNone(report['accuracy']['id_switches'])
        del r['decoded_seconds']
        self.assertIsNone(runtime_report(r)['wall_seconds_per_source_second'])
        self.assertIsNone(runtime_report({})['unknown_observation_fraction'])

    def test_studio_report_and_web_navigation_keep_target_on_poll(self):
        import gradio as gr
        from src.studio_web import build_studio
        with gr.Blocks(): callbacks=build_studio()
        with tempfile.TemporaryDirectory() as directory:
            c=Studio(directory);c.kind='video';c.video.record=record()
            image=Path(directory)/'frame.png';Image.new('RGB',(32,32)).save(image)
            with patch.object(c.video,'frame_path',return_value=str(image)):
                result=callbacks['locate_event'](c,'1','result')
                self.assertEqual(result[0],'0')
                self.assertEqual(result[7]['value'],'1:2')
                self.assertEqual(callbacks['poll'](c,'','result')[10]['value'],'1:2')
                report=json.loads(Path(c.export_report()).read_text(encoding='utf-8'))
                self.assertEqual(report['events'],1)
                self.assertEqual(report['event_rows'][0][1],'1:2')
                c.kind='image'
                self.assertEqual(c.event_panel()[0],[])
                with self.assertRaises(ValueError): c.export_report()
            c.close()

    def test_notebook_event_navigation(self):
        from src.studio_widgets import studio_widgets
        with tempfile.TemporaryDirectory() as directory:
            c=Studio(directory);c.kind='video';c.video.record=record()
            image=Path(directory)/'frame.png';Image.new('RGB',(32,32)).save(image)
            with patch('src.studio_widgets.Studio',return_value=c), patch.object(c.video,'frame_path',return_value=str(image)), \
                 patch('IPython.display.display'),patch('IPython.display.clear_output'):
                controls=studio_widgets().controls
                controls['refresh']()
                controls['event_pick'].value='1';controls['event_open'].click()
                self.assertEqual(controls['track'].value,'1:2')
                self.assertEqual(controls['tabs'].selected_index,1)
                self.assertIn('尚未评估',controls['runtime'].value)
            c.close()
