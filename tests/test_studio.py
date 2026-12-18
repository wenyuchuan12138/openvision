import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from src.studio import Studio
from src.site_profiles import DEFAULT_PROFILE
from src.recognition_api import RecognitionResult


class API:
    def run(self, scene, image, query='', state=None, *args, **kwargs):
        return RecognitionResult(Image.open(image).convert('RGB'),'识别完成',
            {'objects':[{'object_id':1,'label':'cat','bbox':[2,2,20,20]}]}, scene=scene)


class StudioTests(unittest.TestCase):
    def create(self, directory):
        image=Path(directory)/'cat.png';Image.new('RGB',(32,32),'white').save(image)
        c=Studio(Path(directory)/'store',API())
        c.upload([image]);c.start('general','cat',DEFAULT_PROFILE);c.worker.join(10);c.select(None)
        self.assertEqual(c.images.workspace.tasks[c.selected]['status'],'success',c.images.workspace.tasks[c.selected]['error'])
        return c,image

    def test_single_inbox_save_history_restore(self):
        with tempfile.TemporaryDirectory() as directory:
            c,image=self.create(directory)
            self.assertFalse(c.active)
            self.assertEqual(c.result()[0].size,(32,32))
            key=c.save();archive=c.export(key)
            c.upload([image]);self.assertIsNone(c.selected);self.assertIsNone(c.result()[0])
            c.open(key);self.assertEqual(c.kind,'image');self.assertIsNotNone(c.result()[0])
            other=Studio(Path(directory)/'other',API());other.restore(archive)
            self.assertEqual(len(other.history()),1)
            c.close();other.close()

    def test_auto_video_and_mixed_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            c,image=self.create(directory)
            video=Path(directory)/'a.mp4';video.write_bytes(b'test')
            with self.assertRaises(ValueError): c.upload([image,video])
            c.upload([video]);self.assertEqual(c.kind,'video');self.assertEqual(c.choices(),[])
            self.assertIsNone(c.result()[0]);c.close()

    def test_video_start_passes_selected_scene_and_query(self):
        with tempfile.TemporaryDirectory() as directory:
            c = Studio(Path(directory)/'store', API())
            path = Path(directory)/'a.mp4'; path.write_bytes(b'test')
            c.upload([path])
            with patch.object(c.video, 'start') as start:
                c.start('general', '杯子', DEFAULT_PROFILE)
                self.assertEqual(start.call_args.kwargs['scene'], 'general')
                self.assertEqual(start.call_args.kwargs['query'], '杯子')
            c.close()

    def test_followup_preserves_other_images_in_the_batch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first, second = root/'first.png', root/'second.png'
            for path in (first, second):
                Image.new('RGB', (32, 32)).save(path)
            c = Studio(root/'store', API())
            try:
                c.upload([first, second])
                c.start('general', 'cat', DEFAULT_PROFILE)
                c.worker.join(10)
                untouched, parent = c.images.ids
                c.select(parent)
                c.follow('有几个')
                c.worker.join(10)
                self.assertEqual(c.images.ids, [untouched, c.selected])
                self.assertEqual(c.images.workspace.tasks[c.selected]['parent_id'], parent)
                self.assertEqual(c.images.workspace.tasks[untouched]['status'], 'success')
            finally:
                c.close()

    def test_video_review_renders_latest_decision_without_changing_model(self):
        with tempfile.TemporaryDirectory() as directory:
            c,image=self.create(directory)
            c.kind='video';c.selected='0'
            record={'frames':[{'time':0,'persons':[{'track_id':'1:1','bbox':[2,2,20,20],
                    'decision':{'status':'unknown'}}]}],
                    'reviews':[{'frame_index':0,'track_id':'1:1','decision':'not_satisfied'},
                               {'frame_index':0,'track_id':'1:1','decision':'satisfied'}]}
            with patch.object(c.video,'snapshot',return_value=record), \
                 patch.object(c.video,'frame_path',return_value=str(image)), \
                 patch('src.studio.frame_details',return_value=([[]],[],['1:1'])):
                pic,summary,*_=c.result('review')
                self.assertEqual(pic.getpixel((2,2)),(0,255,0))
                self.assertIn('1 人已有人工复核',summary)
                self.assertEqual(record['frames'][0]['persons'][0]['decision']['status'],'unknown')
                self.assertEqual(c.result('original')[0],str(image))
            c.close()

    def test_switch_scene_does_not_relabel_old_result(self):
        with tempfile.TemporaryDirectory() as directory:
            c,image=self.create(directory)
            self.assertTrue(c.change_scene('construction'))
            self.assertIsNone(c.selected)
            self.assertIsNone(c.result()[0])
            self.assertEqual(c.paths,[str(image)])
            c.close()

    def test_notebook_upload_run_auto_selection(self):
        import time
        from datetime import datetime,timezone
        from src.studio_widgets import studio_widgets
        with tempfile.TemporaryDirectory() as directory:
            c=Studio(Path(directory)/'store',API())
            image=Path(directory)/'cat.png';Image.new('RGB',(32,32)).save(image)
            with patch('src.studio_widgets.Studio',return_value=c),patch('IPython.display.display'),patch('IPython.display.clear_output'):
                panel=studio_widgets();controls=panel.controls
                controls['upload'].value=({'name':'cat.png','type':'image/png','size':image.stat().st_size,
                    'content':memoryview(image.read_bytes()),'last_modified':datetime.now(timezone.utc)},)
                controls['run'].click()
                deadline=time.monotonic()+5
                while (c.active or controls['selected'].value is None) and time.monotonic()<deadline: time.sleep(.02)
                self.assertIsNotNone(controls['selected'].value,controls['message'].value)
                self.assertEqual(c.images.workspace.tasks[c.selected]['filename'],'cat.png')
            c.close()

    def test_poll_does_not_overwrite_idle_review(self):
        import gradio as gr
        from src.studio_web import build_studio
        with gr.Blocks() as demo: callbacks=build_studio()
        with tempfile.TemporaryDirectory() as directory:
            c,image=self.create(directory)
            first=callbacks['poll'](c,'','result')
            self.assertIsNotNone(first[5])
            second=callbacks['poll'](c,first[2],'result')
            self.assertEqual(second[5],gr.skip())
            self.assertEqual(len(second),14)
            self.assertTrue(demo.config['dependencies']);c.close()

    def test_completed_video_is_playable_and_downloadable_from_studio(self):
        import av
        import gradio as gr
        import numpy as np
        from src.studio_web import build_studio
        from src.supervision_video import H264PreviewWriter

        with gr.Blocks() as demo:
            build_studio()
        playback = next(fn for fn in demo.fns.values() if fn.fn.__name__ == 'playback_update')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'input.mp4'
            writer = H264PreviewWriter(source, fps=10)
            for index in range(20):
                writer.write_bgr(np.full((80, 96, 3), index + 40, dtype=np.uint8))
            writer.close()
            studio = Studio(root / 'store', API())
            try:
                studio.upload([source])
                waiting = playback.fn(studio, ('image', None))
                self.assertFalse(waiting[0]['visible'])
                studio.start('general', 'cat', DEFAULT_PROFILE, fps=1)
                studio.video.worker.join(15)
                record = studio.video.snapshot()
                self.assertEqual(record['status'], 'success', record['error'])
                ready = playback.fn(studio, waiting[-1])
                self.assertTrue(ready[0]['visible'])
                self.assertTrue(ready[1]['visible'])
                self.assertEqual(ready[0]['value'], ready[1]['value'])
                self.assertTrue(ready[8]['visible'])
                search = next(fn.fn for fn in demo.fns.values() if fn.fn.__name__ == 'search_frames')
                result = search(studio, '找出猫', 'result')
                self.assertTrue(result[1]['visible'])
                self.assertEqual(result[4]['playback_position'], record['frames'][int(result[3])]['time'])
                from src.video_search import render_track
                clip = render_track(studio.video, result[1]['value'])
                with av.open(clip) as focused:
                    self.assertEqual(sum(1 for _ in focused.decode(video=0)), 20)
                precise = search(studio, '从第零秒半开始跟他0.3秒', 'result')
                self.assertAlmostEqual(precise[4]['playback_position'], .5)
                self.assertIn('|clip|', precise[1]['value'])
                with av.open(render_track(studio.video, precise[1]['value'])) as short:
                    self.assertEqual(len(list(short.decode(video=0))), 3)
                again = search(studio, '继续跟着他', 'result')
                self.assertEqual(again[1]['value'], precise[1]['value'])
                bounded = search(studio, '0到0.45秒的猫', 'result')
                with av.open(render_track(studio.video, bounded[1]['value'])) as limited:
                    self.assertAlmostEqual(limited.duration / av.time_base, .45, places=2)
                    self.assertEqual(len(list(limited.decode(video=0))), 5)
                import json
                timeline = studio.video.directory / record['id'] / 'tracks.jsonl'
                rows = [json.loads(line) for line in timeline.read_text().splitlines()]
                self.assertEqual(len(rows), 20)
                from copy import deepcopy
                from types import SimpleNamespace
                two = deepcopy(record)
                two['frames'] = [
                    dict(time=0, objects=[dict(track_id='1:1')]),
                    dict(time=.6, objects=[dict(track_id='1:2')]),
                    dict(time=1.2, objects=[]),
                    dict(time=1.6, objects=[dict(track_id='1:1'), dict(track_id='1:2')])]
                video = SimpleNamespace(record=two, active=False, directory=studio.video.directory)
                timeline.write_text(''.join(json.dumps([t, {'1:1':[.05,.3,.3,.9], '1:2':[.7,.3,.95,.9]}])
                                            + '\n' for t, _ in rows))
                keys = tuple(f"{two['id']}|{tail}" for tail in ('0|1:1|0.6','1|1:2|1.2','3|1:1','3|1:2'))
                with av.open(render_track(video, keys)) as combined:
                    pixels = [f.to_ndarray(format='rgb24') for f in combined.decode(video=0)]
                self.assertEqual(len(pixels), 20)
                for i, expected in [(2,(True,False)), (8,(False,True)), (14,(False,False)), (18,(True,True))]:
                    self.assertEqual(tuple(part.max()>150 for part in np.hsplit(pixels[i][36:70],2)), expected)
                with av.open(render_track(video, (keys[0], f"{two['id']}|1|1:2|0.6"))) as endpoint:
                    final = list(endpoint.decode(video=0))[-1].to_ndarray(format='rgb24')
                    self.assertLess(final[36:70,:48].max(), 100)
                    self.assertGreater(final[36:70,48:].max(), 150)
                from src.video_search import search_video
                original_frames = two['frames']
                two['frames'] = [dict(time=0, persons=[
                    dict(track_id=k, bbox=[x, 0, x+10, 30])
                    for k,x in [('1:1', 10), ('1:2', 70), ('1:3', 20)]])]
                timeline.write_text(''.join(json.dumps([t, {
                    '1:1': [.05,.3,.3,.9], '1:2': [.7,.3,.95,.9],
                    **({'1:3': [.2,.3,.3,.9] if t < .5 else [.75,.3,.85,.9]} if t < 1 else {}),
                    **({'1:3': [.45,.3,.55,.9], '1:4': [.42,.3,.58,.9]} if t >= 1.6 else {})
                }])+'\n' for t,_ in rows))
                _, matches = search_video(two, '每一帧看看谁跟他挨得最近', video=video, selected_track='1:3')
                with av.open(render_track(video, [matches[0][1]])) as movie:
                    dynamic = [f.to_ndarray(format='rgb24') for f in movie.decode(video=0)]
                for i, expected in [(2,(True,False)), (8,(False,True)), (14,(False,False))]:
                    self.assertEqual(tuple(part.max()>150 for part in np.hsplit(dynamic[i][36:70],2)), expected)
                self.assertLess(dynamic[18][36:70,36:60].max(), 100)
                two['frames'].append(dict(time=1, persons=two['frames'][0]['persons'][:2]))
                original_scene = two['scene']
                two['scene'] = 'construction'
                _, matches = search_video(two, '每一帧看看谁跟他挨得最近',
                                          video=video, selected_track='1:3')
                with av.open(render_track(video, [matches[0][1]])) as movie:
                    replay = list(movie.decode(video=0))
                    self.assertEqual(len(replay), 20)
                    self.assertLess(replay[14].to_ndarray(format='rgb24')[36:70].max(), 100)
                    late = replay[-1].to_ndarray(format='rgb24')
                    self.assertGreater(late[36:70,36:60].max(), 150)
                two['scene'] = original_scene
                two['frames'] = original_frames
                timeline.write_text(''.join(json.dumps([t, {'1:1': [.05,.3,.3,.9] if t < 1.8 else [.7,.3,.95,.9]}])
                                            + '\n' for t, _ in rows))
                for suffix, expected in [('|inf|左', False), ('', True)]:
                    with av.open(render_track(video, keys[-2]+suffix)) as left:
                        crossed = [f.to_ndarray(format='rgb24') for f in left.decode(video=0)]
                        self.assertGreater(crossed[0][36:70,:48].max(), 150)
                        self.assertEqual(crossed[-1][36:70,48:].max()>150, expected)
                for i, row in enumerate(rows):
                    row[1] = {studio.selected_track: [.1, .3, .7, .8]} if i < 5 else (
                        {} if i < 10 else {'2:1': [.1, .3, .7, .8]})
                timeline.write_text(''.join(json.dumps(row) + '\n' for row in rows))
                clip = render_track(studio.video, result[1]['value'])
                with av.open(clip) as focused:
                    frames = [f.to_ndarray(format='rgb24') for f in focused.decode(video=0)]
                self.assertGreater(frames[2].max(), 150)
                self.assertLess(frames[7].max(), 100)
                self.assertLess(frames[15].max(), 100)
                target = studio.selected_track
                self.assertTrue(target)
                self.assertTrue(search(studio, '追踪 ' + target, 'result')[1]['visible'])
                cancelled = search(studio, '别再跟着他', 'result')
                self.assertFalse(cancelled[2]['visible'])
                self.assertFalse(studio.video_matches)
                absent = search(studio, '汽车', 'result')
                self.assertFalse(absent[1]['visible'])
                self.assertTrue(absent[2]['visible'])
                self.assertIn('0 个匹配目标', absent[8])
                self.assertFalse(any(update['visible'] for update in absent[-3:]))
                self.assertIsNone(absent[-1]['value'])
                reset_search = next(fn.fn for fn in demo.fns.values() if fn.fn.__name__ == 'reset_search')
                with patch('src.interactive_preview.interactive_boxes_html', side_effect=lambda im, boxes, **kw: boxes):
                    self.assertEqual(studio.web_stage('result'), [])
                    self.assertTrue(studio.web_stage('review'))
                    reset_search(studio, 'result')
                    self.assertTrue(studio.web_stage('result'))
                    objects = studio.video.record['frames'][0]['objects']
                    objects.extend([dict(objects[0], track_id='1:77'), dict(objects[0], track_id='1:88', label='dog')])
                    multiple = search(studio, '猫', 'result')
                    self.assertEqual(multiple[4]['playback_position'], 0)
                    self.assertEqual(len(multiple[7]), 2)
                    self.assertIn('2 个匹配目标', multiple[8])
                    self.assertEqual([update['visible'] for update in multiple[-3:]], [False, True, False])
                    self.assertTrue(all('cat' in b['label'] for b in multiple[7]))
                    self.assertEqual(len(studio.web_stage('review')), 3)
                    self.assertIsNone(studio.selected_track)
                    reset_search(studio, 'result')
                    self.assertEqual(len(studio.web_stage('result')), 3)
                with av.open(ready[0]['value']) as container:
                    self.assertEqual(container.streams.video[0].codec_context.name, 'h264')
                    self.assertEqual(sum(1 for _ in container.decode(video=0)), 20)
                self.assertEqual(playback.fn(studio, ready[-1])[0], gr.skip())
                studio.upload([])
                self.assertFalse(playback.fn(studio, ready[-1])[0]['visible'])
            finally:
                studio.close()

    def test_notebook_one_upload_and_result_tabs(self):
        from src.studio_widgets import studio_widgets
        with tempfile.TemporaryDirectory() as directory:
            c,image=self.create(directory)
            with patch('src.studio_widgets.Studio',return_value=c),patch('IPython.display.display'),patch('IPython.display.clear_output'):
                panel=studio_widgets();controls=panel.controls
                controls['refresh']()
                self.assertEqual(controls['selected'].value,c.selected)
                self.assertEqual(len(controls['tabs'].children),5)
                self.assertEqual(controls['tabs'].get_title(2),'参数与配置')
                controls['save'].click();self.assertEqual(len(c.history()),1)
            c.close()


if __name__=='__main__': unittest.main()
