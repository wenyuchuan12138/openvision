import copy
import json
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
from PIL import Image
from src.recognition_api import RecognitionResult
from src.site_profiles import DEFAULT_PROFILE
from src.video_tracking import PersonTracker, TemporalEvidence, associate
from src.video_workspace import VideoWorkspace


def video(path, count=40, fps=10):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), fps, (160, 120))
    if not writer.isOpened():
        raise RuntimeError('test video codec unavailable')
    for i in range(count):
        frame = np.full((120, 160, 3), 100, np.uint8)
        cv2.rectangle(frame, (20+i//4, 10), (70+i//4, 110), (180, 180, 180), -1)
        writer.write(frame)
    writer.release()


class API:
    def run(self, scene, path, **kwargs):
        return RecognitionResult(Image.open(path).convert('RGB'), 'test',
            {'spatial_report': {'person_results': [{'person_bbox': [20, 10, 70, 110],
                'helmet_status': 'absent', 'vest_status': 'present'}]}}, scene=scene)


def detect(image):
    return [{'label': 'person', 'bbox': [20, 10, 70, 110], 'score': .9}]


class FakeTracker:
    def __init__(self, fps):
        pass

    def update(self, detections):
        return [{'local_id': 1, 'bbox': d['bbox'], 'score': d['score']} for d in detections]


class VideoTests(unittest.TestCase):
    def test_tracker_preserves_id_when_detection_widens_quickly(self):
        tracker = PersonTracker(5)
        narrow = {"label": "person", "bbox": [100, 40, 150, 240], "score": .9}
        first = tracker.update([narrow])[0]
        for _ in range(4):
            tracker.update([narrow])
        wider = {**narrow, "bbox": [78, 40, 172, 240]}
        current = tracker.update([wider])[0]
        self.assertEqual(current["local_id"], first["local_id"])
        self.assertEqual(current["bbox"], wider["bbox"])

    def test_optical_flow_recovers_after_one_untrackable_frame(self):
        from src.supervision_video import H264PreviewWriter

        class GeneralAPI:
            def run(self, scene, path, **kwargs):
                item = dict(label='person', bbox=[20, 20, 60, 90], score=.9)
                return RecognitionResult(Image.open(path).convert('RGB'), 'person', {'objects': [item]}, scene=scene)

        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'clip.avi'
            texture = np.random.default_rng(7).integers(0, 255, (70, 40, 3), dtype=np.uint8)
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 10, (160, 120))
            self.assertTrue(writer.isOpened())
            for x in (20, None, 24, 26):
                frame = np.full((120, 160, 3), 100, np.uint8)
                if x is not None:
                    frame[20:90, x:x+40] = texture
                writer.write(frame)
            writer.release()
            workspace = VideoWorkspace(Path(root)/'store', api=GeneralAPI())
            written = []

            def capture(writer, frame, items, annotator, timestamp=None):
                written.append([(item['track_id'], round(item['bbox'][0])) for item in items])

            try:
                with patch.object(H264PreviewWriter, 'write_annotated', capture):
                    workspace.start(path, scene='general', query='person', tracking_fps=1)
                    workspace.worker.join(20)
                self.assertEqual(workspace.record['status'], 'success', workspace.record['error'])
                self.assertEqual(written, [[('1:1', 20)], [], [('1:1', 24)], [('1:1', 26)]])
            finally:
                workspace.close()

    def test_short_detection_gap_is_backfilled_only_after_recovery(self):
        from src.supervision_video import H264PreviewWriter

        item = dict(label='person', bbox=[20, 10, 70, 110], score=.9)
        detections = iter([[item], [], [item], []])

        class GeneralAPI:
            def run(self, scene, path, **kwargs):
                return RecognitionResult(Image.open(path).convert('RGB'), 'person',
                                         {'objects': next(detections)}, scene=scene)

        written = []

        def capture(writer, frame, items, annotator, timestamp=None):
            written.append([item['track_id'] for item in items])

        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'clip.avi'
            video(path)
            workspace = VideoWorkspace(Path(root) / 'store', api=GeneralAPI())
            try:
                with patch('src.supervision_video.propagate_boxes', side_effect=lambda a, b, items: items), \
                     patch.object(H264PreviewWriter, 'write_annotated', capture):
                    workspace.start(path, scene='general', query='person', tracking_fps=1)
                    workspace.worker.join(20)
                record = workspace.snapshot()
                self.assertEqual(record['status'], 'success', record['error'])
                self.assertEqual(written[:30], [['1:1']] * 30)
                self.assertEqual(written[30:], [[]] * 10)
                self.assertEqual(record['frames'][1]['objects'], [])
            finally:
                workspace.close()

    def test_site_flow_gap_keeps_previous_inspection_and_requires_a_close_endpoint(self):
        from src.supervision_video import H264PreviewWriter
        written = []
        detections = iter([detect(None)] * 5 + [[], detect(None)])
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'clip.avi'
            video(path, count=35)
            workspace = VideoWorkspace(Path(root)/'store', API(), lambda _: next(detections), FakeTracker)
            try:
                with patch('src.supervision_video.propagate_boxes', return_value=[]), \
                     patch.object(H264PreviewWriter, 'write_annotated',
                                  lambda writer, frame, items, annotator, timestamp: written.append(items)):
                    workspace.start(path, scene='construction', tracking_fps=2, evidence_fps=2)
                    workspace.worker.join(20)
                record = workspace.snapshot()
                self.assertEqual(record['status'], 'success', record['error'])
                self.assertEqual(len(written), 35)
                self.assertTrue(all(items and items[0]['track_id'] == '1:1' for items in written[:21]))
                self.assertEqual(written[19][0]['status'], written[15][0]['status'])
                self.assertNotEqual(written[19][0]['status'], written[20][0]['status'])
                self.assertFalse(any(written[21:30]))
                self.assertFalse(any(written[31:]))
                self.assertEqual(len(record['frames']), 7)
            finally:
                workspace.close()

    def test_flow_gap_bridges_confirmed_endpoints_only_in_preview(self):
        from src.supervision_video import H264PreviewWriter

        def target(x):
            return dict(label='person', bbox=[x, 10, x + 50, 110], score=.9)

        detections = iter([[target(20)], [target(30)], [], []])

        class GeneralAPI:
            def run(self, scene, path, **kwargs):
                return RecognitionResult(Image.open(path).convert('RGB'), 'person',
                                         {'objects': next(detections)}, scene=scene)

        written = []
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'clip.avi'
            video(path)
            workspace = VideoWorkspace(Path(root) / 'store', api=GeneralAPI())
            try:
                with patch('src.supervision_video.propagate_boxes', return_value=[]), \
                     patch.object(H264PreviewWriter, 'write_annotated',
                                  lambda writer, frame, items, annotator, timestamp: written.append(items)):
                    workspace.start(path, scene='general', query='person', tracking_fps=1)
                    workspace.worker.join(20)
                record = workspace.snapshot()
                self.assertEqual(record['status'], 'success', record['error'])
                self.assertEqual(len(written), 40)
                self.assertEqual(written[5][0]['track_id'], '1:1')
                self.assertAlmostEqual(written[5][0]['bbox'][0], 25)
                self.assertFalse(any(written[11:]))
                self.assertEqual(record['frames'][2]['objects'], [])
            finally:
                workspace.close()

    def test_local_person_recovery_respects_the_parsed_query(self):
        from src.query_plan import basic_plan
        from src.video_workspace import _unfiltered_person_query

        self.assertTrue(_unfiltered_person_query('框出所有行人', None))
        self.assertTrue(_unfiltered_person_query('detect all people', None))
        self.assertFalse(_unfiltered_person_query('框出左边的行人', None))
        self.assertFalse(_unfiltered_person_query('行人和汽车', None))
        filtered = basic_plan('红色行人').to_dict()
        self.assertFalse(_unfiltered_person_query('框出行人', filtered))

    def test_small_person_recovery_requires_unique_matching_crop_detection(self):
        from src.video_analysis import Tracker

        tracker = Tracker(smooth=False)
        box = [1252, 32, 1279, 103]
        tracker.update([dict(label='person', bbox=box)], 0, 0)
        tracker.tracks[1]['video_confirmed'] = True
        image = Image.new('RGB', (1920, 1080))
        match = dict(label='person', bbox=[19, 1, 44, 73], score=.6)
        neighbor = dict(label='person', bbox=[0, 0, 18, 42], score=.9)
        with tempfile.TemporaryDirectory() as root:
            workspace = VideoWorkspace(Path(root), detector=lambda crop: [neighbor, match])
            try:
                recovered = workspace._recover_small_people(image, tracker, 1, [], {})
                self.assertEqual(recovered, [{**match, 'bbox': [1256, 29, 1281, 101], '_roi_track_id': 1}])
                self.assertEqual(workspace._recover_small_people(image, tracker, 2, [], {}), [])
                self.assertEqual(workspace._recover_small_people(image, tracker, 1, recovered, {}), [])
                workspace.detector = lambda crop: [match, {**match, 'bbox': [17, 1, 44, 73]}]
                self.assertEqual(workspace._recover_small_people(image, tracker, 1, [], {}), [])
            finally:
                workspace.close()

    def test_crop_detection_cannot_create_or_steal_a_track(self):
        from src.video_analysis import Tracker

        tracker = Tracker(smooth=False)
        left = dict(label='person', bbox=[20, 0, 45, 60])
        right = dict(label='person', bbox=[100, 0, 125, 60])
        tracker.update([left, right], 0, 0)
        invalid_crop = {**right, '_roi_track_id': 1}
        self.assertEqual(tracker.update([invalid_crop], 1, .2), [])
        valid_crop = {**left, '_roi_track_id': 1}
        result = tracker.update([valid_crop], 2, .4)
        self.assertEqual([item['track_id'] for item in result], [1])

    def test_shared_edge_recovery_uses_only_unassigned_detections(self):
        from src.video_analysis import Tracker

        first = dict(label='person', bbox=[20, 0, 50, 60])
        clipped = dict(label='person', bbox=[20, 0, 50, 33])
        dark = np.zeros((100, 100, 3), dtype=np.uint8)
        bright = np.full_like(dark, 255)

        tracker = Tracker(max_gap=4, edge_gap=5, smooth=False)
        tracker.update([first], 0, 0, image=dark)
        self.assertEqual(tracker.update([clipped], 4, .8, image=dark)[0]['track_id'], 1)

        tracker = Tracker(max_gap=4, edge_gap=5, smooth=False)
        tracker.update([first], 0, 0, image=dark)
        self.assertEqual(tracker.update([clipped], 3, .6, image=bright)[0]['track_id'], 2)
        self.assertEqual(tracker.update([clipped], 4, .8, image=dark)[0]['track_id'], 2)

    def test_track_can_recover_after_two_missed_detections_with_matching_motion(self):
        from src.video_analysis import Tracker

        image = np.zeros((180, 180, 3), dtype=np.uint8)
        tracker = Tracker(max_gap=4, smooth=False)
        for step, left in ((0, 20), (1, 35), (4, 80)):
            target = dict(label='person', bbox=[left, 20, left + 24, 140])
            result = tracker.update([target], step, step / 5, image=image)
            self.assertEqual(result[0]['track_id'], 1)

    def test_track_distance_gate_scales_horizontal_and_vertical_motion_separately(self):
        from src.video_analysis import Tracker

        first = dict(label='person', bbox=[20, 10, 40, 130])
        for x, y, expected in ((10, 35, 1), (45, 0, 2)):
            with self.subTest(x=x, y=y):
                tracker = Tracker(smooth=False)
                tracker.update([first], 0, 0)
                next_box = [20 + x, 10 + y, 40 + x, 130 + y]
                result = tracker.update([{**first, 'bbox': next_box}], 1, .2)
                self.assertEqual(result[0]['track_id'], expected)

    def test_preview_trace_breaks_when_a_tall_box_jumps_sideways(self):
        from src.supervision_video import SupervisionVideoAnnotator

        annotator = SupervisionVideoAnnotator()
        frame = np.zeros((180, 180, 3), dtype=np.uint8)
        # Default preview mode disables trajectory trace lines completely
        annotator.annotate_bgr(frame, [dict(bbox=[20, 20, 44, 140], track_id='1:1', status='track')])
        self.assertEqual(len(annotator.trace_annotator.trace.xy), 0)
        for left in (20, 24, 64):
            annotator.annotate_bgr(frame, [
                dict(bbox=[left, 20, left + 24, 140], track_id='1:1', status='track')
            ], show_traces=True)
            expected = 2 if left == 24 else 1
            self.assertEqual(len(annotator.trace_annotator.trace.xy), expected)

    def test_crowded_preview_compacts_repeated_labels_and_preserves_review_labels(self):
        from src.supervision_video import SupervisionVideoAnnotator

        annotator = SupervisionVideoAnnotator()
        annotator.cjk_font = None
        frame = np.zeros((500, 850, 3), dtype=np.uint8)
        items = [
            dict(bbox=[i * 85, 100, i * 85 + 65, 220], track_id=f'1:{i+1}',
                 label='person', status='track', display_label=f'#1:{i+1} person')
            for i in range(8)
        ]
        vehicle = dict(bbox=[680, 100, 760, 220], track_id='1:9', label='car',
                       status='track', display_label='#1:9 car')
        with patch.object(annotator.id_annotator, 'annotate', wraps=annotator.id_annotator.annotate) as ids, \
             patch.object(annotator.label_annotator, 'annotate', wraps=annotator.label_annotator.annotate) as labels:
            annotator.annotate_bgr(frame, [*items, vehicle])
            self.assertEqual(ids.call_args.kwargs['labels'], [f'#1:{i+1}' for i in range(8)])
            self.assertEqual(labels.call_args.kwargs['labels'], ['#1:9 car'])
            annotator.annotate_bgr(frame, items[:1])
            self.assertEqual(ids.call_args.kwargs['labels'], ['#1:1'])
            annotator.annotate_bgr(frame, items[:1], show_traces=False)
            self.assertEqual(labels.call_args.kwargs['labels'], ['#1:1 person'])
            annotator.reset()
            annotator.annotate_bgr(frame, items[:1])
            self.assertEqual(labels.call_args.kwargs['labels'], ['#1:1 person'])

    def test_stale_edge_track_requires_matching_appearance_within_recovery_window(self):
        from src.video_analysis import Tracker

        before = np.zeros((100, 100, 3), dtype=np.uint8)
        after = np.full_like(before, 255)
        target = dict(label='person', bbox=[20, 0, 50, 60])
        for gap, image, expected in ((5, before, 1), (5, after, 2), (6, before, 2)):
            with self.subTest(gap=gap, identity=expected):
                tracker = Tracker(max_gap=4, edge_gap=5, smooth=False)
                tracker.update([target], 0, 0, image=before)
                result = tracker.update([target], gap, gap / 5, image=image)
                self.assertEqual(result[0]['track_id'], expected)

    def test_fractional_video_sampling_keeps_detection_and_review_in_sync(self):
        class GeneralAPI:
            def run(self, scene, path, **kwargs):
                return RecognitionResult(Image.open(path).convert('RGB'), 'person', {'objects': [
                    dict(label='person', bbox=[20, 10, 70, 110], score=.9)]}, scene=scene)

        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / '25fps.avi'
            video(path, count=50, fps=25)
            workspace = VideoWorkspace(Path(root) / 'store', api=GeneralAPI())
            try:
                workspace.start(path, scene='general', query='person', tracking_fps=2, evidence_fps=2)
                workspace.worker.join(20)
                record = workspace.snapshot()
                self.assertEqual(record['status'], 'success', record['error'])
                self.assertEqual(record['tracking_calls'], 4)
                self.assertEqual([f['time'] for f in record['frames']], [0, .48, 1, 1.48])
            finally:
                workspace.close()

    def test_variable_frame_rate_preserves_timestamps_in_the_annotated_video(self):
        from fractions import Fraction
        import av

        timestamps = [0, 40, 80, 320, 360, 400, 440, 640, 2300]

        class GeneralAPI:
            def run(self, scene, path, **kwargs):
                with Image.open(path) as image:
                    candidate = dict(label='person', bbox=[32, 20, 76, 101], score=.9)
                    return RecognitionResult(image.copy(), 'person', {'objects': [candidate]}, scene=scene)

        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'variable.mp4'
            with av.open(str(path), 'w') as output:
                stream = output.add_stream('libx264', rate=25)
                stream.width = stream.height = 128
                stream.pix_fmt = 'yuv420p'
                stream.codec_context.time_base = Fraction(1, 1000)
                for timestamp in timestamps:
                    frame = av.VideoFrame.from_ndarray(np.zeros((128, 128, 3), dtype=np.uint8), format='rgb24')
                    frame.pts, frame.time_base = timestamp, Fraction(1, 1000)
                    for packet in stream.encode(frame):
                        output.mux(packet)
                for packet in stream.encode():
                    output.mux(packet)
            workspace = VideoWorkspace(Path(root)/'store', api=GeneralAPI())
            try:
                workspace.start(path, scene='general', query='person', tracking_fps=2, evidence_fps=2)
                workspace.worker.join(15)
                self.assertEqual(workspace.record['status'], 'success', workspace.record['error'])
                self.assertEqual([(frame['time'], frame['objects'][0]['track_id'])
                                  for frame in workspace.record['frames']], [(0., '1:1'), (.64, '1:1'), (2.3, '2:1')])
                self.assertEqual(workspace.record['scene_changes'], 0)
                self.assertNotIn('truncated_at_seconds', workspace.record)
                with av.open(workspace.preview_video_path()) as result:
                    self.assertEqual([round(frame.time * 1000) for frame in result.decode(video=0)], timestamps)
                workspace.start(path, scene='general', query='person', max_seconds=1)
                workspace.worker.join(15)
                self.assertEqual(workspace.record['status'], 'success', workspace.record['error'])
                from src.video_presenter import status
                self.assertIn('达到处理上限，仅导出前 1 秒', status(workspace))
                with av.open(workspace.preview_video_path()) as result:
                    stream = result.streams.video[0]
                    self.assertEqual(float(stream.duration * stream.time_base), 1.)
                    self.assertEqual([round(frame.time * 1000) for frame in result.decode(stream)], timestamps[:-1])
            finally:
                workspace.close()

    def test_hard_cut_starts_detection_on_the_new_shot(self):
        colors = []

        class GeneralAPI:
            def run(self, scene, path, **kwargs):
                image = Image.open(path).convert('RGB')
                colors.append(image.getpixel((0, 0))[0])
                return RecognitionResult(image, 'person', {'objects': [
                    dict(label='person', bbox=[20, 10, 70, 110], score=.9)]}, scene=scene)

        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'cut.avi'
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 10, (160, 120))
            try:
                for i in range(10):
                    writer.write(np.full((120, 160, 3), 80 if i < 4 else 145, np.uint8))
            finally:
                writer.release()
            workspace = VideoWorkspace(Path(root) / 'store', api=GeneralAPI())
            try:
                workspace.start(path, scene='general', query='person', tracking_fps=1)
                workspace.worker.join(20)
                record = workspace.snapshot()
                self.assertEqual(record['status'], 'success', record['error'])
                self.assertEqual(record['scene_changes'], 1)
                self.assertEqual(colors, [80, 145])
                self.assertEqual([(frame['time'], frame['objects'][0]['track_id'])
                                  for frame in record['frames']], [(0., '1:1'), (.4, '2:1')])
            finally:
                workspace.close()

    def test_only_confirmed_weak_detections_are_backfilled(self):
        from src.supervision_video import H264PreviewWriter

        cup = dict(label='cup', bbox=[20, 10, 70, 110], score=.35)
        false_alarm = dict(label='cup', bbox=[105, 20, 140, 85], score=.35)
        detections = iter([[cup, false_alarm], [cup]])

        class GeneralAPI:
            def run(self, scene, path, **kwargs):
                return RecognitionResult(Image.open(path).convert('RGB'), 'cups',
                                         {'objects': next(detections)}, scene=scene)

        written = []
        original = H264PreviewWriter.write_annotated

        def capture(writer, frame, items, annotator, timestamp=None):
            written.append([item['track_id'] for item in items])
            return original(writer, frame, items, annotator, timestamp)

        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'clip.avi'
            video(path, count=20)
            workspace = VideoWorkspace(Path(root) / 'store', api=GeneralAPI())
            try:
                with patch.object(H264PreviewWriter, 'write_annotated', capture), \
                     patch('src.video_workspace.PREVIEW_MEMORY_LIMIT', 160 * 120 * 3), \
                     patch('src.video_workspace.np.save', wraps=np.save) as spool:
                    workspace.start(path, scene='general', query='杯子', tracking_fps=1)
                    workspace.worker.join(20)
                record = workspace.snapshot()
                self.assertEqual(record['status'], 'success', record['error'])
                first = record['frames'][0]['objects']
                confirmed, unconfirmed = [item['track_id'] for item in first]
                self.assertGreater(spool.call_count, 0)
                self.assertEqual(written[0], [confirmed])
                self.assertTrue(all(unconfirmed not in ids for ids in written))
                self.assertEqual(len(written), 20)
                from src.video_presenter import frame_details
                rows, _, _ = frame_details(workspace, 0)
                self.assertEqual([row[2] for row in rows], ['待复核', '待复核'])
                rows, _, _ = frame_details(workspace, 1)
                self.assertEqual([row[2] for row in rows], ['匹配'])
            finally:
                workspace.close()

    def test_isolated_weak_observations_do_not_confirm_each_other(self):
        from src.supervision_video import H264PreviewWriter

        item = dict(label='cup', bbox=[20, 10, 70, 110], score=.35)
        detections = iter([[item], [], [item]])

        class GeneralAPI:
            def run(self, scene, path, **kwargs):
                return RecognitionResult(Image.open(path).convert('RGB'), 'cups',
                                         {'objects': next(detections)}, scene=scene)

        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'clip.avi'
            video(path, count=30)
            workspace = VideoWorkspace(Path(root)/'store', api=GeneralAPI())
            try:
                with patch.object(H264PreviewWriter, 'write_annotated') as annotate:
                    workspace.start(path, scene='general', query='杯子', tracking_fps=1)
                    workspace.worker.join(20)
                record = workspace.snapshot()
                self.assertEqual(record['status'], 'success', record['error'])
                first, recovered = [record['frames'][i]['objects'][0] for i in (0, 2)]
                self.assertEqual(first['track_id'], recovered['track_id'])
                self.assertTrue(recovered['pending_confirmation'])
                self.assertEqual(annotate.call_count, 30)
                self.assertTrue(all(not call.args[1] for call in annotate.call_args_list))
            finally:
                workspace.close()

    def test_general_video_honors_query_deduplicates_and_restores(self):
        calls = []
        class GeneralAPI:
            def run(self, scene, path, **kwargs):
                calls.append((scene, kwargs['query']))
                return RecognitionResult(Image.open(path).convert('RGB'), 'cups',
                    {'objects': [dict(label='cup', bbox=[20, 10, 70, 110], score=.9),
                                 dict(label='cup', bbox=[27, 25, 63, 90], score=.6)]}, scene=scene)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'clip.avi'
            video(path, count=30)
            workspace = VideoWorkspace(Path(root)/'store', api=GeneralAPI(),
                detector=lambda _: self.fail('General video must not run person-only detection'))
            try:
                identity = workspace.start(path, scene='general', query='杯子', evidence_fps=1)
                workspace.worker.join(20)
                record = workspace.snapshot()
                self.assertEqual(record['status'], 'success', record['error'])
                self.assertEqual(calls, [('general', '杯子')]*15)
                self.assertEqual(record['preview_seconds'], 3)
                playback = cv2.VideoCapture(workspace.preview_video_path())
                try:
                    self.assertTrue(playback.isOpened())
                    self.assertEqual(int(playback.get(cv2.CAP_PROP_FRAME_COUNT)), 30)
                    self.assertAlmostEqual(playback.get(cv2.CAP_PROP_FPS), 10, places=2)
                finally:
                    playback.release()
                self.assertEqual([len(f['objects']) for f in record['frames']], [1, 1, 1])
                self.assertEqual({f['objects'][0]['track_id'] for f in record['frames']}, {'1:1'})
                workspace.review(0, '1:1', 'not_satisfied', '误识别，人工复核')
                workspace.save()
                workspace.load(identity)
                self.assertEqual(workspace.record['query'], '杯子')
                self.assertEqual(workspace.record['frames'][0]['objects'][0]['label'], 'cup')
                self.assertEqual(workspace.record['reviews'][0]['decision'], 'not_satisfied')
            finally:
                workspace.close()

    def test_small_objects_preserve_decoded_resolution_and_api_setting(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'hd.avi'
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 1, (1440, 900))
            self.assertTrue(writer.isOpened())
            writer.write(np.full((900, 1440, 3), 100, np.uint8))
            writer.release()
            for enabled, expected in [(False, (1280, 800)), (True, (1440, 900))]:
                observed = []
                class ProbeAPI(API):
                    def run(self, scene, path, **kwargs):
                        with Image.open(path) as image:
                            observed.append((image.size, kwargs.get('small_objects', False)))
                        return super().run(scene, path, **kwargs)
                workspace = VideoWorkspace(Path(root)/str(enabled), api=ProbeAPI(),
                    detector=detect, tracker_factory=FakeTracker)
                try:
                    workspace.start(path, tracking_fps=1, evidence_fps=1,
                                    max_seconds=1, small_objects=enabled)
                    workspace.worker.join(20)
                    self.assertFalse(workspace.active)
                    self.assertEqual(workspace.snapshot()['status'], 'success')
                    self.assertEqual(observed, [(expected, enabled)])
                    with Image.open(workspace.frame_path(original=True)) as image:
                        self.assertEqual(image.size, expected)
                    capture = cv2.VideoCapture(str(workspace.preview_video_path()))
                    try:
                        decoded, frame = capture.read()
                        self.assertTrue(decoded)
                        self.assertEqual(frame.shape[:2], (900, 1440) if enabled else (600, 960))
                    finally:
                        capture.release()
                finally:
                    workspace.close()

    def test_temporal_unknown_expiry_and_recovery(self):
        evidence = TemporalEvidence(['helmet'])
        for t in [0, 1, 2]:
            evidence.observe('1:1', 'helmet', 'absent', t, f'f{t}')
        self.assertEqual(evidence.decision('1:1')['status'], 'not_satisfied')
        self.assertEqual(len(evidence.events), 1)
        evidence.observe('1:1', 'helmet', 'unknown', 3, 'f3')
        self.assertEqual(evidence.decision('1:1')['status'], 'unknown')
        for t in [4, 5, 6]:
            evidence.observe('1:1', 'helmet', 'present', t, f'f{t}')
        self.assertEqual(evidence.decision('1:1')['status'], 'satisfied')
        evidence.expire(9)
        self.assertEqual(evidence.decision('1:1')['status'], 'unknown')

    def test_sparse_observations_do_not_confirm(self):
        e = TemporalEvidence(['helmet'])
        for t in [0, 10, 20]:
            e.observe('1', 'helmet', 'absent', t, 'f')
        self.assertEqual(e.events, [])

    def test_association_rejects_crossing_and_multiple_people(self):
        tracks = [{'bbox': [0, 0, 50, 100]}, {'bbox': [2, 0, 52, 100]}]
        self.assertEqual(associate(tracks, [{'person_bbox': [0, 0, 50, 100]}]), {})
        self.assertEqual(len(associate(tracks[:1], [{'person_bbox': [0, 0, 50, 100]}])), 1)

    def test_ppe_association_uses_current_detection_without_display_lag(self):
        current = [55, 10, 105, 110]
        person = {'person_bbox': current, 'helmet_status': 'present'}
        track = {'bbox': [15, 10, 65, 110], 'detection_bbox': current}
        self.assertEqual(associate([track], [person]), {0: person})

    def test_fast_worker_keeps_id_without_display_lag(self):
        tracker = PersonTracker(5)
        ids = []
        for x in (20, 32, 44, 56):
            tracks = tracker.update([{'bbox': [x, 10, x + 50, 110], 'score': .9, 'label': 'person'}])
            self.assertEqual(len(tracks), 1)
            ids.append(tracks[0]['local_id'])
        self.assertEqual(len(set(ids)), 1)
        self.assertEqual(tracks[0]['bbox'], tracks[0]['detection_bbox'])

    def test_real_bytetrack_low_confidence_and_new_job(self):
        a = PersonTracker(5)
        first = a.update(detect(None))
        low = [{**detect(None)[0], 'score': .15, 'bbox': [21, 10, 71, 110]}]
        second = a.update(low)
        self.assertEqual(first[0]['local_id'], second[0]['local_id'])
        self.assertLess(second[0]['score'], .3)
        self.assertEqual(PersonTracker(5).update([]), [])

    def test_interleaved_trackers_keep_independent_ids(self):
        a, b = PersonTracker(5), PersonTracker(5)
        self.assertEqual(a.update(detect(None))[0]['local_id'], 1)
        self.assertEqual(b.update(detect(None))[0]['local_id'], 1)
        PersonTracker(5)  # Creating a different session must not reset a's counter.
        pair = detect(None) + [{'label': 'person', 'bbox': [200, 10, 250, 110], 'score': .9}]
        a.update(pair)
        self.assertEqual({t['local_id'] for t in a.update(pair)}, {1, 2})

    def test_scene_reset_does_not_inherit_evidence(self):
        e = TemporalEvidence(['helmet'])
        for t in [0, 1, 2]: e.observe('1:1', 'helmet', 'absent', t, 'f')
        e.reset()
        self.assertEqual(e.decision('1:1')['status'], 'unknown')
        self.assertEqual(e.decision('2:1')['status'], 'unknown')
        self.assertEqual(e.events[0]['end_reason'], 'scene_change')

    def test_missing_track_interrupts_ppe_confirmation_and_active_event(self):
        evidence = TemporalEvidence(['helmet'])
        for t in (0, 1):
            evidence.observe('worker', 'helmet', 'absent', t, f'f{t}')
        evidence.mark_unobserved(set())
        evidence.observe('worker', 'helmet', 'absent', 3, 'f3')
        self.assertEqual(evidence.decision('worker')['status'], 'unknown')
        for t in (4, 5):
            evidence.mark_unobserved({'worker'})
            evidence.observe('worker', 'helmet', 'absent', t, f'f{t}')
        self.assertEqual(evidence.events[0]['start'], 3)
        evidence.mark_unobserved(set())
        self.assertEqual(evidence.decision('worker')['status'], 'unknown')
        self.assertEqual(evidence.events[0]['end_reason'], 'insufficient_evidence')

    def make_job(self, root, **kwargs):
        path = Path(root)/'input.avi'
        video(path)
        c = VideoWorkspace(Path(root)/'store', api=API(), detector=detect, tracker_factory=FakeTracker)
        profile = copy.deepcopy(DEFAULT_PROFILE)
        profile['checks'].append('workwear')
        c.start(path, profile, **kwargs)
        c.worker.join(15)
        self.assertFalse(c.active)
        return c

    def test_job_two_rates_review_save_restore_dedup(self):
        with tempfile.TemporaryDirectory() as root:
            c = self.make_job(root)
            self.assertEqual(c.record['status'], 'success', c.record['error'])
            self.assertEqual(c.record['tracking_calls'], 20)
            self.assertEqual(len(c.record['frames']), 4)
            self.assertEqual(len(c.record['events']), 1)
            self.assertEqual(c.record['frames'][-1]['persons'][0]['decision']['checks']['workwear'], 'unknown')
            self.assertEqual(c.history(), [])
            c.review(0, '1:1', 'unknown', '需现场复核')
            identity = c.save()
            archive = c.export(identity)
            restored = VideoWorkspace(Path(root)/'restored')
            self.assertEqual(restored.import_project(archive), identity)
            self.assertEqual(restored.import_project(archive), identity)
            restored.load(identity)
            self.assertEqual(restored.record['reviews'], c.record['reviews'])
            self.assertEqual(restored.record['events'], c.record['events'])
            self.assertEqual(restored.record['decoded_seconds'], 4.0)
            from src.video_reports import runtime_report
            self.assertEqual(runtime_report(restored.record), runtime_report(c.record))
            self.assertTrue(Path(restored.frame_path()).is_file())
            self.assertEqual(Path(restored.preview_video_path()).read_bytes(),
                             Path(c.preview_video_path()).read_bytes())
            c.close(); restored.close()

    def test_cancel_and_block_parallel_start(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'input.avi'; video(path)
            entered, resume = threading.Event(), threading.Event()
            def blocked(image):
                entered.set(); resume.wait(5)
                return detect(image)
            c = VideoWorkspace(Path(root)/'store', API(), blocked, FakeTracker)
            c.start(path)
            self.assertTrue(entered.wait(5))
            with self.assertRaises(ValueError): c.start(path)
            c.cancel(); resume.set(); c.worker.join(10)
            self.assertEqual(c.record['status'], 'cancelled')
            self.assertLessEqual(c.record['tracking_calls'], 1)
            c.close()

    def test_bad_video_fails_without_old_results(self):
        with tempfile.TemporaryDirectory() as root:
            c = self.make_job(root)
            path = Path(root)/'bad.avi'; path.write_bytes(b'bad')
            c.start(path); c.worker.join(10)
            self.assertEqual(c.record['status'], 'failed')
            self.assertEqual(c.record['frames'], [])
            c.close()

    def test_inference_failure_preserves_completed_frames(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'input.avi'; video(path)
            class FailingAPI(API):
                calls = 0
                def run(self, *args, **kwargs):
                    self.calls += 1
                    if self.calls == 4:
                        raise RuntimeError('test inference failure')
                    return super().run(*args, **kwargs)
            c = VideoWorkspace(Path(root)/'store', FailingAPI(), detect, FakeTracker)
            c.start(path); c.worker.join(15)
            self.assertEqual(c.record['status'], 'failed')
            self.assertEqual(len(c.record['frames']), 3)
            identity = c.save()
            self.assertTrue(Path(c.export(identity)).exists())
            c.close()

    def test_inference_failure_preserves_frames_awaiting_confirmation(self):
        from src.supervision_video import H264PreviewWriter
        calls = iter([True, False])

        class FailingAPI:
            def run(self, scene, path, **kwargs):
                if not next(calls):
                    raise RuntimeError('detector stopped')
                item = dict(label='cup', bbox=[20, 10, 70, 110], score=.35)
                return RecognitionResult(Image.open(path).convert('RGB'), 'cup',
                                         {'objects': [item]}, scene=scene)

        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'clip.avi'
            video(path, count=20)
            c = VideoWorkspace(Path(root)/'store', api=FailingAPI())
            written = []
            write = H264PreviewWriter.write_annotated

            def capture(writer, frame, items, annotator, timestamp=None):
                written.append(items)
                return write(writer, frame, items, annotator, timestamp)

            try:
                with patch.object(H264PreviewWriter, 'write_annotated', capture):
                    c.start(path, scene='general', query='杯子', tracking_fps=1)
                    c.worker.join(20)
                self.assertEqual(c.record['status'], 'failed')
                self.assertEqual(c.record['error'], 'RuntimeError: detector stopped')
                self.assertEqual(c.record['preview_seconds'], 1.)
                self.assertTrue(Path(c.preview_video_path()).is_file())
                self.assertEqual(written, [[]] * 10)
            finally:
                c.close()

    def test_import_path_checksum_and_conflict(self):
        with tempfile.TemporaryDirectory() as root:
            c = self.make_job(root)
            identity = c.save(); archive = c.export(identity)
            hostile = Path(root)/'hostile.zip'
            with zipfile.ZipFile(hostile, 'w') as z:
                z.writestr('../outside', 'bad'); z.writestr('record.json', '{}')
            with self.assertRaises(ValueError): c.import_project(hostile)
            with zipfile.ZipFile(archive) as z:
                files = {n: z.read(n) for n in z.namelist()}
            r = json.loads(files['record.json']); r['filename'] = 'conflict.avi'
            files['record.json'] = json.dumps(r).encode()
            conflict = Path(root)/'conflict.zip'
            with zipfile.ZipFile(conflict, 'w') as z:
                for name, content in files.items(): z.writestr(name, content)
            second = c.import_project(conflict)
            self.assertNotEqual(second, identity)
            self.assertEqual(c.import_project(conflict), second)
            preview = files.pop('preview.mp4')
            with zipfile.ZipFile(hostile, 'w') as z:
                for name, content in files.items(): z.writestr(name, content)
                z.writestr('preview.mp4', preview + b'bad')
            with self.assertRaisesRegex(ValueError, '标注视频校验失败'):
                c.import_project(hostile)
            r.pop('preview_sha256')
            r['id'] = 'a'*32
            files['record.json'] = json.dumps(r).encode()
            with zipfile.ZipFile(hostile, 'w') as z:
                for name, content in files.items(): z.writestr(name, content)
            legacy = c.import_project(hostile)
            c.load(legacy)
            self.assertIsNone(c.preview_video_path())
            files[next(n for n in files if n.endswith('.png'))] = b'bad'
            with zipfile.ZipFile(hostile, 'w') as z:
                for name, content in files.items(): z.writestr(name, content)
            with self.assertRaises(ValueError): c.import_project(hostile)
            c.close()

    def test_gradio_workflow(self):
        import gradio as gr
        from src.video_workbench import build_video_workbench
        with gr.Blocks() as demo:
            callbacks = build_video_workbench()
        with tempfile.TemporaryDirectory() as root:
            c = self.make_job(root)
            selection, record = callbacks['refresh'](c)
            self.assertEqual(len(selection['choices']), 4)
            picture, people, events, person, reviews = callbacks['show'](c, 2, False)
            self.assertTrue(Path(picture).exists())
            self.assertEqual(len(events), 1)
            callbacks['review'](c, 2, '1:1', 'unknown', 'review')
            self.assertTrue(demo.config['dependencies'])
            c.close()

    def test_notebook_refresh_and_save(self):
        from src.video_workbench import video_workbench_widgets
        with tempfile.TemporaryDirectory() as root:
            c = self.make_job(root)
            with patch('src.video_workbench.VideoWorkspace', return_value=c), patch('IPython.display.display'), patch('IPython.display.clear_output'):
                panel = video_workbench_widgets()
                panel.controls['refresh'].click()
                self.assertEqual(panel.controls['frame'].value, 0)
                panel.controls['save'].click()
                self.assertEqual(len(c.history()), 1)
            c.close()


if __name__ == '__main__':
    unittest.main()
