import unittest

from src.postprocess import nms_by_label
from src.camera_detector import merge_detections


def detection(box, label='person', score=.8):
    return dict(bbox=box, label=label, score=score)


class DuplicateBoxTests(unittest.TestCase):
    def test_lost_edge_track_does_not_claim_a_new_entry(self):
        import numpy as np
        from src.video_analysis import Tracker

        frame = np.zeros((80, 80, 3), dtype=np.uint8)
        tracker = Tracker(max_gap=4, smooth=False)
        entry = detection([20, 0, 50, 30])
        first = tracker.update([entry], 0, 0, image=frame)[0]
        second = tracker.update([entry], 3, 3, image=frame)[0]
        self.assertNotEqual(first['track_id'], second['track_id'])

    def test_worker_slicer_uses_one_pass_for_frames_that_fit_a_tile(self):
        from unittest.mock import Mock
        from PIL import Image
        from src.supervision_video import sliced_person_detections

        prediction = detection([15, 25, 60, 105])
        detector = Mock()
        detector.predict.return_value = [prediction, detection([0, 0, 30, 30], 'cup')]
        image = Image.new('RGB', (640, 640))
        self.assertEqual(sliced_person_detections(image, detector), [prediction])
        detector.predict.assert_called_once_with(image, conf=.12)

    def test_worker_slicer_tiles_medium_square_frames_at_detector_resolution(self):
        from unittest.mock import Mock
        from PIL import Image
        from src.supervision_video import sliced_person_detections

        detector = Mock()
        detector.predict.return_value = []
        self.assertEqual(sliced_person_detections(Image.new('RGB', (900, 900)), detector), [])
        sizes = [call.args[0].size for call in detector.predict.call_args_list]
        self.assertEqual(sizes.count((900, 900)), 1)
        self.assertGreaterEqual(sizes.count((640, 640)), 2)

    def test_worker_slicer_discards_side_fragment_and_keeps_small_worker(self):
        from unittest.mock import Mock, patch
        import numpy as np
        from PIL import Image
        import supervision as sv
        from src.supervision_video import sliced_person_detections

        worker = [40, 20, 140, 220]
        fragment = [100, 20, 141, 220]
        small_worker = [80, 150, 105, 215]
        background = [700, 70, 760, 105]
        detector = Mock()
        detector.predict.side_effect = [[detection(worker)], [detection([80, 128, 105, 193])], []]
        sliced = sv.Detections(xyxy=np.array([fragment, small_worker, background]),
                               confidence=np.array([.5, .4, .32]), class_id=np.array([0, 0, 0]))
        with patch('src.supervision_video.sv.InferenceSlicer', return_value=Mock(return_value=sliced)):
            rows = sliced_person_detections(Image.new('RGB', (900, 900)), detector)
        self.assertCountEqual([row['bbox'] for row in rows], [worker, small_worker])
        self.assertEqual(detector.predict.call_count, 3)

    def test_smoothing_preserves_box_identity_when_input_order_changes(self):
        from src.supervision_video import SupervisionBoxSmoother
        smoother = SupervisionBoxSmoother(length=2)
        left = {'track_id': 1, 'bbox': [0, 0, 20, 50]}
        right = {'track_id': 2, 'bbox': [100, 0, 120, 50]}
        smoother.smooth_tracks([left, right])
        result = smoother.smooth_tracks([right, left])
        self.assertEqual(result, [right, left])

    def test_tiny_overlay_draws_an_outline_without_covering_the_object(self):
        import numpy as np
        from src.supervision_video import SupervisionVideoAnnotator

        frame = np.zeros((48, 48, 3), dtype=np.uint8)
        box = {'bbox': [10, 10, 18, 18], 'track_id': 1, 'status': 'track', 'display_label': '#1 person'}
        rendered = SupervisionVideoAnnotator().annotate_bgr(frame, [box], show_traces=False)
        self.assertTrue(rendered[10, 14].any())
        self.assertFalse(rendered[11:18, 11:18].any())

    def test_appearance_keeps_ids_when_motion_predictions_coincide(self):
        import numpy as np
        from src.video_analysis import Tracker
        tracker = Tracker(smooth=False)
        a, b = [8, 4, 28, 32], [22, 4, 42, 32]
        middle = [15, 4, 35, 32]
        image = np.zeros((40, 50, 3), dtype=np.uint8)
        image[:, :25] = [220, 30, 20]
        image[:, 25:] = [30, 45, 220]
        first = tracker.update([detection(a), detection(b)], 0, 0, image=image)
        red, blue = first[0]['track_id'], first[1]['track_id']
        crossed = tracker.update([detection(a), detection(b)], 1, 1, image=image[:, ::-1].copy(),
                                 motion_boxes={red: middle, blue: middle})
        self.assertEqual([item['track_id'] for item in crossed], [blue, red])

    def test_trace_does_not_connect_across_an_occlusion_or_jump(self):
        import numpy as np
        from src.supervision_video import SupervisionVideoAnnotator
        annotator = SupervisionVideoAnnotator()
        frame = np.zeros((120, 120, 3), dtype=np.uint8)
        person = {'track_id': 1, 'bbox': [5, 5, 25, 35]}
        other = {'track_id': 2, 'bbox': [65, 5, 85, 35]}
        # Default video annotation must NOT draw trajectory trace lines
        annotator.annotate_bgr(frame, [person, other])
        self.assertEqual(len(annotator.trace_annotator.trace.get(2)), 0)
        for items in ([person, other], [other], [person, other]):
            annotator.annotate_bgr(frame, items, show_traces=True)
        self.assertEqual(len(annotator.trace_annotator.trace.get(1)), 1)
        self.assertEqual(len(annotator.trace_annotator.trace.get(2)), 3)
        annotator.annotate_bgr(frame, [{**person, 'bbox': [75, 70, 95, 100]}], show_traces=True)
        self.assertEqual(len(annotator.trace_annotator.trace.get(1)), 1)

    def test_crowd_size_does_not_make_appearance_overrule_clear_motion(self):
        import numpy as np
        from src.video_analysis import Tracker

        image = np.zeros((60, 1600, 3), dtype=np.uint8)
        image[:, :32] = [220, 30, 20]
        image[:, 32:64] = [30, 45, 220]
        neighbors = [detection([x, 4, x + 40, 54]) for x in range(100, 1550, 60)]
        boxes = [detection([0, 4, 40, 54]), detection([24, 4, 64, 54]), *neighbors]
        tracker = Tracker(threshold=.25, smooth=False)
        first = tracker.update(boxes, 0, 0, image=image)
        changed = image.copy()
        changed[:, :64] = image[:, :64][:, ::-1]
        second = tracker.update(boxes, 1, 1, image=changed)
        self.assertEqual([row['track_id'] for row in second], [row['track_id'] for row in first])

    def test_clear_motion_keeps_id_when_a_lost_track_has_a_nearby_box(self):
        from src.video_analysis import Tracker

        tracker = Tracker(threshold=.25, smooth=False)
        prior = tracker.update([detection([20, 0, 44, 46]), detection([65, 0, 89, 40])], 0, 0)
        worker = prior[0]['track_id']
        tracker.update([detection([56, 0, 80, 46])], 1, 1, motion_boxes={worker: [56, 0, 80, 46]})
        observed = [detection([65, 0, 89, 40]), detection([32, 0, 51, 13])]
        output = tracker.update(observed, 2, 2, motion_boxes={worker: [63, 0, 87, 46]})
        self.assertEqual(output[0]['track_id'], worker)

    def test_lost_id_is_not_transferred_to_a_different_object_in_the_same_location(self):
        import numpy as np
        from src.video_analysis import Tracker

        box = [10, 10, 50, 50]
        first = np.full((64, 64, 3), [220, 35, 20], dtype=np.uint8)
        different = first[..., ::-1].copy()
        for returning, identity in ((first, 1), (different, 2)):
            tracker = Tracker(smooth=False)
            tracker.update([detection(box)], 0, 0, image=first)
            tracker.update([], 1, 1, image=first)
            result = tracker.update([detection(box)], 2, 2, image=returning)
            self.assertEqual(result[0]['track_id'], identity)

    def test_motion_recovers_id_after_miss_only_with_similar_appearance(self):
        import numpy as np
        from src.video_analysis import Tracker

        red = np.full((100, 180, 3), [220, 35, 20], dtype=np.uint8)
        blue = red[:, :, ::-1].copy()
        for image, expected in ((red, 1), (blue, 2)):
            tracker = Tracker(smooth=False)
            tracker.update([detection([10, 10, 40, 40])], 0, 0, image=red)
            tracker.update([detection([35, 10, 65, 40])], 1, 1, image=red)
            self.assertEqual(tracker.update([], 2, 2, image=red), [])
            recovered = tracker.update([detection([85, 10, 115, 40])], 3, 3, image=image)
            self.assertEqual(recovered[0]['track_id'], expected)

    def test_ambiguous_motion_does_not_move_box_between_groups(self):
        from unittest.mock import patch
        import numpy as np
        from src.supervision_video import propagate_boxes
        frame = np.zeros((90, 90), dtype=np.uint8)
        points = np.float32([[[15, 15]], [[17, 15]], [[19, 15]],
                             [[15, 22]], [[17, 22]], [[19, 22]]])
        followed = points.copy()
        followed[:3, :, 0] += 15
        found = np.ones((6, 1), dtype=np.uint8)
        with patch('cv2.goodFeaturesToTrack', return_value=points.copy()), \
             patch('cv2.calcOpticalFlowPyrLK', side_effect=[
                 (followed, found, None), (points, found, None)]):
            self.assertEqual(propagate_boxes(frame, frame, [detection([0, 0, 50, 50])]), [])

    def test_walk_motion_fallback_requires_an_isolated_person(self):
        from unittest.mock import patch
        import numpy as np
        from src.supervision_video import propagate_boxes

        frame = np.zeros((100, 100), dtype=np.uint8)
        person = {'bbox': [0, 0, 40, 80], 'label': 'person', 'track_id': 1}
        points = np.float32([[[10, 20]], [[20, 20]], [[30, 20]],
                             [[10, 50]], [[20, 50]], [[30, 50]]])
        moved = points.copy()
        moved[:3, :, 1] -= 2
        moved[3:, :, 1] -= 7
        found = np.ones((6, 1), dtype=np.uint8)
        for items, expected in (([person], 1), ([person, {**person, 'track_id': 2}], 0)):
            with patch('cv2.goodFeaturesToTrack', side_effect=lambda *args: points.copy()), \
                 patch('cv2.calcOpticalFlowPyrLK', side_effect=[
                     (np.tile(moved, (len(items), 1, 1)), np.tile(found, (len(items), 1)), None),
                     (np.tile(points, (len(items), 1, 1)), np.tile(found, (len(items), 1)), None)]), \
                 patch('cv2.estimateAffinePartial2D', return_value=(None, None)):
                self.assertEqual(len(propagate_boxes(frame, frame, items)), expected)

    def test_flow_tracks_a_small_box_with_close_feature_points(self):
        import numpy as np
        from src.supervision_video import propagate_boxes

        texture = np.random.default_rng(4).integers(0, 256, (8, 8), dtype=np.uint8)
        previous = np.full((64, 64), 100, dtype=np.uint8)
        current = previous.copy()
        previous[20:28, 20:28] = texture
        current[21:29, 22:30] = texture
        moved = propagate_boxes(previous, current, [{'bbox': [20, 20, 28, 28], 'track_id': 1}])
        self.assertEqual(len(moved), 1)
        self.assertEqual(moved[0]['track_id'], 1)
        np.testing.assert_allclose(moved[0]['bbox'], [22, 21, 30, 29], atol=.2)

    def test_flow_scales_a_box_when_the_target_approaches(self):
        import cv2
        import numpy as np
        from src.supervision_video import propagate_boxes

        previous = np.full((260, 320), 80, dtype=np.uint8)
        previous[50:210, 65:255] = np.random.default_rng(20).integers(0, 256, (160, 190), dtype=np.uint8)
        transform = cv2.getRotationMatrix2D((160, 130), 0, 1.08)
        transform[:, 2] += (3, -2)
        current = cv2.warpAffine(previous, transform, (320, 260), borderValue=80)
        moved = propagate_boxes(previous, current, [{'bbox': [65, 50, 255, 210], 'track_id': 1}])
        self.assertEqual(len(moved), 1)
        self.assertEqual(moved[0]['track_id'], 1)
        np.testing.assert_allclose(moved[0]['bbox'], [60.4, 41.6, 265.6, 214.4], atol=.4)

    def test_motion_prediction_keeps_identity_without_previous_box_overlap(self):
        from src.video_analysis import Tracker
        tracker = Tracker(smooth=False)
        old_box = [0, 10, 20, 30]
        new_box = [60, 10, 80, 30]
        first = tracker.update([detection(old_box, 'cup')], 0, 0)[0]
        second = tracker.update([detection(new_box, 'cup')], 1, 1,
                                motion_boxes={first['track_id']: new_box})[0]
        self.assertEqual(second['track_id'], first['track_id'])
        self.assertEqual(second['bbox'], new_box)

    def test_synonyms_merge_without_rewriting_display_labels(self):
        full = detection([0, 0, 100, 200], 'television')
        fragment = detection([15, 30, 85, 160], 'TV', .6)
        self.assertEqual(nms_by_label([fragment, full]), [full])
        self.assertEqual(merge_detections([full], [fragment]), [full])

    def test_related_classes_and_attributes_are_not_synonyms(self):
        for labels in [('monitor', 'television'), ('cup', 'bottle'), ('red cup', 'blue cup')]:
            boxes = [detection([0, 0, 100, 200], label) for label in labels]
            self.assertEqual(len(nms_by_label(boxes)), 2)

    def test_video_synonym_change_preserves_track(self):
        from src.video_analysis import Tracker
        tracker = Tracker()
        ids = []
        for step, label in enumerate(('tv', 'television', 'TV')):
            result = tracker.update([detection([step, 0, 100+step, 200], label)], step, step)
            ids.append(result[0]['track_id'])
        self.assertEqual(len(set(ids)), 1)

    def test_substantial_contained_fragment_is_one_object(self):
        full = detection([0, 0, 100, 200])
        fragment = detection([15, 30, 85, 160], score=.6)
        self.assertEqual(nms_by_label([fragment, full]), [full])
        self.assertEqual(merge_detections([full], [fragment]), [full])

    def test_two_people_with_partial_overlap_remain(self):
        people = [detection([0, 0, 100, 200]), detection([60, 0, 160, 200])]
        self.assertEqual(len(nms_by_label(people)), 2)

    def test_small_background_person_is_not_a_fragment(self):
        people = [detection([0, 0, 100, 200]), detection([40, 40, 60, 90])]
        self.assertEqual(len(nms_by_label(people)), 2)

    def test_held_object_is_not_removed_by_containment(self):
        person = detection([0, 0, 100, 200])
        phone = detection([15, 30, 85, 160], 'cell phone')
        self.assertEqual(len(merge_detections([person], [phone])), 2)

    def test_primary_duplicates_are_cleaned_before_fusion(self):
        full = detection([0, 0, 100, 200])
        fragment = detection([15, 30, 85, 160], score=.6)
        self.assertEqual(merge_detections([full, fragment], []), [full])

    def test_video_duplicates_do_not_create_extra_track_ids(self):
        from src.video_tracking import PersonTracker
        tracker = PersonTracker(5)
        ids = set()
        for offset in range(5):
            full = detection([offset, 0, 100+offset, 200])
            fragment = detection([15+offset, 30, 85+offset, 160], score=.6)
            tracks = tracker.update([full, fragment])
            self.assertEqual(len(tracks), 1)
            ids.add(tracks[0]['local_id'])
        self.assertEqual(len(ids), 1)
