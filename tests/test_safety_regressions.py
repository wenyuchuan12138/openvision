import unittest

from src.postprocess import normalize_label, post_process_detections
from src.robust_detector import run_prompt_ensemble
from src.mask_safety_analyzer import get_pose_head_region as mask_head_region
from src.spatial_analyzer import (
    analyze_person_safety_by_spatial_relation as analyze,
    assign_equipment, get_pose_head_region,
)


def detection(label, box, score=0.9):
    return {"label": label, "bbox": box, "score": score}


class SafetyRegressionTests(unittest.TestCase):
    def test_plain_clothing_is_not_safety_vest(self):
        for label in ["jacket", "coat", "safety gear", "reflective", "humanitarian"]:
            self.assertIsNone(normalize_label(label))
        for label in ["reflective vest", "high visibility vest", "orange safety vest"]:
            self.assertEqual(normalize_label(label), "safety vest")
        self.assertEqual(normalize_label("hard-hat"), "helmet")

    def test_selected_threshold_reaches_postprocessing(self):
        class Detector:
            def predict(self, **kwargs):
                return [detection("worker", [0, 0, 10, 30], 0.24)], None
        low, _ = run_prompt_ensemble(Detector(), "unused", ["worker."], threshold=0.2)
        high, _ = run_prompt_ensemble(Detector(), "unused", ["worker."], threshold=0.3)
        self.assertEqual(len(low), 1)
        self.assertEqual(high, [])

    def test_nms_still_removes_duplicate_helmets(self):
        items = [detection("helmet", [0, 0, 10, 10]),
                 detection("hard hat", [0, 0, 10, 10], 0.8)]
        self.assertEqual(len(post_process_detections(items)), 1)

    def test_mask_head_right_edge_uses_x_coordinate(self):
        self.assertEqual(mask_head_region([[300, 50], [320, 60]])[2], 350)

    def test_invalid_pose_points_fall_back(self):
        self.assertIsNone(get_pose_head_region([[10, 0], [0, 20]]))
        self.assertEqual(analyze([])["total_persons"], 0)

    def test_pose_can_recover_previously_rejected_helmet(self):
        person = detection("person", [100, 100, 200, 300])
        helmet = detection("helmet", [135, 65, 165, 75])
        self.assertEqual(analyze([person, helmet])["worn_helmet_count"], 0)
        poses = [{"bbox": person["bbox"], "keypoints": [[140, 100], [160, 110]],
                  "keypoint_scores": [.9, .9]}]
        self.assertEqual(analyze([person, helmet], poses)["worn_helmet_count"], 1)

    def test_assignments_are_invariant_to_image_scale(self):
        items = [detection("person", [100, 100, 200, 400]),
                 detection("helmet", [135, 90, 165, 120]),
                 detection("safety vest", [110, 160, 190, 270])]
        for scale in [0.25, 1, 10, 100]:
            scaled = [detection(d["label"], [v * scale for v in d["bbox"]]) for d in items]
            result = analyze(scaled)
            self.assertEqual(result["worn_helmet_count"], 1)
            self.assertEqual(result["worn_vest_count"], 1)

    def test_hanging_equipment_stays_unmatched(self):
        items = [detection("person", [100, 100, 200, 400]),
                 detection("helmet", [250, 100, 280, 130]),
                 detection("safety vest", [250, 150, 300, 270])]
        result = analyze(items)
        self.assertEqual(result["worn_helmet_count"], 0)
        self.assertEqual(result["worn_vest_count"], 0)

    def test_one_helmet_cannot_belong_to_two_people(self):
        items = [detection("person", [100, 100, 200, 400]),
                 detection("person", [120, 100, 220, 400]),
                 detection("helmet", [135, 90, 165, 120])]
        self.assertEqual(analyze(items)["worn_helmet_count"], 1)

    def test_invalid_pair_does_not_steal_valid_assignment(self):
        people = [detection("person", [0, 0, 1, 1])] * 2
        equipment = [detection("helmet", [0, 0, 1, 1])]
        result = assign_equipment(people, equipment, lambda i, p, e: [1000, 0.5][i])
        self.assertEqual(result, {1: 0})


if __name__ == "__main__":
    unittest.main()
