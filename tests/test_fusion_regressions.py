import copy
import unittest
from src.fusion import fuse_detections, normalize_label, deduplicate_fused_detections


class FusionRegressionTests(unittest.TestCase):
    def test_unmatched_duplicate_after_cross_model_match_is_removed(self):
        grounding = [{"label": "person", "bbox": [0, 0, 10, 20], "score": .95}]
        yolo = [{"label": "person", "bbox": [0, 0, 10, 20], "score": .9},
                {"label": "person", "bbox": [0, 1, 10, 21], "score": .8}]
        self.assertEqual(len(fuse_detections(grounding, yolo)), 1)

    def test_distinct_people_and_other_classes_survive_in_original_order(self):
        rows = [{"label": "person", "bbox": [0, 0, 10, 20], "score": .8},
                {"label": "helmet", "bbox": [0, 0, 10, 20], "score": .95},
                {"label": "person", "bbox": [20, 0, 30, 20], "score": .9}]
        self.assertEqual(deduplicate_fused_detections(rows), rows)

    def test_reflective_shirt_is_not_renamed_vest(self):
        self.assertEqual(normalize_label("reflective shirt"), "reflective shirt")
        self.assertEqual(normalize_label("reflective safety vest"), "safety vest")

    def test_fusion_preserves_inputs_and_normalizes_winning_yolo_label(self):
        grounding = [{"label": "worker", "bbox": [0, 0, 10, 20], "score": .7}]
        yolo = [{"label": "person", "bbox": [0, 0, 10, 20], "score": .9},
                {"label": "worker", "bbox": [30, 0, 40, 20], "score": .8}]
        original = copy.deepcopy((grounding, yolo))
        result = fuse_detections(grounding, yolo)
        self.assertEqual((grounding, yolo), original)
        self.assertEqual([d["label"] for d in result], ["person", "person"])


if __name__ == "__main__":
    unittest.main()
