import unittest
from src.workwear_labels import judge_workwear, training_targets, validate_splits


class WorkwearLabelsTest(unittest.TestCase):
    def test_partial_positive_with_unknown_style(self):
        row = dict(workwear="present", style="unknown", visible_region="sleeve",
                   visible_garment_box=[.5, .1, 1, .8], evidence="sleeve construction and tape")
        self.assertEqual(training_targets(row), {"target": 1, "mask": 1})
        self.assertEqual(judge_workwear("present"), "satisfied")
        self.assertEqual(judge_workwear("present", allowed_styles=["vest"]), "unknown")

    def test_unknown_not_negative(self):
        row = dict(workwear="unknown", visible_region="torso", visible_garment_box=[0, 0, 1, 1])
        self.assertEqual(training_targets(row)["mask"], 0)

    def test_scene_and_crop_leakage(self):
        for source, group in [("same", "other"), ("other", "same")]:
            with self.assertRaises(ValueError):
                validate_splits([dict(source_image_id="same", scene_group="same", split="train"),
                                 dict(source_image_id=source, scene_group=group, split="test")])

    def test_site_policy(self):
        self.assertEqual(judge_workwear("present", "long_sleeve", ["vest", "long_sleeve"]), "satisfied")
        self.assertEqual(judge_workwear("present", "long_sleeve", ["vest"]), "not_satisfied")


if __name__ == "__main__":
    unittest.main()
