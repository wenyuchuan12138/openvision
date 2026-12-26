import json
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
from src.safety_geometry import person_regions, filter_equipment, get_pose_head_region
from src.spatial_analyzer import analyze_person_safety_by_spatial_relation as analyze, decide_status
from src.local_verifier import refine_with_local_ppe
from src.mask_safety_analyzer import analyze_safety_by_mask
from src.summary_report import build_summary_report


def det(label, box, **extra):
    return {"label": label, "bbox": box, "score": .9, **extra}


class PrecisionTests(unittest.TestCase):
    def test_construction_person_detector_keeps_detail_for_hd_inputs(self):
        from src.yolo_detector import YOLODetector

        model = YOLODetector.__new__(YOLODetector)
        person = det("person", [5, 10, 20, 40])
        with patch.object(model, "predict", return_value=[person, det("truck", [3, 3, 30, 25])]) as predict:
            self.assertEqual(model.predict_construction_people(Image.new("RGB", (1280, 720))), [person])
            self.assertEqual(predict.call_args.kwargs["imgsz"], 960)
            model.predict_construction_people(Image.new("RGB", (825, 570)))
            self.assertEqual(predict.call_args.kwargs["imgsz"], 640)

    def test_hanging_hat_inside_person_bbox_is_not_worn(self):
        person = det("person", [100, 100, 300, 700])
        pose = {"bbox": person["bbox"], "keypoints": [[170, 145], [190, 145]], "keypoint_scores": [.9, .9]}
        # This helmet is inside the old wide head region but beside the real head.
        report = analyze([person, det("helmet", [265, 105, 295, 145])], [pose])
        self.assertEqual(report["worn_helmet_count"], 0)
        self.assertEqual(report["unknown_helmet_person_count"], 1)

    def test_missing_detection_does_not_mean_absent(self):
        report = analyze([det("person", [0, 0, 100, 300])])
        self.assertEqual(report["missing_vest_person_count"], 0)
        self.assertEqual(report["unknown_vest_person_count"], 1)
        self.assertIsNone(report["person_results"][0]["has_safety_vest"])
        self.assertIn('null', json.dumps(report))

    def test_absence_requires_visible_explicit_negative_evidence(self):
        self.assertEqual(decide_status(False, {"status": "absent"})[0], "unknown")
        negative = {"status": "absent", "visible": True, "explicit_negative": True}
        self.assertEqual(decide_status(False, negative)[0], "absent")
        self.assertEqual(decide_status(True, negative)[0], "unknown")

    def test_low_confidence_pose_does_not_certify_head(self):
        self.assertIsNone(get_pose_head_region([[100, 100], [120, 110]], [.2, .2]))
        self.assertIsNone(get_pose_head_region([[100, 100], [120, 110]]))

    def test_pose_assignment_is_one_to_one(self):
        people = [det("person", [100, 100, 200, 400]), det("person", [110, 100, 210, 400])]
        poses = [{"bbox": people[0]["bbox"], "keypoints": [[140, 120], [160, 125]], "keypoint_scores": [.9, .9]}]
        self.assertEqual(sum(r["head_reliable"] for r in person_regions(people, poses)), 1)

    def test_head_region_scales_with_image(self):
        points = [[100, 100], [120, 110]]
        a = get_pose_head_region(points, [.9, .9])
        b = get_pose_head_region([[v*10 for v in p] for p in points], [.9, .9])
        np.testing.assert_allclose(b, np.array(a)*10)

    def test_body_sized_vest_rejected_without_modifying_bbox(self):
        full = det("safety vest", [100, 100, 200, 400])
        good = det("safety vest", [105, 160, 195, 270])
        kept, rejected = filter_equipment([det("person", full["bbox"]), full, good])
        self.assertEqual([d["label"] for d in kept], ["person", "safety vest"])
        self.assertEqual(rejected[0]["bbox"], full["bbox"])
        self.assertEqual(kept[1]["bbox"], good["bbox"])

    def test_local_rejection_does_not_create_negative_state(self):
        class NoPPE:
            def predict(self, image, conf):
                return []
        raw = [det("person", [10, 10, 100, 280]), det("safety vest", [20, 70, 90, 180])]
        refined, verification, audit = refine_with_local_ppe(Image.new("RGB", (200, 300)), raw, [], NoPPE())
        report = analyze(refined, [], verification)
        self.assertEqual(report["worn_vest_count"], 0)
        self.assertEqual(report["unknown_vest_person_count"], 1)
        self.assertGreater(len(audit["rejected"]), 0)

    def test_full_specialist_keeps_more_detail_for_distant_people_in_large_images(self):
        class Specialist:
            def __init__(self):
                self.calls = []

            def predict(self, image, conf, **kwargs):
                self.calls.append(kwargs)
                return []

        for image_size, person_height, expected in (
                ((1920, 1080), 80, {"imgsz": 1280}),
                ((1920, 1080), 180, {}),
                ((825, 570), 80, {})):
            with self.subTest(image_size=image_size, person_height=person_height):
                specialist = Specialist()
                refine_with_local_ppe(Image.new("RGB", image_size),
                                      [det("person", [100, 100, 145, 100 + person_height])],
                                      [], specialist)
                self.assertEqual(specialist.calls[0], {})
                self.assertEqual([options for options in specialist.calls if options],
                                 [expected] if expected else [])

    def test_grounding_crop_can_confirm_a_vest_only_with_unambiguous_ownership(self):
        class NoPPE:
            def predict(self, image, conf):
                return []

        class GroundingCrop:
            def predict(self, image, prompt, threshold, text_threshold, small_objects):
                return [det("reflective vest", [30, 30, 65, 65])], image

        image = Image.new("RGB", (200, 200))
        crouched = det("person", [50, 50, 130, 150])
        neighbor = det("person", [55, 45, 135, 150])
        for people, expected in (([crouched], 1), ([crouched, neighbor], 0)):
            with self.subTest(people=len(people)):
                refined, evidence, _ = refine_with_local_ppe(
                    image, people, [], NoPPE(), vest_detector=GroundingCrop)
                self.assertEqual(analyze(refined, [], evidence)["worn_vest_count"], expected)

    def test_local_equipment_cannot_move_to_neighbor(self):
        raw = [det("person", [100, 100, 200, 400]), det("person", [110, 100, 210, 400]),
               det("safety vest", [120, 170, 190, 260], person_id=2)]
        result = analyze(raw)["person_results"]
        self.assertIsNone(result[0]["has_safety_vest"])
        self.assertTrue(result[1]["has_safety_vest"])

    def test_full_frame_vest_not_duplicated_across_person_crops(self):
        class FullOnly:
            def predict(self, image, conf):
                return [det("safety vest", [120, 160, 185, 265])] if image.size == (300, 500) else []
        raw = [det("person", [100, 100, 200, 400]), det("person", [110, 100, 210, 400])]
        ds, verification, _ = refine_with_local_ppe(Image.new("RGB", (300, 500)), raw, [], FullOnly())
        self.assertEqual(sum(d["label"] == "safety vest" for d in ds), 1)
        self.assertEqual(analyze(ds, [], verification)["worn_vest_count"], 1)

    def test_one_selected_vest_per_person_despite_crop_fragments(self):
        class Detector:
            def predict(self, image, conf):
                if image.size == (300, 500):
                    return [det("safety vest", [110, 160, 190, 270], source="SH17")]
                return [det("safety vest", [15, 80, 80, 145], source="SH17")]
        raw = [det("person", [100, 100, 200, 400])]
        ds, _, _ = refine_with_local_ppe(Image.new("RGB", (300, 500)), raw, [], Detector())
        vests = [d for d in ds if d["label"] == "safety vest"]
        self.assertEqual(len(vests), 1)
        self.assertEqual(vests[0]["source"], "SH17 full")

    def test_duplicate_suppression_also_clears_stale_positive_evidence(self):
        class SameGarment:
            def predict(self, image, conf):
                if image.size == (300, 500):
                    return []
                # Identical people produce identical crops and rediscover one garment.
                return [det("safety vest", [25, 90, 85, 180])]
        raw = [det("person", [100, 100, 200, 400]), det("person", [100, 100, 200, 400])]
        ds, verification, audit = refine_with_local_ppe(Image.new("RGB", (300, 500)), raw, [], SameGarment())
        self.assertEqual(sum(d["label"] == "safety vest" for d in ds), 1)
        self.assertEqual(sum(v["vest"]["status"] == "present" for v in verification.values()), 1)
        removed = [a for a in audit["local_checks"] if a["verification"]["status"] == "unknown"]
        self.assertEqual(len(removed), 1)
        self.assertEqual(removed[0]["verification"]["reason"], "duplicate_proposal_removed")
        self.assertFalse(any(d["label"] == "safety vest" for d in removed[0]["selected"]))

    def test_mask_reuses_ownership_and_can_only_downgrade(self):
        raw = [det("person", [10, 10, 100, 280]), det("helmet", [35, 5, 65, 35])]
        spatial = analyze(raw)
        mask = np.zeros((300, 200), dtype=bool)
        mask[5:35, 35:65] = True
        masks = [{**raw[1], "mask": mask}]
        report = analyze_safety_by_mask(raw, masks, spatial_report=spatial)
        self.assertEqual(report["worn_helmet_count"], 1)
        masks[0]["mask"] = np.zeros_like(mask)
        report = analyze_safety_by_mask(raw, masks, spatial_report=spatial)
        self.assertEqual(report["unknown_helmet_person_count"], 1)
        self.assertEqual(spatial["worn_helmet_count"], 1)  # caller data is not mutated

    def test_summary_never_calls_unknown_all_safe(self):
        report = analyze([det("person", [0, 0, 100, 300])])
        summary = build_summary_report({"total_objects": 1}, "工地安全检测", "person.", report)
        self.assertIn("无法判断 1 人", summary)
        self.assertNotIn("所有检测到人员均匹配", summary)

    def test_same_person_upper_and_full_body_boxes_merge_into_single_box(self):
        from src.camera_construction import build_live_construction_boxes
        from src.safety_geometry import consolidate_construction_persons

        # Same worker predicted once above table [362, 352, 433, 491] and once full-height [358, 354, 419, 638],
        # plus a separate spare helmet on the table [409, 493, 442, 527] and a body-sized false helmet [430, 376, 548, 659].
        raw = [
            det("person", [362.8, 352.0, 433.2, 491.2], score=0.84),
            det("person", [358.3, 354.2, 419.1, 638.3], score=0.52),
            det("person", [438.7, 377.4, 548.0, 659.3], score=0.91),
            det("helmet", [372.0, 352.4, 404.9, 378.4], score=0.86),
            det("safety vest", [364.6, 383.5, 418.8, 456.1], score=0.82),
            det("helmet", [473.8, 377.6, 520.1, 407.3], score=0.88),
            det("safety vest", [469.3, 418.1, 545.9, 547.2], score=0.93),
            det("helmet", [435.0, 375.0, 546.0, 655.0], score=0.41),  # body-sized false helmet
            det("helmet", [409.0, 493.3, 442.0, 527.5], score=0.79),  # spare helmet on table
        ]
        consolidated = consolidate_construction_persons(raw)
        filtered, rejected = filter_equipment(consolidated)
        self.assertEqual(sum(d["label"] == "person" for d in filtered), 2)
        self.assertTrue(any(r.get("rejection_reason") == "body_sized_helmet_proposal" for r in rejected))
        report = analyze(filtered)
        live_boxes = build_live_construction_boxes({"detections": filtered, "spatial_report": report})
        # Strictly 1 box per person (2 workers -> 2 green boxes, zero yellow/table-helmet clutter!)
        self.assertEqual(len(live_boxes), 2)
        self.assertEqual([b["state"] for b in live_boxes], ["compliant", "compliant"])

    def test_zeroshot_contrastive_verifier_vetoes_baseball_cap_and_flags_plain_hoodie(self):
        class SpecialistStub:
            def predict(self, image, conf=0.3, **kwargs):
                if image.size == (600, 500):
                    return [
                        det("person", [60, 80, 180, 420], score=0.92, source="SH17"),
                        det("head", [95, 84, 145, 136], score=0.88, source="SH17"),
                        det("safety vest", [68, 145, 172, 285], score=0.91, source="SH17"),
                        det("person", [320, 90, 440, 430], score=0.93, source="SH17"),
                        det("head", [355, 94, 405, 146], score=0.86, source="SH17"),
                    ]
                return []

        # Person 1 had a false open-vocab 'helmet' on a soft baseball cap + valid orange vest;
        # Person 2 has bare hair + plain black hoodie.
        raw = [
            det("person", [60, 80, 180, 420], score=0.90),
            det("helmet", [94, 82, 146, 122], score=0.38, source="Grounding DINO"),
            det("person", [320, 90, 440, 430], score=0.91),
        ]
        mock_z_heads = {
            1: {"helmet_prob": 0.08, "bare_prob": 0.02, "soft_cap_prob": 0.90, "non_helmet_prob": 0.92},
            2: {"helmet_prob": 0.02, "bare_prob": 0.96, "soft_cap_prob": 0.02, "non_helmet_prob": 0.98},
        }
        mock_z_torsos = {
            1: {"vest_prob": 0.99, "plain_prob": 0.01},
            2: {"vest_prob": 0.03, "plain_prob": 0.97},
        }
        with patch("src.local_verifier.score_ppe_crops_zeroshot", return_value=(mock_z_heads, mock_z_torsos)):
            refined, verification, _ = refine_with_local_ppe(
                Image.new("RGB", (600, 500)), raw, [], SpecialistStub()
            )
        report = analyze(refined, [], verification)
        p1, p2 = report["person_results"]
        self.assertEqual(p1["helmet_status"], "absent")
        self.assertEqual(p1["vest_status"], "present")
        self.assertEqual(p2["helmet_status"], "absent")
        self.assertEqual(p2["vest_status"], "absent")


if __name__ == "__main__":
    unittest.main()
