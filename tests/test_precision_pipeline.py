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

    def test_single_box_per_person_merges_vertical_split_without_merging_neighbors(self):
        from src.camera_construction import build_live_construction_boxes
        from src.safety_geometry import merge_truncated_person_boxes

        # Wheelbarrow upper-body + full-body split of same worker -> merged to 1 box
        split_worker = [
            det("person", [300, 350, 360, 500], score=0.88),
            det("person", [298, 348, 362, 580], score=0.84),
            # Two side-by-side tiny distant stair workers -> MUST stay 2 separate boxes
            det("person", [120, 520, 142, 560], score=0.76),
            det("person", [145, 519, 167, 559], score=0.74),
        ]
        consolidated = merge_truncated_person_boxes(split_worker)
        persons = [d for d in consolidated if d["label"] == "person"]
        self.assertEqual(len(persons), 3)
        wheelbarrow_box = max(persons, key=lambda p: p["bbox"][3] - p["bbox"][1])["bbox"]
        self.assertLessEqual(wheelbarrow_box[1], 350)
        self.assertGreaterEqual(wheelbarrow_box[3], 580)

        # Even if an extra body-sized "helmet" / unmatched vest box exists, output emits strictly 1 box per person
        noisy_dets = [
            det("person", [100, 100, 200, 360], score=0.92),
            det("helmet", [130, 96, 170, 134], score=0.90),
            det("safety vest", [112, 160, 188, 270], score=0.89),
            det("helmet", [98, 98, 202, 362], score=0.45),  # body-sized hallucinated unmatched helmet
            det("safety vest", [101, 102, 199, 358], score=0.40),
        ]
        filtered, _ = filter_equipment(noisy_dets)
        rep = analyze(filtered)
        boxes = build_live_construction_boxes({"detections": filtered, "spatial_report": rep}, include_equipment=False)
        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0]["state"], "compliant")

    def test_local_dino_vest_hallucination_blocked_on_plain_dark_shirt(self):
        rng = np.random.default_rng(42)
        canvas = rng.integers(135, 175, size=(420, 320, 3), dtype=np.uint8)
        # Worker torso wearing plain dark charcoal shirt (no high-vis color, no reflective stripes)
        canvas[120:260, 105:195] = rng.integers(34, 54, size=(140, 90, 3), dtype=np.uint8)
        image = Image.fromarray(canvas, mode="RGB")

        class HelmetOnlyPPE:
            def predict(self, im, conf):
                if im.size == image.size:
                    return [det("helmet", [130, 76, 170, 112], score=0.88)]
                return []

        class HallucinatingDinoCrop:
            def predict(self, crop, text_prompt, threshold, text_threshold, **kwargs):
                return ([det("safety vest", [30, 65, 125, 195], score=0.42)], crop)

        people = [det("person", [95, 75, 205, 360], score=0.93)]
        refined, evidence, _ = refine_with_local_ppe(
            image, people, [], HelmetOnlyPPE(), vest_detector=HallucinatingDinoCrop
        )
        rep = analyze(refined, [], evidence)
        self.assertEqual(rep["worn_vest_count"], 0)
        self.assertEqual(rep["person_results"][0]["vest_status"], "absent")

    def test_empty_warehouse_clutter_rejected_while_seeded_small_workers_preserved(self):
        from src.recognition_service import recover_small_construction_people

        rng = np.random.default_rng(123)
        canvas = rng.integers(80, 145, size=(600, 900, 3), dtype=np.uint8)
        # Bright yellow-orange patch at [210..235, 420..445] for real seeded small worker's high-vis vest
        canvas[425:444, 212:226] = [250, 165, 20]
        warehouse_img = Image.fromarray(canvas, mode="RGB")

        class NoisyTileYOLO:
            def predict_construction_people(self, tile, conf=0.25):
                # Emits single-engine low-conf ceiling truss hanger, thin rack upright, and shelf corner
                return [
                    {"label": "person", "score": 0.25, "bbox": [30.0, 1.0, 44.0, 22.0], "source": "YOLO"},
                    {"label": "person", "score": 0.26, "bbox": [60.0, 90.0, 66.0, 138.0], "source": "YOLO"},
                    {"label": "person", "score": 0.24, "bbox": [110.0, 120.0, 124.0, 148.0], "source": "YOLO"},
                ]

        class NoisyTilePPE:
            def predict(self, tile, conf=0.25, imgsz=640):
                # Isolated yellow rack bumper "safety vest" without person consensus or helmet pair
                return [{"label": "safety vest", "score": 0.33, "bbox": [80.0, 100.0, 92.0, 118.0], "source": "SH17"}]

        # 1. Empty warehouse (0 full-frame people): all single-engine noisy clutter & isolated yellow bumpers rejected!
        empty_out = recover_small_construction_people(
            warehouse_img, [], NoisyTileYOLO(), ppe_detector=NoisyTilePPE(), detector=None, threshold=0.30
        )
        self.assertEqual([d for d in empty_out if d["label"] == "person"], [])

        # 2. Distant construction stairs with confirmed full-frame small worker seed + nearby zoomed worker
        class SeededZoomDino:
            def predict(self, crop, prompt, threshold=0.20, text_threshold=0.18, **kwargs):
                return ([
                    {"label": "worker", "score": 0.29, "bbox": [110.0, 90.0, 126.0, 122.0]},
                    {"label": "shelf", "score": 0.45, "bbox": [40.0, 60.0, 58.0, 96.0]},
                    {"label": "person", "score": 0.25, "bbox": [41.0, 61.0, 57.0, 95.0]},  # overlaps higher-score 'shelf' -> vetoed!
                ], crop)

        class QuietTileYOLO:
            def predict_construction_people(self, tile, conf=0.14):
                return []

        seeds = [{"label": "person", "score": 0.42, "bbox": [210.0, 415.0, 226.0, 446.0], "source": "Grounding DINO"}]
        seeded_out = recover_small_construction_people(
            warehouse_img, seeds, QuietTileYOLO(), ppe_detector=None, detector=SeededZoomDino(), threshold=0.30
        )
        recovered_persons = [d for d in seeded_out if d["label"] == "person"]
        self.assertEqual(len(recovered_persons), 2)


if __name__ == "__main__":
    unittest.main()
