import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
from PIL import Image
from src.evaluation import metrics, save_review, read_review, benchmark
from src.scene_rules import parse_rules, judge_count, run_rules, EXAMPLE_RULES
from src.video_analysis import Tracker, analyze_video
from src.query_plan import QueryError, validate_plan
from src.recognition_api import RecognitionResult
from src.visual_assistant import VisualAssistant
from src.workbench import rules_from_rows


class UpgradeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.image = self.directory / "image.png"
        Image.new("RGB", (100, 80)).save(self.image)
        self.box = {"label": "cat", "bbox": [10, 10, 30, 40]}
        self.details = {"objects": [{**self.box, "score": .9}], "matched_count": 1, "unknown_count": 0}
        self.api = Mock()
        self.api.run.side_effect = lambda *a, **kw: RecognitionResult(Image.new("RGB", (100, 80)), "ok", self.details)

    def test_rules_three_states_do_not_infer_absence(self):
        self.assertEqual(judge_count(0, 0, 0, 0)["status"], "unknown")
        self.assertEqual(judge_count(0, 0, 1, None)["status"], "unknown")
        self.assertEqual(judge_count(2, 4, 1, None)["status"], "satisfied")
        self.assertEqual(judge_count(3, 0, 0, 2)["status"], "not_satisfied")

    def test_rules_validate_before_inference_and_export_evidence(self):
        bad = {**EXAMPLE_RULES, "rules": [{"name": "x", "query": "cat", "min": True, "max": None}]}
        with self.assertRaises(ValueError):
            run_rules(self.api, self.image, json.dumps(bad))
        self.api.run.assert_not_called()
        report, pictures = run_rules(self.api, self.image, json.dumps(EXAMPLE_RULES))
        self.assertEqual(report["status"], "unknown")
        self.assertEqual(len(pictures), 2)

    def test_ppe_rules_share_one_inference_and_keep_unknown(self):
        self.api.run.side_effect = lambda *a, **kw: RecognitionResult(Image.new("RGB", (100, 80)), "ok", {
            "spatial_report": {"person_results": [{"helmet_status": "present", "vest_status": "unknown"}]}}
        )
        report, _ = run_rules(self.api, self.image, rules_from_rows([], True, True))
        self.assertEqual([r["status"] for r in report["rules"]], ["satisfied", "unknown"])
        self.api.run.assert_called_once()

    def test_ppe_without_detected_people_is_unknown(self):
        self.api.run.side_effect = lambda *a, **kw: RecognitionResult(Image.new("RGB", (100, 80)), "ok", {
            "spatial_report": {"person_results": []}}
        )
        report, _ = run_rules(self.api, self.image, rules_from_rows([], True, False))
        self.assertEqual(report["status"], "unknown")

    def test_metrics_one_to_one_wrong_labels_and_empty_denominator(self):
        score = metrics([self.box, self.box], [self.box])
        self.assertEqual((score["tp"], score["fp"], score["fn"]), (1, 1, 0))
        score = metrics([{**self.box, "label": "dog"}], [self.box])
        self.assertEqual((score["tp"], score["fp"], score["fn"]), (0, 1, 1))
        self.assertIsNone(metrics([], [])["precision"])

    def test_review_round_trip_and_current_vs_baseline(self):
        path = self.directory / "review.zip"
        save_review(path, self.image, "cat", "general", self.details, json.dumps([self.box]))
        record, _ = read_review(path)
        self.assertEqual(record["expected"], [self.box])
        report = benchmark(self.api, [path], self.directory)
        self.assertEqual(report["aggregate"]["current"]["f1"], 1)
        self.assertEqual(report["aggregate"]["baseline"]["f1"], 1)
        self.assertEqual(report["aggregate_by_scene"]["general"]["scored_samples"], 1)
        self.assertEqual(report["aggregate_by_scene"]["general"]["by_label"]["cat"]["current"]["tp"], 1)

    def test_benchmark_reports_missed_and_extra_labels_separately(self):
        path = self.directory / "review.zip"
        expected = {**self.box, "label": "helmet"}
        save_review(path, self.image, "", "construction", self.details, json.dumps([expected]))
        report = benchmark(self.api, [path], self.directory)
        labels = report["aggregate_by_scene"]["construction"]["by_label"]
        self.assertEqual(labels["helmet"]["current"]["fn"], 1)
        self.assertIsNone(labels["helmet"]["current"]["precision"])
        self.assertEqual(labels["cat"]["current"]["fp"], 1)
        self.assertIsNone(labels["cat"]["current"]["recall"])

    def test_review_rejects_out_of_bounds_and_tampering(self):
        path = self.directory / "review.zip"
        with self.assertRaises(ValueError):
            save_review(path, self.image, "cat", "general", self.details, json.dumps([{**self.box, "bbox": [0, 0, 200, 200]}]))
        save_review(path, self.image, "cat", "general", self.details, "[]")
        with zipfile.ZipFile(path) as z:
            content, record = z.read("image.png"), json.loads(z.read("review.json"))
        record["image_sha256"] = "bad"
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("image.png", content)
            z.writestr("review.json", json.dumps(record))
        with self.assertRaises(ValueError):
            read_review(path)

    def test_failed_benchmark_samples_not_silent_success(self):
        path = self.directory / "review.zip"
        save_review(path, self.image, "cat", "general", self.details, "[]")
        self.api.run.side_effect = ValueError("unavailable")
        report = benchmark(self.api, [path], self.directory)
        self.assertEqual(report["failed_samples"], 1)
        self.assertIsNone(report["aggregate"]["current"]["f1"])

    def test_track_identity_expiration_and_persistence(self):
        tracker = Tracker()
        for step in range(3):
            objects = tracker.update([self.box], step, step * 2)
        self.assertEqual(objects[0]["track_id"], 1)
        self.assertTrue(objects[0]["persistent"])
        objects = tracker.update([self.box], 6, 12)
        self.assertEqual(objects[0]["track_id"], 2)
        self.assertFalse(objects[0]["persistent"])

    def test_unknown_track_does_not_confirm_event(self):
        tracker = Tracker()
        for step in range(4):
            objects = tracker.update([{**self.box, "verification": {"status": "unknown"}}], step, step)
        self.assertFalse(objects[0]["persistent"])

    def test_ppe_events_require_three_adjacent_explicit_negatives(self):
        tracker = Tracker()
        for step, status in enumerate(["absent", "unknown", "absent", "absent", "absent", "absent"]):
            tracker.update([{**self.box, "ppe_status": {"helmet": status}}], step, step * 2)
        events = tracker.tracks[1]["ppe_history"]["helmet"]["events"]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0], {"first_observed": 4, "confirmed_at": 8, "last_observed": 10})

    def test_video_real_decoder_sampling_and_bounds(self):
        path = str(self.directory / "clip.avi")
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 5, (100, 80))
        self.assertTrue(writer.isOpened())
        for _ in range(25):
            writer.write(np.zeros((80, 100, 3), dtype=np.uint8))
        writer.release()
        report, pictures = analyze_video(self.api, path, "general", "cat", self.directory, 1, 3)
        self.assertEqual(len(pictures), 3)
        self.assertTrue(report["truncated"])
        self.assertEqual(len(report["events"]), 1)
        self.assertTrue(report["events"][0]["persistent"])
        with self.assertRaises(ValueError):
            analyze_video(self.api, path, "general", "cat", self.directory, 0, 3)

    def test_multi_relationship_plan_retains_all_conditions(self):
        plan = validate_plan({"targets": ["cup"], "attributes": ["red"], "relations": [
            {"predicate": "on", "reference": "table"}, {"predicate": "near", "reference": "bottle"}]})
        self.assertEqual(len(plan.relations), 2)
        with self.assertRaises(QueryError):
            validate_plan({"relations": [{"predicate": "execute", "reference": "code"}]})

    def test_semantic_followup_preserves_previous_unknown(self):
        detector = Mock()
        detector.predict.return_value = ([{**self.box, "score": .9}], None)
        vlm = Mock()
        vlm.verify.return_value = {}
        assistant = VisualAssistant(lambda: detector, lambda: vlm)
        *_, state = assistant.run(str(self.image), "红色猫")
        vlm.plan.return_value = validate_plan({"action": "refine", "attributes": ["small"]})
        vlm.verify.return_value = {1: {"status": "match", "reason": "small"}}
        _, _, details, _ = assistant.run(str(self.image), "只保留小的", state)
        self.assertEqual(details["matched_count"], 0)
        self.assertEqual(details["unknown_count"], 1)

    def test_refine_with_target_does_not_reintroduce_filtered_objects(self):
        detector = Mock()
        detector.predict.return_value = ([{**self.box, "score": .9}, {"label": "cat", "bbox": [60, 10, 90, 40], "score": .8}], None)
        vlm = Mock()
        vlm.verify.side_effect = lambda image, objects, plan: {o["object_id"]: {"status": "match", "reason": "red"} for o in objects}
        assistant = VisualAssistant(lambda: detector, lambda: vlm)
        *_, state = assistant.run(str(self.image), "猫")
        *_, state = assistant.run(str(self.image), "只保留左边的", state)
        _, _, details, _ = assistant.run(str(self.image), "只保留红色猫", state)
        self.assertEqual(details["matched_count"], 1)
        self.assertEqual(details["objects"][0]["bbox"], self.box["bbox"])

    def test_batched_verification_failure_keeps_other_evidence(self):
        detector = Mock()
        detector.predict.return_value = ([{"label": "cat", "bbox": [i*10, 1, i*10+8, 9], "score": .9} for i in range(9)], None)
        vlm = Mock()
        calls = []
        def verify(image, objects, plan):
            calls.append(len(objects))
            if len(calls) == 2:
                raise QueryError("invalid response")
            return {o["object_id"]: {"status": "match", "reason": "red"} for o in objects}
        vlm.verify.side_effect = verify
        assistant = VisualAssistant(lambda: detector, lambda: vlm)
        _, _, details, _ = assistant.run(str(self.image), "红色猫")
        self.assertEqual(calls, [4, 4, 1])
        self.assertEqual((details["matched_count"], details["unknown_count"]), (5, 4))

    def test_gpu_oom_stops_verification_without_positive_fallback(self):
        detector = Mock()
        detector.predict.return_value = ([{**self.box, "score": .9}], None)
        vlm = Mock()
        vlm.verify.side_effect = RuntimeError("CUDA out of memory")
        assistant = VisualAssistant(lambda: detector, lambda: vlm)
        _, _, details, _ = assistant.run(str(self.image), "红色猫")
        self.assertEqual((details["matched_count"], details["unknown_count"]), (0, 1))
        self.assertIn("显存", details["objects"][0]["verification"]["reason"])
        vlm.verify.assert_called_once()

    def test_notebook_workbench_constructs_without_models(self):
        import ipywidgets as w
        from src.workbench_widgets import workbench_widgets
        from types import SimpleNamespace
        panel = workbench_widgets(SimpleNamespace(api=self.api, image_path=str(self.image)), w.FileUpload(), w.Button())
        self.assertEqual(len(panel.children[0].children), 2)
