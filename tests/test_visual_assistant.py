import copy
import tempfile
import unittest
from pathlib import Path
from PIL import Image
from src.query_plan import basic_plan, validate_plan, QueryError
from src.visual_assistant import VisualAssistant
from src.vision_language import QwenVisionLanguage


class Detector:
    def __init__(self):
        self.calls = 0

    def predict(self, path, prompt, threshold, text_threshold):
        self.calls += 1
        return [{"label": "cup", "bbox": [10, 10, 30, 40], "score": .9},
                {"label": "cup", "bbox": [65, 10, 85, 40], "score": .8}], None


class AssistantTests(unittest.TestCase):
    def test_basic_query_accepts_category_lists_without_discarding_conditions(self):
        for query in ('find cars and trucks', '框出汽车和卡车', 'car and truck'):
            plan = basic_plan(query)
            self.assertEqual(len(plan.targets), 2)
        self.assertEqual(basic_plan('car and truck').targets, ['car', 'truck'])
        self.assertEqual(basic_plan('cell phone and fire truck').targets, ['cell phone', 'fire truck'])
        for query in ('car near truck', 'red car and truck'):
            with self.assertRaises(QueryError):
                basic_plan(query)

    def test_multiple_targets_ignore_a_joined_model_label(self):
        from unittest.mock import patch
        detections = [{"label": name, "bbox": box, "score": .9} for name, box in [
            ("car truck", [2, 2, 28, 30]), ("car", [32, 2, 58, 30]), ("truck", [62, 2, 88, 30]),
        ]]
        with patch.object(self.detector, "predict", return_value=(detections, None)):
            _, _, details, _ = self.assistant.run(self.path, "car and truck")
        self.assertCountEqual([row["label"] for row in details["objects"]], ["car", "truck"])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = str(Path(self.temp.name) / "image.png")
        Image.new("RGB", (100, 80), "white").save(self.path)
        self.detector = Detector()
        self.assistant = VisualAssistant(lambda: self.detector)

    def test_chinese_search_count_refine_inspect_and_state_immutability(self):
        _, _, details, state = self.assistant.run(self.path, "框出所有杯子")
        self.assertEqual(details["matched_count"], 2)
        snapshot = copy.deepcopy(state)
        _, _, details, state = self.assistant.run(self.path, "只保留左边的", state)
        self.assertEqual(snapshot["selected_ids"], [1, 2])
        self.assertEqual(details["matched_count"], 1)
        _, _, details, state = self.assistant.run(self.path, "有几个", state)
        self.assertEqual(details["matched_count"], 1)
        _, message, _, state = self.assistant.run(self.path, "第1个是什么", state)
        self.assertIn("对象 #1", message)
        self.assertEqual(self.detector.calls, 1)

    def test_new_image_content_at_same_path_clears_context(self):
        *_, state = self.assistant.run(self.path, "杯子")
        Image.new("RGB", (100, 80), "black").save(self.path)
        with self.assertRaises(QueryError):
            self.assistant.run(self.path, "有几个", state)

    def test_sessions_do_not_share_selection(self):
        *_, a = self.assistant.run(self.path, "杯子")
        *_, b = self.assistant.run(self.path, "杯子")
        *_, a = self.assistant.run(self.path, "只保留左边的", a)
        self.assertEqual(b["selected_ids"], [1, 2])
        self.assertEqual(a["selected_ids"], [1])

    def test_unsupported_conditions_are_not_silently_dropped(self):
        for query in ("桌上的红色杯子", "不是红色的杯子", "最左边的杯子", "cup near table"):
            with self.subTest(query=query), self.assertRaises(QueryError):
                self.assistant.run(self.path, query)
        self.assertEqual(self.detector.calls, 0)

    def test_color_requires_verifier_even_for_english(self):
        for query in ("红色杯子", "red cup"):
            with self.assertRaises(QueryError):
                self.assistant.run(self.path, query)
        self.assertEqual(self.detector.calls, 0)

    def test_missing_verification_is_unknown_not_match(self):
        class VLM:
            def verify(self, image, objects, plan):
                return {objects[0]["object_id"]: {"status": "match", "reason": "红色可见"}}
        assistant = VisualAssistant(lambda: self.detector, lambda: VLM())
        _, _, details, state = assistant.run(self.path, "红色杯子")
        self.assertEqual(details["matched_count"], 1)
        self.assertEqual(details["unknown_count"], 1)

        _, _, details, _ = assistant.run(self.path, "有几个", state)
        self.assertEqual(details["matched_count"], 1)
        self.assertEqual(details["unknown_count"], 1)

    def test_verification_cap_does_not_silently_drop_extra_candidates(self):
        self.detector.predict = lambda *a: ([{"label": "cup", "bbox": [i*10, 1, i*10+8, 9], "score": .9} for i in range(9)], None)
        class VLM:
            def verify(self, image, objects, plan):
                assert len(objects) <= 8
                return {o["object_id"]: {"status": "match", "reason": "颜色可见"} for o in objects}
        assistant = VisualAssistant(lambda: self.detector, lambda: VLM())
        _, _, details, _ = assistant.run(self.path, "红色杯子")
        self.assertEqual(details["matched_count"], 9)
        self.assertEqual(details["unknown_count"], 0)

    def test_failed_verification_never_falls_back_to_positive(self):
        class VLM:
            def verify(self, *args):
                raise QueryError("invalid model JSON")
        assistant = VisualAssistant(lambda: self.detector, lambda: VLM())
        _, _, details, _ = assistant.run(self.path, "红色杯子")
        self.assertEqual(details["matched_count"], 0)
        self.assertEqual(details["unknown_count"], 2)

    def test_empty_detections_do_not_assert_absence(self):
        self.detector.predict = lambda *a: ([], None)
        _, message, details, state = self.assistant.run(self.path, "杯子")
        self.assertIn("不代表", message)
        self.assertEqual(details["matched_count"], 0)
        _, _, details, _ = self.assistant.run(self.path, "有几个", state)
        self.assertEqual(details["matched_count"], 0)

    def test_object_ids_stay_stable_when_detection_order_changes(self):
        *_, state = self.assistant.run(self.path, "杯子")
        previous_predict = self.detector.predict
        def reverse(*args):
            rows, image = previous_predict(*args)
            return rows[::-1], image
        self.detector.predict = reverse
        *_, new_state = self.assistant.run(self.path, "杯子", state)
        self.assertEqual(new_state["selected_ids"], state["selected_ids"])

    def test_relation_plan_is_forwarded_without_generating_boxes(self):
        class VLM:
            def plan(self, query, context):
                return validate_plan({"targets": ["cup"], "relation": {"predicate": "on", "reference": "table"}})
            def verify(self, image, objects, plan):
                assert plan.relation["reference"] == "table"
                return {o["object_id"]: {"status": "unknown", "reason": "参照物被遮挡"} for o in objects}
        assistant = VisualAssistant(lambda: self.detector, lambda: VLM())
        _, _, details, _ = assistant.run(self.path, "桌上的杯子")
        self.assertEqual(details["matched_count"], 0)
        self.assertEqual(details["unknown_count"], 2)

    def test_invalid_plan_is_rejected(self):
        for data in ({"targets": None}, {"action": "run_code"}, {"targets": ["cat; delete"]},
                     {"action": "inspect", "object_id": True}, {"action": "inspect", "object_id": 1, "attributes": ["red"]}):
            with self.subTest(data=data), self.assertRaises(QueryError):
                validate_plan(data)

    def test_holding_requires_consistent_visible_evidence(self):
        vlm = object.__new__(QwenVisionLanguage)
        objects = [dict(object_id=1, label="person", bbox=[0, 0, 50, 70])]
        for phrase, observation, expected in [
            ("没拿手机", "holding", "unknown"), ("没拿手机", "absent", "match"),
            ("手里没有握着笔", None, "unknown"), ("左手拿着杯子", "unknown", "unknown"),
            ("拿着不锈钢杯", "holding", "match"), ("举着牌子", "absent", "unknown"),
        ]:
            row = dict(object_id=1, status="match", reason="test", hand_evidence=observation)
            vlm.generate = lambda *args: {"results": [row]}
            plan = validate_plan({"attributes": ["穿黑衣", phrase]})
            with self.subTest(phrase=phrase, observation=observation):
                self.assertEqual(vlm.verify(Image.new("RGB", (60, 80)), objects, plan)[1]["status"], expected)

    def test_vlm_cannot_return_new_or_duplicate_ids(self):
        vlm = object.__new__(QwenVisionLanguage)
        objects = [{"object_id": 1, "label": "cup", "bbox": [1, 1, 20, 20]}]
        for results in ([{"object_id": 99, "status": "match", "reason": "x"}],
                        [{"object_id": 1, "status": "match", "reason": "x"}]*2):
            vlm.generate = lambda *args: {"results": results}
            with self.assertRaises(QueryError):
                vlm.verify(Image.new("RGB", (100, 80)), objects, basic_plan("红色杯子"))


if __name__ == "__main__":
    unittest.main()
