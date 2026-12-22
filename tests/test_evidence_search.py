import tempfile
import unittest
import zipfile
from pathlib import Path

from PIL import Image

from src.review_samples import collect_sample, export_samples, load_sample
from src.studio import Studio
from src.video_search import search_video


class EvidenceTests(unittest.TestCase):
    def test_empty_results_distinguish_absent_categories_and_unmatched_conditions(self):
        from src.video_search import missing_category
        record = dict(id="v", frames=[dict(time=0, persons=[
            dict(track_id="1:1", decision={"checks": {"helmet": "unknown"}})])])
        self.assertIsNone(missing_category(record, "工人"))
        self.assertIsNone(missing_category(record, "帮我找回他"))
        self.assertIsNone(missing_category(record, "找出穿蓝衣的师傅"))
        self.assertEqual(missing_category(record, "帮我找出门把手"), "door handle")
        self.assertIn("装备条件", search_video(record, "没戴安全帽的人")[0])
        self.assertIn("没有可确认的轨迹", search_video(record, "追踪1:7")[0])
        record["frames"][0]["objects"] = [dict(track_id="1:2", label="door handle")]
        self.assertIsNone(missing_category(record, "门把手"))
        self.assertEqual(search_video(record, "门把手")[1][0][1], "v|0|1:2")

    def test_spoken_recovery_keeps_reference_and_maximum_gap(self):
        from src.video_search import recovery_request
        for text in ("遮挡后重新找回他", "被挡住了帮我把他找回来", "帮我找回刚才那个目标"):
            self.assertEqual(recovery_request(text, "1:3"), ("1:3", 6))
        self.assertEqual(recovery_request("找回编号2：4最多断两秒半", "1:3"), ("2:4", 2.5))
        self.assertEqual(recovery_request("间隔不超过0.5秒帮我找回它", "1:3"), ("1:3", .5))
        for text in ("不要找回他", "找回他最多断两秒最多断三秒", "找回他只要蓝衣服的", "找回他最多断零秒"):
            with self.assertRaises(ValueError):
                recovery_request(text, "1:3")

    def test_recovery_abstains_on_competition_changed_color_and_overlap(self):
        import json
        import numpy as np
        from types import SimpleNamespace
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp, patch("src.video_handoff.cv2.VideoCapture") as cap:
            video = SimpleNamespace(active=False, directory=Path(tmp))
            root = video.directory / "v"
            root.mkdir()
            (root / "source.mp4").touch()
            box = [.1, .1, .8, .8]
            record = dict(id="v", frames=[dict(time=i, persons=[dict(track_id=k)])
                          for i, k in enumerate(("1:1", "1:2", "1:3"))])
            def probe(other=None, color=50):
                rows = [{("1:1" if i < 6 else "1:2"): box} for i in range(12)]
                if other:
                    rows[5 if other == "1:2" else 6][other] = box
                (root / "tracks.jsonl").write_text("".join(json.dumps([i/10, b])+"\n" for i,b in enumerate(rows)))
                cap.return_value.read.side_effect = [(True, np.full((80, 80, 3), c, np.uint8))
                                                    for c in [50]*3 + [color]*3]
                return search_video(record, "帮我找回他", video=video, selected_track="1:1")
            self.assertIn("待复核候选", probe()[0])
            self.assertFalse(probe("1:3")[1])
            self.assertFalse(probe("1:2")[1])
            self.assertFalse(probe(color=210)[1])

    def test_explicit_handoff_rejects_overlapping_tracks_and_cuts(self):
        import json
        from types import SimpleNamespace
        record = dict(id="v", frames=[dict(time=i, persons=[dict(track_id=f"1:{i+1}")]) for i in range(2)])
        with tempfile.TemporaryDirectory() as tmp:
            video = SimpleNamespace(active=False, directory=Path(tmp))
            folder = video.directory / "v"
            folder.mkdir()
            path = folder / "tracks.jsonl"
            def query(text):
                return search_video(record, text, video=video)[1]
            text = "跟住轨迹1:1，换号后接着跟1:2"
            path.write_text(json.dumps([0, {"1:1": [], "1:2": []}]))
            with self.assertRaisesRegex(ValueError, "重叠"):
                query(text)
            with self.assertRaisesRegex(ValueError, "镜头"):
                query("跟住1:1然后跟2:1")
            path.write_text('[0,{"1:1":[]}]\n[0.8,{"1:2":[]}]')
            self.assertEqual(query(text)[1][1], "v|1|1:2|inf|join|0.8")
            record["frames"][1]["persons"][0]["label"] = "car"
            with self.assertRaisesRegex(ValueError, "类别"):
                query(text)

    def test_switch_excludes_old_subject_before_ranking_and_retains_reference(self):
        from types import SimpleNamespace
        people = [dict(track_id=f"1:{n}", bbox=[x, 0, x+10, 10])
                  for n, x in enumerate((10, 30, 90), 1)]
        record = dict(id="v", frames=[dict(time=0, persons=people)])

        def query(text, selected="1:1"):
            return [key.split("|")[2] for _, key in search_video(
                record, text, selected_track=selected, video=SimpleNamespace(record=record, active=False))[1]]

        self.assertEqual(query("别跟他了，改跟最左边的工人"), ["1:2"])
        self.assertEqual(query("别跟他，改跟他左边那个人", "1:2"), ["1:1"])
        self.assertEqual(query("只看他右侧的工人", "1:2"), ["1:3"])
        self.assertFalse(query("跟住他右边的那位师傅"))
        self.assertEqual(query("跟住他右边最近的那个人"), ["1:2"])
        self.assertEqual(query("跟住轨迹1:3左边最远的人"), ["1:1"])
        self.assertEqual(query("不要跟着他，跟住离他最近的人"), ["1:2"])
        self.assertEqual(query("别追踪编号1：3了换成只看离他最远的人"), ["1:1"])
        self.assertEqual(query("别跟他了，改跟轨迹1:3"), ["1:3"])
        self.assertFalse(query("别跟他了，改跟轨迹1:1"))
        with self.assertRaisesRegex(ValueError, "旁边"):
            query("别跟他，跟旁边那个人")
        with self.assertRaisesRegex(ValueError, "排除"):
            query("别跟着他，跟住最左边的人", None)
        with self.assertRaisesRegex(ValueError, "找不到"):
            query("别跟轨迹9:9，改跟最右边的人")
        self.assertEqual(query("跟住最左边的人"), ["1:1"])

    def test_approach_requires_subject_motion_after_vertical_pan(self):
        import numpy as np
        from types import SimpleNamespace
        texture = np.random.default_rng(12).integers(0, 256, (220, 320), dtype=np.uint8)
        def person(n, y):
            return dict(track_id=f"1:{n}", bbox=[80, y, 100, y+40])
        frames = [dict(time=i, persons=[person(1, 20), person(2, 110-15*i)]) for i in range(3)]
        record = dict(id="v", frames=frames)
        self.assertFalse(search_video(record, "找走近他的人", selected_track="1:2")[1])
        with tempfile.TemporaryDirectory() as folder:
            def path(i, original=True):
                return Path(folder) / f"{i}.png"
            for i, frame in enumerate(frames):
                top = 20-8*i
                Image.fromarray(texture[top:top+180]).save(path(i))
                frame.update(original=str(path(i)), persons=[person(1, 20+8*i), person(2, 110-7*i)])
            video = SimpleNamespace(active=False, record=record, frame_path=path)
            def query(ref):
                return search_video(record, "找走近他的人", selected_track=ref, video=video)[1]
            self.assertFalse(query("1:2"))
            self.assertEqual([k for _, k in query("1:1")], [f"v|{i}|1:2" for i in range(3)])
            Image.new("L", (320, 180)).save(path(1))
            self.assertFalse(query("1:1"))

    def test_distance_event_is_bound_to_one_selected_reference(self):
        def person(n, x):
            return dict(track_id=f"1:{n}", bbox=[x, 0, x+10, 40])
        frames = [dict(time=i, persons=[person(1, x), person(2, 80), person(3, 180)])
                  for i, x in enumerate([10, 30, 60, 60, 40, 10, 10])]
        record = dict(id="v", frames=frames)
        def query(text, ref="1:2"):
            return [key.split("|")[1:3] for _, key in search_video(record, text, selected_track=ref)[1]]
        self.assertEqual(query("只看先靠近他又走开的工人"), [[str(i), "1:1"] for i in range(6)])
        self.assertEqual(query("跟住走近轨迹1:2后又离开的师傅", "1:3"), [[str(i), "1:1"] for i in range(7)])
        self.assertFalse(query("找出先远离她再靠近的人"))
        self.assertFalse(query("找靠近他的人", "1:3"))
        frames[3]["persons"][1]["track_id"] = "1:4"
        self.assertFalse(query("找先靠近刚才那个人然后走远的人"))
        with self.assertRaisesRegex(ValueError, "参照"):
            query("跟住走近他的人", None)

    def test_distance_reference_is_not_the_subject(self):
        def person(n, x):
            return dict(track_id=f"1:{n}", bbox=[x, 0, x+10, 10])
        ref = person(1, 50)
        record = dict(id="v", frames=[dict(time=i, persons=people) for i, people in enumerate([
            [ref, person(2, 40), person(3, 60)],
            [ref, person(2, 40), person(3, 80)],
            [ref, person(2, 10), person(3, 60)],
            [person(2, 10), person(3, 60)]])])
        def pairs(text):
            return [key.split("|")[1:3] for _, key in search_video(record, text, selected_track="1:1")[1]]
        self.assertEqual(pairs("只看离他最近的人"), [["1", "1:2"], ["2", "1:3"]])
        self.assertEqual(pairs("每一帧看看谁跟他挨得最近"), pairs("只看离他最近的人"))
        for text in ("别一直跟着同一个人，每帧看看谁跟他挨得最近",
                     "只看离他最近的人，不要锁定同一个目标"):
            self.assertEqual(pairs(text), [["1", "1:2"], ["2", "1:3"]])
        for text in ("不要跟着他", "别再追踪离他最近的人", "只看离他最近的人，别跟着穿蓝衣的人"):
            with self.assertRaisesRegex(ValueError, "取消"):
                pairs(text)
        self.assertEqual(pairs("逐帧查一下谁和她离得最远"), pairs("找离轨迹1:1最远的工人"))
        self.assertEqual(pairs("谁跟他挨得最近就一直跟着谁"), pairs("跟住离他最近的工人"))
        self.assertEqual(pairs("跟住离他最近的工人，别跟丢了！"), [["1", "1:2"], ["2", "1:2"], ["3", "1:2"]])
        self.assertEqual(pairs("找离轨迹1:1最远的工人"), [["1", "1:3"], ["2", "1:2"]])
        self.assertEqual(pairs("帮我跟住离他最近的那位师傅"), [[str(i), "1:2"] for i in (1, 2, 3)])
        self.assertEqual(pairs("两秒到三秒，盯住离她最近的人"), [["2", "1:3"], ["3", "1:3"]])
        with self.assertRaisesRegex(ValueError, "参照"):
            search_video(record, "找离他最近的人")

    def test_equipment_question_stays_on_selected_worker(self):
        def worker(n, state):
            return dict(track_id=f"1:{n}", decision=dict(checks={"helmet": state}))
        frames = [dict(time=i, persons=[worker(1, "not_satisfied"), worker(2, state)])
                  for i, state in enumerate(["unknown", "not_satisfied", "satisfied"])]
        record = dict(id="v", frames=frames)
        for question in ("他什么时候没戴安全帽？", "刚才那位师傅哪几秒没戴安全帽",
                         "编号1:2没戴安全帽", "一秒到两秒，她没戴安全帽"):
            _, hits = search_video(record, question, selected_track="1:2")
            self.assertEqual([key for _, key in hits], ["v|1|1:2|2.0"])
        with self.assertRaisesRegex(ValueError, "选择具体轨迹"):
            search_video(record, "他什么时候没戴安全帽")

    def test_simple_follow_and_pronoun_keep_selected_identity(self):
        first = dict(track_id="1:1", label="person")
        later = dict(track_id="1:2", label="person")
        record = dict(id="v", frames=[dict(time=i, objects=people) for i, people in enumerate([
            [first, dict(later, pending_confirmation=True)], [first, later], [later], [first, later]])])
        def keys(text, selected=None):
            return [key for _, key in search_video(record, text, selected_track=selected)[1]]
        self.assertEqual(keys("跟住工人"), ["v|0|1:1", "v|1|1:1", "v|3|1:1"])
        self.assertEqual(len(keys("跟住所有工人")), 6)
        self.assertEqual(len(keys("只看工人")), 6)
        self.assertEqual(keys("一秒到两秒，继续跟着他", "1:2"), ["v|1|1:2|2.0", "v|2|1:2|2.0"])
        self.assertEqual(keys("盯住刚才那个人", "1:1"), keys("跟住工人"))
        with self.assertRaisesRegex(ValueError, "选择具体轨迹"):
            keys("接着跟住她")
        with self.assertRaisesRegex(ValueError, "唯一"):
            keys("一到三秒，帮我盯住人")

    def test_group_follow_adds_late_targets_and_preserves_confirmed_ids(self):
        def person(number, state):
            return dict(track_id=f"1:{number}", decision=dict(checks={"helmet": state}))
        frames = [dict(time=i, persons=[person(n, state) for n, state in enumerate(states, 1)])
                  for i, states in enumerate([
                      ["not_satisfied", "not_satisfied", "unknown"],
                      ["satisfied", "unknown", "not_satisfied"],
                      ["satisfied", "satisfied", "satisfied"]])]
        record = dict(id="v", frames=frames)
        summary, hits = search_video(record, "跟住所有没戴安全帽的工人")
        self.assertIn("后续条件变化", summary)
        self.assertEqual([key for _, key in hits], [f"v|{i}|1:{n}" for i in range(3)
                                                   for n in range(1, 3 if i == 0 else 4)])
        _, filtered = search_video(record, "只看没戴安全帽的人")
        self.assertEqual([key for _, key in filtered], ["v|0|1:1|1.0", "v|0|1:2|1.0", "v|1|1:3|2.0"])
        with self.assertRaisesRegex(ValueError, "唯一"):
            search_video(record, "盯住没戴安全帽的工人")

    def test_query(self):
        car = dict(label="car", track_id="1:3")
        frames = [dict(time=t, objects=[car]) for t in (1, 10, 30, 31)]
        summary, choices = search_video(dict(id="v", frames=frames), "第10秒到30秒有几辆汽车？")
        self.assertEqual([key for _, key in choices], ["v|1|1:3|30.0", "v|2|1:3|30.0"])
        self.assertIn("1 条轨迹", summary)
        self.assertEqual(search_video(dict(id="v", frames=frames), "十秒到三十秒的汽车")[1], choices)
        with self.assertRaises(ValueError):
            search_video(dict(id="v", frames=frames), "蓝色汽车")

    def test_spoken_half_seconds_and_minutes_are_not_truncated(self):
        frames = [dict(time=t, objects=[dict(label="car", track_id="1:3")])
                  for t in (3, 3.5, 5.5, 6, 63.5, 65.5, 66)]
        record = dict(id="v", frames=frames)
        for text, expected in [("从三秒半到五秒半，找出汽车", ["v|1|1:3|5.5", "v|2|1:3|5.5"]),
                               ("一分三秒半到一分五秒半的汽车", ["v|4|1:3|65.5", "v|5|1:3|65.5"])]:
            self.assertEqual([key for _, key in search_video(record, text)[1]], expected)
        with self.assertRaisesRegex(ValueError, "连续时间"):
            search_video(record, "三到五秒和六到八秒的汽车")

    def test_construction(self):
        frames = [dict(time=i, persons=[dict(track_id="1:1", decision=dict(checks={"helmet": value}))])
                  for i, value in enumerate(["unknown", "not_satisfied", "satisfied"])]
        _, choices = search_video(dict(id="v", frames=frames), "找出没有戴安全帽的人")
        self.assertEqual([key for _, key in choices], ["v|1|1:1|2.0"])

    def test_multiple_ppe_conditions_must_hold_on_the_same_person(self):
        def worker(n, helmet, vest):
            return dict(track_id=f"1:{n}", decision=dict(checks=dict(helmet=helmet, vest=vest)))
        yes, no, unsure = "satisfied", "not_satisfied", "unknown"
        record = dict(id="v", scene="construction", frames=[
            dict(time=0, persons=[worker(1, no, yes), worker(2, no, unsure), worker(3, yes, yes)]),
            dict(time=1, persons=[worker(1, yes, yes), worker(2, no, no), worker(3, unsure, yes)])])
        for text in ("只看没戴安全帽但穿了反光背心的工人", "找一下穿着反光马甲、未佩戴安全帽的师傅"):
            summary, choices = search_video(record, text)
            self.assertEqual([key for _, key in choices], ["v|0|1:1|1.0"])
            self.assertIn("安全帽疑似缺失且反光背心符合", summary)
        _, choices = search_video(record, "盯住穿反光背心却没戴安全帽的那位")
        self.assertEqual([key for _, key in choices], ["v|0|1:1", "v|1|1:1"])
        with self.assertRaisesRegex(ValueError, "矛盾"):
            search_video(record, "戴了安全帽又没戴安全帽的人")
        with self.assertRaisesRegex(ValueError, "缺少"):
            search_video(record, "戴安全帽并且穿工作服的工人")
        _, choices = search_video(record, "没戴安全帽或穿反光背心的工人")
        self.assertEqual(len(choices), 6)
        with self.assertRaisesRegex(ValueError, "条件范围"):
            search_video(record, "没戴安全帽或穿反光背心且穿工作服的工人")

    def test_any_missing_equipment_uses_evidence_not_unknown(self):
        import itertools
        states = ("satisfied", "not_satisfied", "unknown")
        people = [dict(track_id=f"1:{i}", decision=dict(checks=dict(helmet=h, vest=v)))
                  for i, (h, v) in enumerate(itertools.product(states, repeat=2), 1)]
        record = dict(id="v", scene="construction", frames=[dict(time=0, persons=people)])
        for connector in ("或", "或者", "或是", "或者是"):
            summary, choices = search_video(record, f"只看没戴安全帽{connector}没穿反光背心的工人")
            self.assertEqual([key for _, key in choices], [f"v|0|1:{i}" for i in (2, 4, 5, 6, 8)])
            self.assertIn("安全帽疑似缺失或反光背心疑似缺失", summary)
            self.assertIn("安全帽疑似缺失、反光背心疑似缺失", choices[2][0])
            self.assertNotIn("安全帽", choices[-1][0])
        self.assertEqual(len(search_video(record, "没戴安全帽并且没穿反光背心的工人")[1]), 1)

    def test_rank_after_or_filter_preserves_selected_id(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        people = [dict(track_id=f"1:{i}", bbox=[i*15, 0, i*15+10, 20],
                       decision=dict(checks=dict(helmet=h, vest=v)))
                  for i, (h, v) in enumerate([("unknown", "unknown"), ("not_satisfied", "unknown"),
                                              ("unknown", "not_satisfied")])]
        record = dict(id="v", scene="construction", frames=[dict(time=0, persons=people),
                      dict(time=1, persons=[dict(p, bbox=[40-i*15, 0, 50-i*15, 20]) for i, p in enumerate(people)])])
        with patch("src.model_providers.get_vlm", return_value=None) as provider:
            _, hits = search_video(record, "跟住最左边那个没戴安全帽或者没穿反光背心的工人",
                                   video=SimpleNamespace(record=record, active=False))
            self.assertEqual([key for _, key in hits], ["v|0|1:1", "v|1|1:1"])
            provider.assert_not_called()

    def test_confirmed_wear_lead_in_requires_unbroken_positive_evidence(self):
        import copy
        frames = [dict(time=i, persons=[dict(
            track_id="1:1", association_reliable=True,
            evidence=dict(helmet_status="present", vest_status="present"),
            decision=dict(checks=dict(helmet="satisfied" if i == 2 else "unknown", vest="satisfied"))
        )]) for i in range(3)]
        record = dict(id="v", frames=frames)
        original = copy.deepcopy(record)
        question = "只看戴安全帽且穿背心的人"
        _, hits = search_video(record, question)
        self.assertEqual(len(hits), 3)
        self.assertIn("穿戴回溯", hits[0][0])
        for strict in ("只看已确认戴安全帽且穿背心的人", question + "，不要回溯"):
            summary, confirmed = search_video(record, strict)
            self.assertEqual([k for _, k in confirmed], ["v|2|1:1"])
            self.assertIn("不回溯", summary)
        self.assertFalse(search_video(record, "穿背心但安全帽看不清的人")[1])
        partial = copy.deepcopy(record)
        partial["frames"][0]["persons"][0]["evidence"].update(
            helmet_reason="geometric_match", regions={"head_reliable": False})
        self.assertEqual([k for _, k in search_video(partial, "安全帽看不清的人")[1]], ["v|0|1:1|1.0"])
        for phrase in ("安全帽待复核", "安全帽状态无法确认"):
            _, unknown = search_video(record, f"穿背心但{phrase}的人")
            self.assertEqual([k for _, k in unknown], ["v|0|1:1|2.0", "v|1|1:1|2.0"])
        with self.assertRaisesRegex(ValueError, "矛盾"):
            search_video(record, "安全帽待核实且没戴安全帽的人")
        self.assertEqual(record, original)
        self.assertFalse(search_video(record, "零到一秒" + question)[1])
        self.assertFalse(search_video(record, "只看没戴安全帽且穿背心的人")[1])
        for update in [dict(association_reliable=False), dict(track_id="2:1"),
                       dict(evidence=dict(vest_status="unknown", helmet_status="present"))]:
            test = copy.deepcopy(record)
            test["frames"][1]["persons"][0].update(update)
            self.assertEqual([key for _, key in search_video(test, question)[1]], ["v|2|1:1"])

    def test_filter_stops_each_track_independently(self):
        frames = [dict(time=i, persons=[
            dict(track_id=track, decision=dict(checks={"helmet": "not_satisfied"}))
            for track in tracks]) for i, tracks in enumerate([
                ["1:1", "1:2"], ["1:1"], [], ["1:1"]])]
        _, choices = search_video(dict(id="v", frames=frames), "没戴安全帽的人")
        self.assertEqual([key for _, key in choices],
                         ["v|0|1:1|2.0", "v|0|1:2|1.0", "v|1|1:1|2.0", "v|3|1:1"])

    def test_sample(self):
        with tempfile.TemporaryDirectory() as root:
            ctrl = Studio(Path(root))
            try:
                ctrl.kind = "video"
                ctrl.selected = "0"
                folder = ctrl.video.directory / "v"
                folder.mkdir()
                Image.new("RGB", (100, 100)).save(folder / "a.png")
                frame = dict(time=1, original="a.png", persons=[dict(bbox=[0, 0, 100, 100])])
                ctrl.video.record = dict(id="v", frames=[frame])
                _, rows, key, _ = load_sample(ctrl)
                collect_sample(ctrl, key, rows)
                collect_sample(ctrl, key, [["安全帽", 0, 0, 50, 50]])
                with zipfile.ZipFile(export_samples(ctrl)) as archive:
                    labels = [n for n in archive.namelist() if n.endswith(".txt") and n.startswith("labels/")]
                    self.assertEqual(len(labels), 1)
                    self.assertEqual(archive.read(labels[0]), b"1 0.25 0.25 0.5 0.5\n")
                with self.assertRaises(ValueError):
                    collect_sample(ctrl, key, [["cat", -1, 0, 5, 5]])
            finally:
                ctrl.close()

class ConversationalSearchTests(unittest.TestCase):
    def test_hand_and_negation_survive_model_omission_or_inversion(self):
        from unittest.mock import patch
        self.plan.update(start=0, end=None, checks={}, follow=False)
        with patch("src.model_providers.get_vlm", return_value=self.model):
            for phrase, wrong in [("没拿手机", "拿手机"), ("左手拿着红色杯子", None),
                                  ("双手抱着纸箱", "手里拿着手机"), ("手里没有握着笔", "握着笔")]:
                self.plan["visual"] = wrong
                self.model.verify.return_value = {1: {"status": "unknown"}}
                _, hits = search_video(self.video.record, f"只看{phrase}的人", video=self.video)
                self.assertFalse(hits)
                self.assertEqual(self.model.verify.call_args.args[2].attributes, [phrase])
            self.video.record["frames"][0]["persons"].append(dict(track_id="1:2", label="cell phone"))
            self.plan.update(target="cell phone", visual=None)
            with self.assertRaisesRegex(ValueError, "手持物品"):
                search_video(self.video.record, "盯住拿手机的人", video=self.video)
            self.plan.update(target="person", checks={"helmet": "not_satisfied"})
            with self.assertRaisesRegex(ValueError, "手持物品"):
                search_video(self.video.record, "帮我找出拿手机的师傅里谁没戴安全帽", video=self.video)

    def test_garment_only_review_cannot_approve_a_hidden_hand(self):
        from unittest.mock import patch
        self.plan.update(start=0, end=None, checks={}, follow=True, visual="穿蓝衣")
        self.model.verify.return_value = {1: {"status": "unknown"}}
        with patch("src.model_providers.get_vlm", return_value=self.model), \
             patch("src.video_language.review_outfit", return_value="match") as review:
            _, hits = search_video(self.video.record, "盯住穿蓝衣但没拿手机的师傅", video=self.video)
        self.assertEqual(self.model.verify.call_args.args[2].attributes, ["穿蓝衣", "没拿手机"])
        review.assert_not_called()
        self.assertFalse(hits)

    def test_follow_again_keeps_selected_run_unless_explicitly_extended(self):
        record = self.video.record
        previous = ("v|1|1:1|2.5", "v|2|1:1|2.5", "v|3|1:1")
        def query(text, index="1"):
            return [key for _, key in search_video(record, text, selected_track="1:1",
                                                   previous=previous, selected_index=index)[1]]
        self.assertEqual(query("继续跟着他"), list(previous[:2]))
        self.assertEqual(query("接着盯住她", "2"), [previous[1]])
        self.assertEqual(query("帮我跟着他到视频结束", "2"), ["v|2|1:1", "v|3|1:1"])
        self.assertEqual(query("从这儿开始，再跟他一秒半"), list(previous[:2]))
        self.assertEqual(query("零到一秒继续跟着他", "2"), ["v|0|1:1|1.0", "v|1|1:1|1.0"])
        with self.assertRaisesRegex(ValueError, "时间范围"):
            query("一到两秒跟他到最后")
        with self.assertRaisesRegex(ValueError, "大于零"):
            query("再跟他零秒")

    def test_scene_group_with_selected_reference_and_locked_crossing(self):
        from src.video_search import format_hits
        from unittest.mock import patch
        self.plan.update(start=0, end=None, checks={}, visual=None,
                         distance=dict(reference="selected", order="远"))
        record = self.video.record
        for frame in record["frames"]:
            frame["persons"].append(dict(track_id="1:2", bbox=[20, 0, 30, 10]))
        with patch("src.model_providers.get_vlm", return_value=self.model):
            _, hits = search_video(record, "这些工人里哪个离他最远，帮我跟住",
                                   video=self.video, selected_track="1:1")
        self.assertEqual([k for _, k in hits], [f"v|{i}|1:2" for i in range(4)])
        scoped = dict(record, prior_limits={(0, "1:1"): 0.75})
        for continuous, suffix in [(False, ""), (True, "|左")]:
            _, hits = format_hits(scoped, [(0, 0, "1:1", "person")], 1,
                                  continuous=continuous, side="左")
            self.assertEqual(hits[0][1], "v|0|1:1|0.75" + suffix)

    def test_group_conditions_keep_source_limits_and_ignore_other_workers(self):
        from unittest.mock import patch
        record = self.video.record
        for i, frame in enumerate(record["frames"]):
            first = frame["persons"][0]
            first["bbox"] = [i*6, 0, i*6+8, 10]
            frame["persons"].append(dict(first, track_id="1:2"))
        previous = tuple(f"v|{i}|1:1|2.5" for i in range(3))
        def query(text, keys=previous):
            return [k for _, k in search_video(record, text, video=self.video, previous=keys)[1]]
        self.assertEqual(query("这些人里，只看没戴安全帽的工人"), ["v|1|1:1|2.0"])
        left = tuple(key + "|左" for key in previous)
        self.assertEqual(query("这些人里，只看没戴安全帽的工人", left), ["v|1|1:1|2.0|左"])
        self.assertEqual(query("他们中，只看在画面中向右移动的人", left), list(left))
        self.plan.update(start=0, end=None, visual=None, checks={}, follow=False)
        with patch("src.model_providers.get_vlm", return_value=self.model):
            with self.assertRaisesRegex(ValueError, "区域相反"):
                query("他们中，只看画面右边的人", left)
        self.plan.update(start=1, end=2, visual="穿蓝色衣服", checks={"helmet": "not_satisfied"}, follow=True)
        self.assertEqual(query("他们中，只看在画面中向右移动的人"), list(previous))
        summary, _ = search_video(record, "他们中，只看在画面中向右移动的人", video=self.video, previous=previous)
        self.assertIn("检索了 3 个关键帧", summary)
        self.assertIn("截止 2.5 秒", summary)
        self.assertFalse(query("他们中，只看在画面中向右移动的人", previous[1:]))
        with patch("src.model_providers.get_vlm", return_value=self.model):
            result = query("刚才那几个人里，一到两秒帮我盯住没戴帽子穿蓝衣服那位")
        self.assertEqual(result, ["v|1|1:1|2.0", "v|2|1:1|2.0"])
        self.model.verify.assert_called_once()
        self.assertEqual(len(record["frames"][1]["persons"]), 2)

    def test_rank_within_previous_matches(self):
        from src.query_plan import TrackSelectionRequired
        record = self.video.record
        for frame, x in zip(record["frames"], (1, 6, 13, 20)):
            frame["persons"] = [dict(track_id=f"1:{i}", bbox=[p, 0, p+4, 10])
                                for i, p in enumerate((0, x, 12), 1)]
        previous = ("v|0|1:3|2.5", "v|1|1:2|2.5", "v|1|1:3|2.5",
                    "v|2|1:2|2.5", "v|2|1:3|2.5")
        def query(text, keys=previous):
            return [key for _, key in search_video(record, text, previous=keys)[1]]
        self.assertEqual(query("刚才那几个人里，只看左边那个"), list(previous[1::2]))
        self.assertEqual(query("他们当中，跟住从左数第二位师傅"), list(previous[2::2]))
        with self.assertRaises(TrackSelectionRequired):
            query("这些人里，跟住最右边的", previous[:2])
        with self.assertRaises(TrackSelectionRequired):
            query("这些人里，只看最左边那个穿蓝衣服的人")
        with self.assertRaises(TrackSelectionRequired):
            query("他们里面，跟住最左侧的", ())

    def test_rank_selects_once_instead_of_switching_at_crossing(self):
        from unittest.mock import patch
        for frame, x in zip(self.video.record["frames"], (1, 6, 13, 20)):
            frame["persons"] = [dict(track_id=f"1:{i}", bbox=[p, 0, p+4, 10])
                                for i, p in enumerate((x, 12, 23-x), 1)]
        def query(text):
            return [key for _, key in search_video(self.video.record, text, video=self.video)[1]]
        with patch("src.model_providers.get_vlm", return_value=None) as provider:
            for text, number in [("帮我跟住画面最左边那个工人", 1), ("盯住从右往左数第二位师傅", 2),
                                 ("跟着最右侧的人", 3)]:
                self.assertEqual(query(text), [f"v|{i}|1:{number}" for i in range(4)])
            self.assertFalse(query("跟住从左数第4个人"))
            with self.assertRaisesRegex(ValueError, "从左往右"):
                query("跟住从左往左数第二个人")
            self.video.record["frames"][2]["persons"][1]["bbox"] = [13, 0, 17, 10]
            with self.assertRaisesRegex(ValueError, "重合"):
                query("两到三秒跟住最右边的工人")
            provider.assert_not_called()

    def test_without_vlm_only_exact_screen_motion_is_accepted(self):
        from unittest.mock import patch
        for frame, x in zip(self.video.record["frames"], (80, 60, 40, 80)):
            frame["persons"][0]["bbox"] = [x, 0, x+10, 10]
        with patch("src.model_providers.get_vlm", return_value=None) as provider:
            def query(text):
                return search_video(self.video.record, text, video=self.video)[1]
            self.assertEqual(len(query("只看在画面中向左移动的工人")), 3)
            self.assertEqual(len(query("跟住所有在画面中向左移动的工人")), 4)
            provider.assert_not_called()
            with self.assertRaisesRegex(ValueError, "取消"):
                query("别跟住在画面中向左移动的工人")
            provider.assert_not_called()
            for text in ("只看在画面中向左移动的蓝衣工人",
                         "只看在画面中向左移动的工人和汽车"):
                with self.assertRaisesRegex(ValueError, "视觉模型"):
                    query(text)

    def test_screen_segment_trims_reversal_but_follow_keeps_tracking(self):
        import json
        from unittest.mock import patch
        self.video.directory = Path(self.video.frame_path.return_value).parent
        folder = self.video.directory / "v"
        folder.mkdir()
        (folder / "source.mp4").touch()
        self.video.record["source_sha256"] = "example"
        for frame, x in zip(self.video.record["frames"], (80, 60, 40, 80)):
            frame["persons"][0]["bbox"] = [x, 0, x+10, 10]
        rows = [[i/10, {"1:1": [x, 0, x+.1, .2]}]
                for i, x in enumerate([.4, .38, .42, .36, .37, .4], 20)]
        self.plan.update(start=0, end=None, checks={}, visual=None, follow=False)
        def query(verb):
            (folder / "tracks.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows))
            with patch("src.model_providers.get_vlm", return_value=self.model):
                return [key for _, key in search_video(
                    self.video.record, verb+"在画面中向左移动的工人", video=self.video)[1]]
        self.assertEqual(query("只看"), [f"v|{i}|1:1|2.4" for i in range(3)])
        self.assertEqual(query("跟住"), [f"v|{i}|1:1" for i in range(4)])
        rows[3][1] = {}
        self.assertEqual(query("只看"), [f"v|{i}|1:1|2.3" for i in range(3)])

    def test_model_duplicate_fields_do_not_trigger_visual_checks_or_reuse_selected(self):
        from src.video_language import compile_request
        self.plan.update(checks={}, track="selected", start=0, end=None)
        for query, visual in [("盯住向左移动的工人", "盯住"), ("跟住往右走的师傅", "师傅"),
                              ("跟住先往左走然后掉头往右走的工人", "工人")]:
            self.plan.update(visual=visual)
            plan = compile_request(self.model, query, self.video.record, "1:9")
            self.assertIsNone(plan["visual"])
            self.assertIsNone(plan["track"])
        self.plan.update(visual="起初朝右，后来折回来", motion="右左")
        plan = compile_request(self.model, "找出起初朝右，后来折回来的工人", self.video.record, None)
        self.assertIsNone(plan["visual"])
        del self.plan["motion"]
        self.plan.update(visual="戴安全帽", change=dict(item="helmet", after="satisfied"))
        plan = compile_request(self.model, "跟住后来戴上安全帽的那个师傅", self.video.record, "1:9")
        self.assertIsNone(plan["track"])
        self.assertIsNone(plan["visual"])
        self.plan.update(visual="戴黄色安全帽")
        plan = compile_request(self.model, "刚才那个人后来戴上黄色安全帽", self.video.record, "1:9")
        self.assertEqual(plan["track"], "1:9")
        self.assertEqual(plan["visual"].attributes, ["戴黄色安全帽"])

    def test_proximity_requires_same_reference_and_subject(self):
        from unittest.mock import patch
        frames = [dict(time=i, objects=[
            dict(track_id="1:1", label="person", bbox=[x, 0, x+10, 40]),
            dict(track_id="1:2", label="excavator", bbox=[80, 0, 120, 60])])
            for i, x in enumerate([10, 30, 60, 60, 40, 10, 10])]
        self.video.record.update(scene="general", frames=frames)
        self.plan.update(start=0, end=None, checks={}, visual=None, follow=False)
        def query(question="找出靠近挖掘机后又离开的工人"):
            with patch("src.model_providers.get_vlm", return_value=self.model):
                return search_video(self.video.record, question, video=self.video)
        summary, hits = query()
        self.assertEqual(self.model.generate.call_args.args[1]["question"], "找出工人")
        self.assertIn("靠近再远离", summary)
        self.assertEqual([key for _, key in hits], [f"v|{i}|1:1|6.0" for i in range(6)])
        self.assertEqual(len(query("跟住走近挖掘机又走开的师傅")[1]), 7)
        for obj in frames[3]["objects"]:
            old = obj["track_id"]
            obj["track_id"] = "1:3"
            self.assertFalse(query()[1])
            obj["track_id"] = old
            obj["pending_confirmation"] = True
            self.assertFalse(query()[1])
            obj["pending_confirmation"] = False
        self.plan["start"] = 1
        self.assertFalse(query()[1])
        self.plan["start"] = 0
        self.plan["proximity"] = dict(reference="excavator", sequence="远近")
        with self.assertRaisesRegex(ValueError, "顺序"):
            query("找出靠近挖掘机后又拉开距离的工人")
        del self.plan["proximity"]
        for frame, scale in zip(frames, [3, 2, 1, 1, 2, 3, 3]):
            for obj, box in zip(frame["objects"], ([10, 0, 20, 40], [40, 0, 60, 40])):
                obj["bbox"] = [v*scale for v in box]
        self.assertFalse(query()[1])
        for frame in frames:
            frame["objects"].pop()
        with self.assertRaisesRegex(ValueError, "参照物轨迹"):
            query()

    def test_equipment_transition_is_not_static_absence(self):
        from unittest.mock import patch
        frames = self.video.record["frames"]
        self.plan.update(start=0, end=None, checks={}, visual=None, follow=False,
                         change=dict(item="helmet", after="not_satisfied"))
        question = "帮我找一下中途摘掉安全帽的工人"
        def query():
            with patch("src.model_providers.get_vlm", return_value=self.model):
                return search_video(self.video.record, question, video=self.video)
        for i, frame in enumerate(frames):
            frame["persons"][0]["decision"]["checks"]["helmet"] = "satisfied" if i < 2 else "not_satisfied"
        summary, hits = query()
        self.assertIn("安全帽从有到无", summary)
        self.assertEqual(len(hits), 2)
        self.assertTrue(hits[0][1].startswith("v|2|1:1"))
        self.assertIn("change", self.model.generate.call_args.args[0])
        person = frames[1]["persons"][0]
        person["track_id"] = "1:2"
        self.assertFalse(query()[1])
        person["track_id"] = "1:1"
        for state in ("unknown", "not_satisfied"):
            person["decision"]["checks"]["helmet"] = state
            self.assertFalse(query()[1])
        self.plan["change"]["after"] = "satisfied"
        with self.assertRaisesRegex(ValueError, "方向"):
            query()

    def test_screen_turn_between_sparse_observations(self):
        import json
        from src.video_language import screen_turns
        frames = [dict(time=i) for i in range(3)]
        with tempfile.TemporaryDirectory() as folder:
            timeline = Path(folder) / "tracks.jsonl"
            def query(missing=(), switch=False):
                rows = []
                for i in range(41):
                    left = .5 - abs(16-i)*.01
                    track = "1:2" if switch and i >= 16 else "1:1"
                    boxes = {} if i in missing else {track:[left, .2, left+.2, .7]}
                    rows.append(json.dumps([i/20, boxes]))
                timeline.write_text("\n".join(rows), encoding="utf8")
                return screen_turns(frames, timeline, 1000, "右左", 0, 2)
            self.assertIn((1, "1:1"), query([16, 17]))
            self.assertFalse(query(range(13, 21)))
            self.assertFalse(query(switch=True))

    def test_fast_pan_recovers_translation_from_source(self):
        import cv2
        import numpy as np
        from src.video_language import background_offsets
        texture = np.random.default_rng(621).integers(0, 256, (240, 500), dtype=np.uint8)
        texture = cv2.GaussianBlur(texture, (7, 7), 1.5)
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            source = folder / "pan.avi"
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
            try:
                for i in range(11):
                    view = texture[:, i*10:i*10+320]
                    writer.write(cv2.cvtColor(view, cv2.COLOR_GRAY2BGR))
                    if i in (0, 10):
                        Image.fromarray(view).save(folder / f"{i}.png")
            finally:
                writer.release()
            frames = [dict(time=0), dict(time=1)]
            def path(i):
                return folder / f"{10*i}.png"
            fit = background_offsets(frames, path, 0, 1, source)
            self.assertAlmostEqual(fit[1][2], -100, delta=1)

    def test_camera_pan_and_unobservable_background(self):
        import numpy as np
        from src.video_language import background_offsets, moving_tracks
        texture = np.random.default_rng(7).integers(0, 256, (180, 340), dtype=np.uint8)
        frames = []
        with tempfile.TemporaryDirectory() as directory:
            def path(i):
                return Path(directory) / f"{i}.png"
            for i in range(3):
                x = 20 - i*8
                Image.fromarray(texture[:, x:x+320]).save(path(i))
                frames.append(dict(time=i, persons=[
                    dict(track_id="still", bbox=[50+8*i, 10, 80+8*i, 60]),
                    dict(track_id="walking", bbox=[200+2*i, 90, 230+2*i, 150])]))
            offsets = background_offsets(frames, path, 0, None)
            self.assertEqual(set(offsets), {1, 2})
            self.assertFalse(moving_tracks(frames, "右", 0, None, offsets))
            self.assertEqual(moving_tracks(frames, "左", 0, None, offsets),
                             {(i, "walking") for i in range(3)})
            Image.new("L", (320, 180)).save(path(1))
            offsets = background_offsets(frames, path, 0, None)
            self.assertFalse(moving_tracks(frames, "右", 0, None, offsets))

    def test_motion_is_directional_and_never_bridges_gaps(self):
        from src.video_language import moving_tracks
        frames = [dict(time=i, persons=[
            dict(track_id='1:1', bbox=[x, 0, x+20, 20]),
            dict(track_id='1:2', bbox=[60-x, 0, 80-x, 20])])
            for i, x in enumerate([2, 8, 14, 14, 15, 14])]
        self.assertEqual(moving_tracks(frames, '右', 0, None), {(i,'1:1') for i in range(3)})
        self.assertEqual(moving_tracks(frames, '左', 0, None), {(i,'1:2') for i in range(3)})
        self.assertFalse(moving_tracks(frames, '右', 1, None))
        frames[1]['persons'][0]['pending_confirmation'] = True
        frames[1]['persons'][1]['track_id'] = '2:2'
        for direction in '左右':
            self.assertFalse(moving_tracks(frames, direction, 0, None))

    def test_model_distance_order_binds_reference_but_never_selects_it(self):
        from unittest.mock import patch
        self.plan.update(start=0, end=None, checks={}, follow=False, visual=None,
                         distance=dict(reference="selected", order="近"))
        for i, frame in enumerate(self.video.record["frames"]):
            for n, x in enumerate(([15, 50] if i == 0 else [50, 15]), 2):
                frame["persons"].append(dict(track_id=f"1:{n}", bbox=[x, 0, x+9, 10]))
        def query(text):
            return [key.split("|")[2] for _, key in search_video(
                self.video.record, text, selected_track="1:1", video=self.video)[1]]
        with patch("src.model_providers.get_vlm", return_value=self.model):
            self.assertEqual(query("他附近谁离得最近？"), ["1:2", "1:3", "1:3", "1:3"])
            self.assertEqual(query("谁跟他挨得最近就一直跟着谁"), ["1:2"]*4)
            self.assertEqual(query("谁离他最近就跟上去"), ["1:2"]*4)
            self.plan["follow"] = True
            self.assertEqual(query("每一帧看看谁跟他挨得最近"), ["1:2", "1:3", "1:3", "1:3"])
            self.assertEqual(query("哪个工人离轨迹1:2最近，跟住他"), ["1:1"]*4)
            self.assertIn("distance", self.model.generate.call_args.args[0])
            with self.assertRaisesRegex(ValueError, "排序"):
                query("这群人里谁离他最远")
            self.plan["track"] = "selected"
            with self.assertRaisesRegex(ValueError, "参照"):
                query("他附近谁离得最近")

    def test_construction_outfit_and_equipment_are_bound_before_visual_review(self):
        from unittest.mock import patch
        for frame in self.video.record["frames"]:
            checks = frame["persons"][0]["decision"]["checks"]
            checks["vest"] = "satisfied"
            frame["persons"].append(dict(track_id="1:2", bbox=[12, 0, 20, 10],
                decision={"checks": {"helmet": "not_satisfied", "vest": "unknown"}}))
        with patch("src.model_providers.get_vlm", return_value=self.model):
            def query(text):
                return search_video(self.video.record, text, video=self.video)
            for text in ("只看穿蓝衣、没戴安全帽但穿了反光背心的人",
                         "只看没戴安全帽且穿反光背心又穿蓝衣的师傅",
                         "只看穿反光背心穿蓝衣没戴安全帽的工人"):
                summary, choices = query(text)
                self.assertEqual([key for _, key in choices], ["v|1|1:1|2.0"])
                self.assertIn("穿蓝衣", summary)
                _, candidates, visual = self.model.verify.call_args.args
                self.assertEqual(visual.attributes, ["穿蓝衣"])
                self.assertEqual([obj["track_id"] for obj in candidates], ["1:1"])
            self.model.verify.return_value = {1: {"status": "no_match"}}
            self.assertFalse(query("只看穿蓝衣没戴安全帽的人")[1])
            with self.assertRaisesRegex(ValueError, "分开"):
                query("穿蓝衣或者没戴安全帽的人")
            self.model.generate.assert_not_called()

    def test_model_cannot_drop_or_invert_equipment_inside_free_speech(self):
        from unittest.mock import patch
        with patch("src.model_providers.get_vlm", return_value=self.model):
            question = "帮我瞧瞧拿手机的师傅里谁没戴安全帽"
            for checks in ({}, {"helmet": "satisfied"}, {"helmet": "unknown"}):
                self.plan["checks"] = checks
                with self.assertRaisesRegex(ValueError, "没戴安全帽"):
                    search_video(self.video.record, question, video=self.video)
            self.model.verify.assert_not_called()

    def test_candidate_pool_outfit_is_verified_even_when_model_omits_it(self):
        from unittest.mock import patch
        self.plan.update(start=0, end=None, checks={}, follow=True, visual=None,
                         distance=dict(reference="selected", order="远"))
        for frame in self.video.record["frames"]:
            frame["persons"].extend([dict(track_id="1:2", bbox=[12, 0, 21, 10]),
                                     dict(track_id="1:3", bbox=[30, 0, 39, 10])])
        self.model.verify.return_value = {1: {"status": "match"}, 2: {"status": "no_match"}}
        with patch("src.model_providers.get_vlm", return_value=self.model):
            for outfit, extra in [("穿蓝衣", None), ("没穿黑西装", "拿着手机")]:
                self.plan["visual"] = extra
                question = f"{outfit}的师傅里，哪个{(extra + '的') if extra else ''}离他最远，跟住"
                summary, hits = search_video(self.video.record, question,
                                             selected_track="1:1", video=self.video)
                self.assertNotIn(outfit, self.model.generate.call_args.args[1]["question"])
                self.assertEqual(self.model.verify.call_args.args[2].attributes,
                                 [outfit, extra] if extra else [outfit])
                self.assertIn(outfit, summary)
                self.assertEqual([key for _, key in hits], [f"v|{i}|1:2" for i in range(4)])

    def test_relative_side_filters_before_visual_verification_in_both_word_orders(self):
        from unittest.mock import patch
        self.plan.update(start=0, end=None, checks={}, follow=False, visual=None)
        for frame in self.video.record["frames"]:
            frame["persons"].extend([dict(track_id="1:2", bbox=[11, 0, 16, 10]),
                                     dict(track_id="1:3", bbox=[18, 0, 28, 10])])
        with patch("src.model_providers.get_vlm", return_value=self.model):
            for text in ("只看他右边穿蓝衣的人", "穿蓝衣的人里，在他右边的是谁？",
                         "穿蓝衣的人当中谁站在他右侧"):
                summary, hits = search_video(self.video.record, text, video=self.video, selected_track="1:2")
                self.assertEqual(self.model.generate.call_args.args[1]["question"], "只看穿蓝衣的人")
                _, candidates, plan = self.model.verify.call_args.args
                self.assertEqual(plan.attributes, ["穿蓝衣"])
                self.assertEqual([c["track_id"] for c in candidates], ["1:3"])
                self.assertIn("右侧", summary)
                self.assertEqual([key.split("|")[2] for _, key in hits], ["1:3"] * 4)

    def test_distance_orders_verified_candidates_without_reference(self):
        from unittest.mock import patch
        self.plan.update(start=0, end=None, checks={}, follow=False)
        for frame in self.video.record["frames"]:
            for n, x in enumerate([12, 30, 60], 2):
                frame["persons"].append(dict(track_id=f"1:{n}", bbox=[x, 0, x+9, 10]))
        self.model.verify.return_value = {1: {"status": "no_match"}, 2: {"status": "match"},
                                          3: {"status": "match"}}
        def query():
            return search_video(self.video.record, "帮我跟住离他最近的穿蓝色衣服的工人",
                                selected_track="1:1", video=self.video)[1]
        with patch("src.model_providers.get_vlm", return_value=self.model):
            self.assertEqual([k for _, k in query()], [f"v|{i}|1:3" for i in range(4)])
            self.assertEqual(self.model.verify.call_count, 1)
            self.model.verify.return_value[1]["status"] = "unknown"
            with self.assertRaisesRegex(ValueError, "排序"):
                query()

    def test_motion_segment_stops_at_turn_even_when_model_requests_follow(self):
        from unittest.mock import patch
        for frame, x in zip(self.video.record["frames"], [0, 10, 20, 10]):
            frame["persons"][0]["bbox"] = [x, 0, x+10, 10]
        self.plan.update(start=0, end=None, checks={}, visual=None, follow=True, track=None)
        with patch("src.model_providers.get_vlm", return_value=self.model):
            summary, hits = search_video(self.video.record, "只跟踪工人往右走的那段", video=self.video)
        self.assertIn("仅显示匹配时段", summary)
        self.assertEqual(len(hits), 3)

    def test_spoken_clothing_survives_omission_or_wrong_model_attribute(self):
        from unittest.mock import patch
        for i, frame in enumerate(self.video.record["frames"]):
            frame["persons"][0]["bbox"] = [15-3*i, 0, 25-3*i, 10]
        self.plan.update(start=0, end=None, checks={}, follow=False, track=None)
        with patch("src.model_providers.get_vlm", return_value=self.model):
            for phrase, generated in [("穿背带裤", None), ("没穿黑色上衣", "穿黑色上衣")]:
                self.plan["visual"] = generated
                text = f"第零秒到两秒半，帮我跟住在画面中向左移动的那个{phrase}的师傅"
                _, hits = search_video(self.video.record, text, video=self.video)
                self.assertEqual(self.model.verify.call_args.args[2].attributes[0], phrase)
                self.assertEqual([key for _, key in hits], [f"v|{i}|1:1|2.5" for i in range(3)])

    def test_motion_filter_preserves_clothing_and_follow(self):
        from unittest.mock import patch
        for i, frame in enumerate(self.video.record['frames']):
            frame['persons'][0]['bbox'] = [3*i, 0, 10+3*i, 10]
        self.plan.update(start=0, end=None, checks={}, follow=False)
        with patch('src.model_providers.get_vlm', return_value=self.model):
            summary, hits = search_video(self.video.record, "盯住正在往右走的蓝衣服工人", video=self.video)
            self.assertIn("向右移动", summary)
            self.assertEqual(len(hits), 4)
            self.model.verify.assert_called_once()
            self.assertEqual(self.model.generate.call_args.args[1]["question"], "盯住蓝衣服工人")
            self.plan.update(track="selected", visual=None)
            _, hits = search_video(self.video.record, "跟住往右走的那个师傅", video=self.video, selected_track="1:2")
            self.assertEqual(hits[0][1], "v|0|1:1")
            self.assertEqual(self.model.generate.call_args.args[1]["question"], "跟住师傅")
            with self.assertRaisesRegex(ValueError, "方向"):
                search_video(self.video.record, "往右走或者往左走的人", video=self.video)

    def test_motion_with_explicit_ppe_overrides_dropped_and_reversed_checks(self):
        from unittest.mock import patch
        self.plan.update(start=0, end=None, checks={"helmet": "satisfied"}, visual=None)
        for i, frame in enumerate(self.video.record["frames"]):
            frame["persons"] = [
                dict(track_id=f"1:{n}", bbox=[3*i, 0, 10+3*i, 10],
                     decision=dict(checks=dict(helmet=helmet, vest=vest)))
                for n, (helmet, vest) in enumerate([("not_satisfied", "satisfied"),
                                                    ("satisfied", "satisfied"),
                                                    ("not_satisfied", "unknown")], 1)]
        with patch("src.model_providers.get_vlm", return_value=self.model):
            _, hits = search_video(self.video.record, "跟住往右走的没戴安全帽但穿着反光背心的师傅", video=self.video)
            self.assertEqual([key for _, key in hits], [f"v|{i}|1:1" for i in range(4)])
            self.model.verify.assert_not_called()

    def test_turn_requires_one_continuous_track_and_order(self):
        from unittest.mock import patch
        from src.video_language import moving_tracks
        frames = [dict(time=i, persons=[dict(track_id="1:1", bbox=[x, 0, x+20, 40])])
                  for i, x in enumerate([30, 20, 10, 10, 20, 30, 40])]
        self.video.record["frames"] = frames
        self.plan.update(start=0, end=None, checks={}, visual=None, follow=False)
        with patch("src.model_providers.get_vlm", return_value=self.model):
            summary, hits = search_video(self.video.record, "找出先往左走，然后掉头往右走的工人", video=self.video)
            self.assertEqual(len(hits), 7)
            self.assertIn("向左移动再向右移动", summary)
            self.assertEqual(self.model.generate.call_args.args[1]["question"], "找出工人")
        self.assertFalse(moving_tracks(frames, "右左", 0, None))
        self.assertFalse(moving_tracks(frames, "左右", 0, 4))
        self.assertFalse(moving_tracks(frames, "左右", 0, None, {i:(1,0,0) for i in (1,2,4,5,6)}))
        frames[3]["persons"][0]["track_id"] = "2:1"
        self.assertFalse(moving_tracks(frames, "左右", 0, None))

    def test_model_motion_compiles_into_evidence_not_single_frame_visual(self):
        from unittest.mock import patch
        self.plan.update(start=0, end=None, checks={}, visual=None, follow=False, motion="右左")
        self.video.record["frames"] = [dict(time=i, persons=[
            dict(track_id="1:1", bbox=[x, 0, x+20, 40]),
            dict(track_id="1:2", bbox=[90-x, 0, 110-x, 40])])
            for i, x in enumerate([10, 25, 40, 25, 10])]
        question = "帮我找出起初朝右，后来折回来的工人"
        with patch("src.model_providers.get_vlm", return_value=self.model):
            _, hits = search_video(self.video.record, question, video=self.video)
            self.assertEqual([key for _, key in hits], [f"v|{i}|1:1" for i in range(5)])
            self.model.verify.assert_not_called()
            for bad in ("左右", "右", None, ["右", "左"], "右左右"):
                self.plan["motion"] = bad
                with self.assertRaisesRegex(ValueError, "方向"):
                    search_video(self.video.record, question, video=self.video)

    def setUp(self):
        from unittest.mock import Mock
        self.model = Mock()
        self.plan = dict(target='person', track=None, start=1, end=2,
                         checks={'helmet': 'not_satisfied'}, visual='穿蓝色衣服', follow=True)
        self.model.generate.side_effect = lambda *_: self.plan.copy()
        self.model.verify.return_value = {1: {'status': 'match'}}
        self.video = Mock(active=False)
        frames = []
        for time in range(4):
            people = [dict(track_id='1:1', bbox=[1, 1, 10, 10],
                           decision={'checks': {'helmet': 'not_satisfied' if time == 1 else 'unknown'}})]
            frames.append(dict(time=time, persons=people))
        self.video.record = dict(id='v', frames=frames)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        image = Path(folder.name) / 'original.png'
        Image.new('RGB', (32, 32)).save(image)
        self.video.frame_path.return_value = str(image)

    def search(self, action="盯住"):
        from unittest.mock import patch
        with patch('src.model_providers.get_vlm', return_value=self.model):
            return search_video(self.video.record, f'一到两秒帮我{action}没戴帽子穿蓝衣服那位',
                                video=self.video)

    def test_lock_and_filter_differ(self):
        _, choices = self.search()
        self.assertEqual([key for _, key in choices], ['v|1|1:1|2.0', 'v|2|1:1|2.0'])
        self.model.verify.assert_called_once()
        self.plan['follow'] = False
        self.assertEqual(len(self.search("逐帧筛选")[1]), 1)
        self.model.verify.return_value = {1: {'status': 'unknown'}}
        self.assertFalse(self.search()[1])

    def test_follow_all_visual_matches_rechecks_only_unconfirmed_people(self):
        from unittest.mock import patch
        for frame in self.video.record["frames"]:
            first = frame["persons"][0]
            frame["persons"].extend([dict(first, track_id="1:2"), dict(first, track_id="1:3")])
        self.plan.update(checks={}, follow=False)
        self.model.verify.side_effect = [
            {1: {"status":"match"}, 2: {"status":"match"}, 3: {"status":"unknown"}},
            {1: {"status":"match"}}]
        with patch("src.model_providers.get_vlm", return_value=self.model):
            _, hits = search_video(self.video.record, "帮我跟住所有穿蓝衣服的工人", video=self.video)
        self.assertEqual([key for _, key in hits], [
            "v|1|1:1|2.0", "v|1|1:2|2.0", "v|2|1:1|2.0", "v|2|1:2|2.0", "v|2|1:3|2.0"])
        self.assertEqual([obj["track_id"] for obj in self.model.verify.call_args.args[1]], ["1:3"])

    def test_outfit_requires_current_evidence_and_continuous_identity(self):
        self.model.verify.return_value = {1: {"status": "unknown"}}
        proof = dict(status="match", visible_now=True, same_outfit=True)
        self.model.generate.side_effect = [self.plan.copy(), proof]
        summary, hits = self.search()
        self.assertIn("相邻帧", summary)
        self.assertEqual([key for _, key in hits], ["v|1|1:1|2.0", "v|2|1:1|2.0"])
        self.assertEqual(len(self.model.generate.call_args.args[2]), 2)
        for field in ("visible_now", "same_outfit"):
            self.model.generate.side_effect = [self.plan.copy(), {**proof, field: False}]
            self.assertFalse(self.search()[1])
        second = self.video.record["frames"][2]
        person = second["persons"][0]
        for changes in (dict(track_id="2:1"), dict(bbox=[15, 15, 25, 25]), dict(pending_confirmation=True)):
            second["persons"] = [{**person, **changes}]
            self.model.generate.side_effect = [self.plan.copy()]
            self.assertFalse(self.search()[1])
        second["persons"] = [person]
        second["time"] = 2.1  # Outside the spoken interval, still within 1.25 s of frame 1.
        self.model.generate.side_effect = [self.plan.copy()]
        self.assertFalse(self.search()[1])

    def test_track_level_outfit_evidence_does_not_transfer_to_rivals(self):
        from unittest.mock import patch
        self.plan.update(checks={})
        first, second = self.video.record["frames"][1:3]
        for frame in (first, second):
            frame["persons"].append(dict(track_id="1:2", bbox=[15, 1, 25, 10]))

        def query(*pairs, phrase="穿蓝色衣服"):
            self.plan.update(visual=phrase)
            self.model.verify.side_effect = [
                {i: {"status": status} for i, status in enumerate(pair, 1)} for pair in pairs]
            with patch("src.model_providers.get_vlm", return_value=self.model):
                return search_video(self.video.record, f"跟住{phrase}的工人", video=self.video)

        sole = ("match", "unknown")
        summary, hits = query(sole, sole)
        self.assertIn("连续两帧", summary)
        self.assertEqual([k for _, k in hits], ["v|1|1:1|2.0", "v|2|1:1|2.0"])
        for rival in (("match", "match"), ("unknown", "match")):
            with self.assertRaisesRegex(ValueError, "唯一"):
                query(sole, rival)
        clear = ("match", "no_match")
        summary, hits = query(("unknown", "no_match"), clear)
        self.assertIn("首个回放关键帧 1.00 秒", summary)
        self.assertIn("衣着于 2.00 秒确认", summary)
        self.assertIn("轨迹回溯", hits[0][0])
        self.assertEqual(len(hits), 2)
        rejected = ("no_match", "no_match")
        self.assertEqual(len(query(rejected, clear, ("no_match",))[1]), 1)
        self.assertEqual(len(query(rejected, clear, ("unknown",))[1]), 2)
        self.assertEqual(len(query(("unknown", "no_match"), clear, phrase="没穿蓝色衣服")[1]), 1)
        second["persons"][0]["bbox"] = [20, 20, 30, 30]
        with self.assertRaisesRegex(ValueError, "唯一"):
            query(sole, sole)

    def test_wait_for_visual_disambiguation_without_switching(self):
        first, second = self.video.record["frames"][1:3]
        person = first["persons"][0]
        first["persons"].append(dict(person, track_id="1:2"))
        second["persons"] = list(first["persons"])
        for status in ("unknown", "match"):
            self.model.verify.side_effect = [
                {1: {"status": status}, 2: {"status": "match"}},
                {1: {"status": "no_match"}, 2: {"status": "match"}}]
            self.assertEqual([key for _, key in self.search()[1]], ["v|2|1:2|2.0"])
        second["persons"] = [person]
        self.model.verify.side_effect = None
        with self.assertRaisesRegex(ValueError, "唯一"):
            self.search()

    def test_reject_ambiguity_and_invalid_plans(self):
        frame = self.video.record['frames'][1]
        frame['persons'].append(dict(frame['persons'][0], track_id='1:2'))
        self.model.verify.return_value = {1: {'status': 'match'}, 2: {'status': 'match'}}
        with self.assertRaisesRegex(ValueError, '唯一'):
            self.search()
        self.plan['end'] = -1
        with self.assertRaisesRegex(ValueError, '时间'):
            self.search()

    def test_side_filter_and_identity_after_crossing(self):
        from unittest.mock import patch
        for i, frame in enumerate(self.video.record['frames']):
            left, right = [1, 1, 10, 10], [20, 1, 30, 10]
            frame['persons'] = [dict(track_id='1:1', bbox=left if i == 1 else right),
                                dict(track_id='1:2', bbox=right if i == 1 else left)]
        self.plan.update(checks={}, visual='左边穿黑西装', follow=False)
        with patch('src.model_providers.get_vlm', return_value=self.model):
            def query(text):
                return [key for _, key in search_video(self.video.record, text, video=self.video)[1]]
            self.assertEqual(query('盯住左边穿黑西装的人'), ['v|1|1:1|2.0', 'v|2|1:1|2.0'])
            self.assertEqual(self.model.verify.call_args.args[-1].attributes, ['穿黑西装'])
            self.plan.update(visual='画面左边那个人', follow=True)
            self.assertEqual(query('每一帧只看画面左边的人'), ['v|1|1:1|2.0|左', 'v|2|1:2|2.0|左'])
            self.model.verify.assert_called_once()
