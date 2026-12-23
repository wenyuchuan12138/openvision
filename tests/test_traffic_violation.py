"""Comprehensive unit tests for two-stage Motion-State Token -> Chinese Traffic Rules & multi-video upload."""
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.recognition_api import RecognitionAPI
from src.scenes import BUILTIN_SCENES
from src.studio import Studio
from src.traffic_motion import (
    TOKEN_MOVING,
    TOKEN_STATIC,
    TOKEN_UNCERTAIN,
    estimate_image_motion_token,
    estimate_video_motion_token,
)
from src.traffic_violation import (
    TrafficVideoViolationTracker,
    analyze_traffic_violations,
    build_traffic_summary,
    classify_traffic_light_color,
    detect_solid_yellow_lines,
    draw_traffic_detections,
    normalize_traffic_label,
)


def _det(label, bbox, score=0.88):
    return {"label": label, "bbox": list(bbox), "score": score}


class TrafficViolationTests(unittest.TestCase):
    def test_traffic_scene_is_first_class_builtin(self):
        keys = [s.key for s in BUILTIN_SCENES]
        self.assertIn("general", keys)
        self.assertIn("construction", keys)
        self.assertIn("traffic", keys)

    def test_label_normalization(self):
        self.assertEqual(normalize_traffic_label("SUV"), "car")
        self.assertEqual(normalize_traffic_label("zebra crossing"), "crosswalk")
        self.assertEqual(normalize_traffic_label("scooter"), "motorcycle")
        self.assertEqual(normalize_traffic_label("pavement"), "sidewalk")

    def test_motion_token_gating_prevents_false_parking_and_false_driving_citations(self):
        img = Image.new("RGB", (1000, 600), (60, 60, 60))
        arr = np.asarray(img).copy()
        arr[55:85, 490:510] = [245, 25, 25]  # Bright red traffic light
        img = Image.fromarray(arr)
        self.assertEqual(classify_traffic_light_color(img, [480, 40, 520, 120]), "red")

        # 1. Moving car passing a no-parking sign & fire hydrant MUST NOT be flagged for illegal parking
        passing_dets = [
            _det("car", [660, 310, 840, 460]),
            _det("no parking sign", [850, 220, 895, 300]),
            _det("fire hydrant", [860, 390, 890, 460]),
        ]
        rep_moving = analyze_traffic_violations(
            img, passing_dets, yellow_lines=[], motion_overrides={1: TOKEN_MOVING}
        )
        self.assertEqual(rep_moving["violation_count"], 0)
        self.assertEqual(rep_moving["vehicle_results"][0]["motion_token"], TOKEN_MOVING)
        self.assertEqual(rep_moving["vehicle_results"][0]["status"], "compliant")

        # 2. Same car when <STATE_STATIC> IS flagged with official Chinese traffic law citations
        rep_static = analyze_traffic_violations(
            img, passing_dets, yellow_lines=[], motion_overrides={1: TOKEN_STATIC}
        )
        self.assertEqual(rep_static["violation_count"], 1)
        v_static = rep_static["vehicle_results"][0]
        self.assertEqual(v_static["motion_token"], TOKEN_STATIC)
        codes = {x["code"] for x in v_static["violations"]}
        self.assertIn("no_parking_zone", codes)
        self.assertIn("fire_hydrant_blocking", codes)
        self.assertIn("《道路交通安全法实施条例》第63条", v_static["reason_summary"])

        # 3. Uncertain motion state downgrades candidate violations to 'uncertain' (待复核)
        rep_unc = analyze_traffic_violations(
            img, passing_dets, yellow_lines=[], motion_overrides={1: TOKEN_UNCERTAIN}
        )
        self.assertEqual(rep_unc["violation_count"], 0)
        self.assertEqual(rep_unc["uncertain_count"], 1)
        self.assertEqual(rep_unc["vehicle_results"][0]["status"], "uncertain")

        # 4. Dynamic red-light + pedestrian conflict triggers only when <STATE_MOVING>, never when <STATE_STATIC>
        inter_dets = [
            _det("car", [300, 320, 500, 470]),
            _det("crosswalk", [260, 410, 620, 500]),
            _det("traffic light", [480, 40, 520, 120]),
            _det("person", [520, 350, 560, 465]),
        ]
        rep_red_moving = analyze_traffic_violations(
            img, inter_dets, yellow_lines=[], motion_overrides={1: TOKEN_MOVING}
        )
        dyn_codes = {x["code"] for x in rep_red_moving["vehicle_results"][0]["violations"]}
        self.assertIn("red_light_running", dyn_codes)
        self.assertIn("pedestrian_conflict", dyn_codes)
        self.assertNotIn("crosswalk_blocking", dyn_codes)  # static parking rule excluded while moving
        self.assertIn("一次记6分", rep_red_moving["vehicle_results"][0]["reason_summary"])

    def test_automatic_image_motion_token_for_parked_sidewalk_vs_unmanned_vs_manned_motorcycle(self):
        img = Image.new("RGB", (1000, 600), (80, 80, 80))
        # Unmanned motorcycle -> <STATE_STATIC>; manned motorcycle -> <STATE_MOVING>
        tok_empty = estimate_image_motion_token(img, [100, 350, 200, 460], "motorcycle", [], has_rider=False)
        self.assertEqual(tok_empty.token, TOKEN_STATIC)

        tok_rider = estimate_image_motion_token(img, [100, 350, 200, 460], "motorcycle", [], has_rider=True)
        self.assertEqual(tok_rider.token, TOKEN_MOVING)

        # Car on sidewalk -> <STATE_STATIC> -> sidewalk_parking violation with Art. 56
        sw_dets = [_det("van", [660, 310, 840, 460]), _det("sidewalk", [620, 410, 960, 540])]
        rep = analyze_traffic_violations(img, sw_dets, yellow_lines=[])
        self.assertEqual(rep["violation_count"], 1)
        self.assertEqual(rep["vehicle_results"][0]["motion_token"], TOKEN_STATIC)
        self.assertIn("《道路交通安全法》第56条", rep["vehicle_results"][0]["reason_summary"])

    def test_solid_yellow_line_detection_and_straddling_requires_moving_token(self):
        arr = np.full((480, 640, 3), 50, dtype=np.uint8)
        cv2.line(arr, (320, 210), (320, 460), (245, 215, 25), thickness=8)
        img = Image.fromarray(arr)
        lines = detect_solid_yellow_lines(img)
        self.assertTrue(lines)

        rep_mv = analyze_traffic_violations(
            img, [_det("car", [240, 300, 400, 430])], yellow_lines=lines, motion_overrides={1: TOKEN_MOVING}
        )
        v = rep_mv["vehicle_results"][0]
        self.assertEqual(v["status"], "violation")
        self.assertIn("solid_line_crossing", {x["code"] for x in v["violations"]})
        self.assertIn("禁止标线", v["reason_summary"])

        # Static car over line is not cited for dynamic lane crossing
        rep_st = analyze_traffic_violations(
            img, [_det("car", [240, 300, 400, 430])], yellow_lines=lines, motion_overrides={1: TOKEN_STATIC}
        )
        self.assertEqual(rep_st["violation_count"], 0)

    def test_video_tracker_emits_motion_tokens_and_detects_wrong_way_and_dwell(self):
        self.assertEqual(estimate_video_motion_token(0.05, 0.06, 1.5).token, TOKEN_MOVING)
        self.assertEqual(estimate_video_motion_token(0.001, 0.003, 2.0).token, TOKEN_STATIC)

        tracker = TrafficVideoViolationTracker(dwell_seconds=3.0, wrong_way_min_seconds=0.8)
        for step in range(8):
            t = step * 0.5
            dx = step * 28.0
            frame_items = [
                {"track_id": "1:1", "label": "car", "bbox": [100 + dx, 200, 200 + dx, 270], "status": "compliant", "violations": []},
                {"track_id": "1:2", "label": "car", "bbox": [150 + dx, 280, 250 + dx, 350], "status": "compliant", "violations": []},
                {"track_id": "1:3", "label": "car", "bbox": [200 + dx, 360, 300 + dx, 430], "status": "compliant", "violations": []},
                {"track_id": "1:4", "label": "car", "bbox": [900 - dx, 220, 1000 - dx, 290], "status": "compliant", "violations": []},
                {
                    "track_id": "1:5",
                    "label": "van",
                    "bbox": [500, 450, 620, 540],
                    "status": "violation",
                    "violations": [{"code": "crosswalk_blocking", "required_token": TOKEN_STATIC, "title": "斑马线违停", "reason": "违规占用斑马线停放"}],
                },
            ]
            out = tracker.update(frame_items, timestamp=t, image_size=(1280, 720))

        by_id = {o["track_id"]: o for o in out}
        self.assertEqual(by_id["1:4"]["motion_token"], TOKEN_MOVING)
        self.assertEqual(by_id["1:4"]["status"], "violation")
        self.assertIn("wrong_way", {v["code"] for v in by_id["1:4"]["violations"]})
        self.assertIn("第35条", by_id["1:4"]["reason_summary"])

        self.assertEqual(by_id["1:5"]["motion_token"], TOKEN_STATIC)
        self.assertEqual(by_id["1:5"]["status"], "violation")
        self.assertIn("illegal_stop_dwell", {v["code"] for v in by_id["1:5"]["violations"]})
        self.assertIn("长时间停放", by_id["1:5"]["reason_summary"])

    def test_multi_video_upload_and_hover_tooltip_with_token_and_law(self):
        class FakeTrafficBackend:
            def traffic_result(self, image, threshold=0.30, text_threshold=0.25):
                pil = Image.open(image).convert("RGB") if not isinstance(image, Image.Image) else image.convert("RGB")
                report = {
                    "schema_version": 2,
                    "total_vehicles": 1,
                    "violation_count": 1,
                    "uncertain_count": 0,
                    "compliant_count": 0,
                    "vehicle_results": [{
                        "vehicle_id": 1,
                        "label": "car",
                        "label_zh": "小汽车",
                        "bbox": [40.0, 60.0, 180.0, 160.0],
                        "score": 0.91,
                        "motion_token": TOKEN_STATIC,
                        "motion_label_zh": "静态停放",
                        "status": "violation",
                        "violations": [{"code": "sidewalk_parking", "required_token": TOKEN_STATIC, "title": "人行道违停", "reason": "机动车违规停放在人行道区域（依据：《道路交通安全法》第56条）"}],
                        "violation_reasons": ["机动车违规停放在人行道区域（依据：《道路交通安全法》第56条）"],
                        "reason_summary": "状态：静态停放 (<STATE_STATIC>) ｜ 违规原因：机动车违规停放在人行道区域（依据：《道路交通安全法》第56条）",
                    }],
                }
                return pil, pil, build_traffic_summary(report), {"detections": [], "traffic_report": report}

        api = RecognitionAPI(backend=FakeTrafficBackend())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Create 3 synthetic MP4 videos and upload them together (previously threw ValueError!)
            vpaths = []
            for idx in range(3):
                vp = root / f"clip_{idx + 1}.mp4"
                writer = cv2.VideoWriter(str(vp), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
                for _ in range(12):
                    writer.write(np.full((240, 320, 3), 80 + idx * 10, dtype=np.uint8))
                writer.release()
                vpaths.append(str(vp))

            studio = Studio(root / "studio", api=api)
            kind = studio.upload(vpaths)
            self.assertEqual(kind, "video")
            self.assertEqual(len(studio.video_paths), 3)
            self.assertEqual(studio.active_video, vpaths[0])

            # Switch to 2nd video and run traffic recognition
            studio.select_video_source(vpaths[1])
            self.assertEqual(studio.active_video, vpaths[1])
            studio.start("traffic", "", studio.profile, fps=2, evidence_fps=1, seconds=5)
            studio.video.worker.join(timeout=20)
            self.assertEqual(studio.video.record["status"], "success")
            studio.select(studio.choices()[0][1])

            v_stage_html = studio.web_stage("result")
            self.assertIn("STATE_STATIC", v_stage_html)
            self.assertIn("《道路交通安全法》第56条", v_stage_html)
            self.assertIn("#ef4444", v_stage_html)

            # Mixing images and videos should raise a clear ValueError
            img_path = root / "sample.jpg"
            Image.new("RGB", (320, 240), (120, 120, 120)).save(img_path)
            with self.assertRaises(ValueError):
                studio.upload([str(img_path), vpaths[0]])
            studio.close()


if __name__ == "__main__":
    unittest.main()
