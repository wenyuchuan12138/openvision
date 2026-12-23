"""Comprehensive unit tests for intelligent traffic & vehicle violation recognition (image, video, UI tooltip)."""
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.interactive_preview import interactive_boxes_html
from src.recognition_api import RecognitionAPI, RecognitionResult
from src.scenes import BUILTIN_SCENES
from src.studio import Studio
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

    def test_crosswalk_sidewalk_hydrant_red_light_and_helmet_rules(self):
        img = Image.new("RGB", (1000, 600), (60, 60, 60))
        # Paint a bright red traffic light at [480, 40, 520, 120]
        arr = np.asarray(img).copy()
        arr[55:85, 490:510] = [245, 25, 25]
        img = Image.fromarray(arr)
        self.assertEqual(classify_traffic_light_color(img, [480, 40, 520, 120]), "red")

        detections = [
            # Vehicle 1: car blocking crosswalk during red light with nearby pedestrian
            _det("car", [300, 320, 500, 470]),
            _det("crosswalk", [260, 410, 620, 500]),
            _det("traffic light", [480, 40, 520, 120]),
            _det("person", [520, 350, 560, 465]),
            # Vehicle 2: van parked on sidewalk next to fire hydrant
            _det("van", [660, 310, 840, 460]),
            _det("sidewalk", [620, 410, 960, 540]),
            _det("fire hydrant", [860, 390, 890, 460]),
            # Vehicle 3: motorcycle with rider without helmet
            _det("motorcycle", [60, 360, 170, 480]),
            _det("person", [85, 280, 150, 450]),
            # Vehicle 4: compliant car clear of all violations
            _det("car", [60, 150, 180, 230]),
        ]
        report = analyze_traffic_violations(img, detections, yellow_lines=[])
        self.assertEqual(report["total_vehicles"], 4)
        self.assertEqual(report["violation_count"], 3)
        self.assertEqual(report["compliant_count"], 1)

        by_type = {v["label"]: v for v in report["vehicle_results"] if v["status"] == "violation"}
        car_codes = {x["code"] for x in by_type["car"]["violations"]}
        self.assertIn("crosswalk_blocking", car_codes)
        self.assertIn("red_light_running", car_codes)
        self.assertIn("pedestrian_conflict", car_codes)

        van_codes = {x["code"] for x in by_type["van"]["violations"]}
        self.assertIn("sidewalk_parking", van_codes)
        self.assertIn("fire_hydrant_blocking", van_codes)

        moto_codes = {x["code"] for x in by_type["motorcycle"]["violations"]}
        self.assertIn("rider_no_helmet", moto_codes)

        summary = build_traffic_summary(report)
        self.assertIn("违规车辆：3 辆", summary)
        rendered_img = draw_traffic_detections(img, report)
        self.assertEqual(rendered_img.size, img.size)

    def test_solid_yellow_line_detection_and_straddling(self):
        arr = np.full((480, 640, 3), 50, dtype=np.uint8)
        # Draw a clear solid yellow road line vertically/diagonally across the lower road
        cv2.line(arr, (320, 210), (320, 460), (245, 215, 25), thickness=8)
        img = Image.fromarray(arr)
        lines = detect_solid_yellow_lines(img)
        self.assertTrue(lines)

        report = analyze_traffic_violations(img, [_det("car", [240, 300, 400, 430])], yellow_lines=lines)
        v = report["vehicle_results"][0]
        self.assertEqual(v["status"], "violation")
        self.assertIn("solid_line_crossing", {x["code"] for x in v["violations"]})
        self.assertIn("黄色实线", v["reason_summary"])

    def test_video_tracker_detects_wrong_way_and_illegal_dwell(self):
        tracker = TrafficVideoViolationTracker(dwell_seconds=3.0, wrong_way_min_seconds=0.8)
        # 3 normal vehicles moving right (+x), 1 wrong-way vehicle moving left (-x), 1 parked on crosswalk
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
                    "violations": [{"code": "crosswalk_blocking", "title": "占用斑马线", "reason": "违规占用人行横道"}],
                },
            ]
            out = tracker.update(frame_items, timestamp=t, image_size=(1280, 720))

        by_id = {o["track_id"]: o for o in out}
        self.assertEqual(by_id["1:4"]["status"], "violation")
        self.assertIn("wrong_way", {v["code"] for v in by_id["1:4"]["violations"]})
        self.assertIn("逆向行驶", by_id["1:4"]["reason_summary"])

        self.assertEqual(by_id["1:5"]["status"], "violation")
        self.assertIn("illegal_stop_dwell", {v["code"] for v in by_id["1:5"]["violations"]})
        self.assertIn("长时间停放", by_id["1:5"]["reason_summary"])

    def test_studio_traffic_image_and_video_hover_tooltip_shows_violation_reason(self):
        class FakeTrafficBackend:
            def traffic_result(self, image, threshold=0.30, text_threshold=0.25):
                pil = Image.open(image).convert("RGB") if not isinstance(image, Image.Image) else image.convert("RGB")
                report = {
                    "schema_version": 1,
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
                        "status": "violation",
                        "violations": [{"code": "sidewalk_parking", "title": "占用人行道", "reason": "机动车违规驶入或停放在人行道区域（占压比例约 88%）"}],
                        "violation_reasons": ["机动车违规驶入或停放在人行道区域（占压比例约 88%）"],
                        "reason_summary": "违规原因：机动车违规驶入或停放在人行道区域（占压比例约 88%）",
                    }],
                }
                return pil, pil, build_traffic_summary(report), {"detections": [], "traffic_report": report}

        api = RecognitionAPI(backend=FakeTrafficBackend())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_path = root / "sample.jpg"
            Image.new("RGB", (320, 240), (120, 120, 120)).save(img_path)

            studio = Studio(root / "studio", api=api)
            studio.upload([str(img_path)])
            studio.start("traffic", "", studio.profile)
            studio.worker.join(timeout=10)
            studio.select(studio.choices()[0][1])

            _, summary, rows, _, _, _, _ = studio.result("result")
            self.assertIn("违规车辆", summary)
            self.assertEqual(len(rows), 1)
            self.assertIn("人行道", rows[0][4])

            stage_html = studio.web_stage("result")
            self.assertIn("违规车辆 #1 · 小汽车", stage_html)
            self.assertIn("违规原因：机动车违规驶入或停放在人行道区域", stage_html)
            self.assertIn("#ef4444", stage_html)

            # Also verify video traffic mode end-to-end with a short 2s synthetic MP4
            vid_path = root / "traffic_clip.mp4"
            writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
            for _ in range(15):
                writer.write(np.full((240, 320, 3), 90, dtype=np.uint8))
            writer.release()

            studio.upload([str(vid_path)])
            studio.start("traffic", "", studio.profile, fps=2, evidence_fps=1, seconds=5)
            studio.video.worker.join(timeout=20)
            self.assertEqual(studio.video.record["status"], "success")
            studio.select(studio.choices()[0][1])
            _, v_summary, v_rows, _, _, _, _ = studio.result("result")
            self.assertIn("违规 1 辆", v_summary)
            self.assertIn("人行道", v_rows[0][4])
            v_stage_html = studio.web_stage("result")
            self.assertIn("违规原因：机动车违规驶入或停放在人行道区域", v_stage_html)
            studio.close()


if __name__ == "__main__":
    unittest.main()
