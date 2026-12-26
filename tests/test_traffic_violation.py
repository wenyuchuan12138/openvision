"""Unit tests for zero-shot aerial + street traffic violation detection, concise tooltips, & multi-video upload."""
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

    def test_motion_token_gating_and_concise_summaries(self):
        img = Image.new("RGB", (1000, 600), (60, 60, 60))
        arr = np.asarray(img).copy()
        arr[55:85, 490:510] = [245, 25, 25]
        img = Image.fromarray(arr)
        self.assertEqual(classify_traffic_light_color(img, [480, 40, 520, 120]), "red")

        # 1. Moving car passing no-parking sign & hydrant -> NOT cited for illegal parking
        passing_dets = [
            _det("car", [660, 310, 840, 460]),
            _det("no parking sign", [850, 220, 895, 300]),
            _det("fire hydrant", [860, 390, 890, 460]),
        ]
        rep_moving = analyze_traffic_violations(
            img, passing_dets, yellow_lines=[], motion_overrides={1: TOKEN_MOVING}
        )
        self.assertEqual(rep_moving["violation_count"], 0)
        self.assertEqual(rep_moving["vehicle_results"][0]["reason_summary"], "正常（动态）")

        # 2. Static car in same spot -> concise violation signal!
        rep_static = analyze_traffic_violations(
            img, passing_dets, yellow_lines=[], motion_overrides={1: TOKEN_STATIC}
        )
        self.assertEqual(rep_static["violation_count"], 1)
        v_static = rep_static["vehicle_results"][0]
        self.assertEqual(v_static["motion_token"], TOKEN_STATIC)
        self.assertIn("违规：", v_static["reason_summary"])
        self.assertIn("禁停区违停", v_static["reason_summary"])
        self.assertIn("消防栓旁违停", v_static["reason_summary"])
        self.assertLessEqual(len(v_static["reason_summary"]), 30)  # Strictly concise!

        # 3. Uncertain motion state -> downgraded to uncertain review
        rep_unc = analyze_traffic_violations(
            img, passing_dets, yellow_lines=[], motion_overrides={1: TOKEN_UNCERTAIN}
        )
        self.assertEqual(rep_unc["violation_count"], 0)
        self.assertEqual(rep_unc["uncertain_count"], 1)
        self.assertIn("待复核：", rep_unc["vehicle_results"][0]["reason_summary"])

        # 4. Dynamic red-light + pedestrian conflict triggers only when <STATE_MOVING>
        inter_dets = [
            _det("car", [300, 320, 500, 470]),
            _det("crosswalk", [260, 410, 620, 500]),
            _det("traffic light", [480, 40, 520, 120]),
            _det("person", [520, 350, 560, 465]),
        ]
        rep_red_moving = analyze_traffic_violations(
            img, inter_dets, yellow_lines=[], motion_overrides={1: TOKEN_MOVING}
        )
        v_red = rep_red_moving["vehicle_results"][0]
        self.assertEqual(v_red["reason_summary"], "违规：闯红灯、未礼让行人（动态）")

    def test_low_altitude_aerial_lot_geometry_detects_aisle_and_gap_violations(self):
        # Synthetic 800x500 low-altitude overhead parking lot with 3 columns of horizontal white stall ladders
        # in top bay band (y=40..190) and bottom bay band (y=290..440), separated by a driving aisle (y=200..280)
        arr = np.full((500, 800, 3), 85, dtype=np.uint8)
        col_xs = [120, 320, 520, 700]
        for cx in col_xs:
            for y_base in (40, 290):
                for k in range(8):
                    y_line = y_base + k * 20
                    cv2.line(arr, (cx - 16, y_line), (cx + 16, y_line), (235, 235, 235), 2)
        img = Image.fromarray(arr)

        dets = []
        # 12 compliant parked cars inside bays
        for cx in col_xs[:3]:
            for k in (1, 3):
                dets.append(_det("car", [cx - 13, 42 + k * 20, cx + 13, 58 + k * 20], 0.85))
                dets.append(_det("car", [cx - 13, 292 + k * 20, cx + 13, 308 + k * 20], 0.85))
        # 1 violating car stopped inside the horizontal driving aisle (y=230..248)
        dets.append(_det("car", [310, 230, 338, 248], 0.90))
        # 1 violating car wedged in the inter-column gap (x=220, y=82..98)
        dets.append(_det("car", [207, 82, 233, 98], 0.88))

        rep = analyze_traffic_violations(img, dets)
        self.assertEqual(rep["view_mode"], "aerial_overhead")
        self.assertEqual(rep["total_vehicles"], 14)
        self.assertEqual(rep["violation_count"], 2)
        self.assertEqual(rep["compliant_count"], 12)
        viol_summaries = [v["reason_summary"] for v in rep["vehicle_results"] if v["status"] == "violation"]
        self.assertTrue(any("占用通道违停" in s for s in viol_summaries))
        self.assertTrue(any("越位占道停放" in s for s in viol_summaries))

    def test_automatic_image_motion_token_and_solid_yellow_line(self):
        img = Image.new("RGB", (1000, 600), (80, 80, 80))
        self.assertEqual(estimate_image_motion_token(img, [100, 350, 200, 460], "motorcycle", [], has_rider=False).token, TOKEN_STATIC)
        self.assertEqual(estimate_image_motion_token(img, [100, 350, 200, 460], "motorcycle", [], has_rider=True).token, TOKEN_MOVING)

        arr = np.full((480, 640, 3), 50, dtype=np.uint8)
        cv2.line(arr, (320, 210), (320, 460), (245, 215, 25), thickness=8)
        y_img = Image.fromarray(arr)
        lines = detect_solid_yellow_lines(y_img)
        rep_mv = analyze_traffic_violations(
            y_img, [_det("car", [240, 300, 400, 430])], yellow_lines=lines, motion_overrides={1: TOKEN_MOVING}
        )
        self.assertEqual(rep_mv["vehicle_results"][0]["reason_summary"], "违规：压黄实线（动态）")

    def test_video_tracker_emits_concise_wrong_way_and_dwell_signals(self):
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
                    "violations": [{"code": "crosswalk_blocking", "required_token": TOKEN_STATIC, "title": "斑马线违停", "reason": "斑马线违停"}],
                },
            ]
            out = tracker.update(frame_items, timestamp=t, image_size=(1280, 720))

        by_id = {o["track_id"]: o for o in out}
        self.assertEqual(by_id["1:4"]["reason_summary"], "违规：逆向行驶（动态）")
        self.assertIn("长时间违停", by_id["1:5"]["reason_summary"])

    def test_multi_video_upload_and_compact_hover_tooltip(self):
        class FakeTrafficBackend:
            def traffic_result(self, image, threshold=0.30, text_threshold=0.25):
                pil = Image.open(image).convert("RGB") if not isinstance(image, Image.Image) else image.convert("RGB")
                report = {
                    "schema_version": 3,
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
                        "violations": [{"code": "aisle_blocking", "required_token": TOKEN_STATIC, "title": "占用通道违停", "reason": "占用通道违停"}],
                        "violation_reasons": ["占用通道违停"],
                        "reason_summary": "违规：占用通道违停（静态）",
                    }],
                }
                return pil, pil, build_traffic_summary(report), {"detections": [], "traffic_report": report}

        api = RecognitionAPI(backend=FakeTrafficBackend())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vpaths = []
            for idx in range(3):
                vp = root / f"clip_{idx + 1}.mp4"
                writer = cv2.VideoWriter(str(vp), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
                for _ in range(12):
                    writer.write(np.full((240, 320, 3), 80 + idx * 10, dtype=np.uint8))
                writer.release()
                vpaths.append(str(vp))

            studio = Studio(root / "studio", api=api)
            self.assertEqual(studio.upload(vpaths), "video")
            studio.select_video_source(vpaths[1])
            studio.start("traffic", "", studio.profile, fps=2, evidence_fps=1, seconds=5)
            studio.video.worker.join(timeout=20)
            self.assertEqual(studio.video.record["status"], "success")
            studio.select(studio.choices()[0][1])

            v_stage_html = studio.web_stage("result")
            self.assertIn("占用通道违停", v_stage_html)
            self.assertIn("框像素：", v_stage_html)
            self.assertNotIn("ovp-vbadge", v_stage_html)
            studio.close()

    def test_curbside_parked_queue_unifies_no_parking_verdict(self):
        img = Image.new("RGB", (1280, 800), (70, 70, 70))
        # 5 connected curbside parked cars receding along the right curb + 1 disconnected car on far-left road
        dets = [
            _det("car", [880, 460, 1220, 740], 0.90),
            _det("car", [660, 430, 950, 680], 0.88),
            _det("car", [470, 405, 720, 620], 0.86),
            _det("car", [320, 385, 520, 560], 0.85),
            _det("car", [210, 368, 365, 510], 0.84),
            _det("car", [60, 180, 130, 240], 0.87),  # Disconnected overpass/background car
            _det("no parking sign", [1120, 180, 1175, 270], 0.88),
        ]
        rep = analyze_traffic_violations(img, dets, yellow_lines=[])
        self.assertEqual(rep["total_vehicles"], 6)
        self.assertEqual(rep["violation_count"], 5)
        self.assertEqual(rep["compliant_count"], 1)
        by_x = sorted(rep["vehicle_results"], key=lambda v: v["bbox"][0])
        self.assertEqual(by_x[0]["status"], "compliant")
        for queued_car in by_x[1:]:
            self.assertEqual(queued_car["status"], "violation")
            self.assertIn("禁停区违停", queued_car["reason_summary"])

    def test_oblique_hatched_island_flags_parked_vehicles_only_inside_island(self):
        from src.traffic_violation import _filter_spanning_group_boxes, detect_hatched_pavement_zones

        arr = np.full((600, 1000, 3), 68, dtype=np.uint8)
        # Paint 6 parallel white diagonal hatched stripes on dark asphalt at bottom-left (x=120..520, y=450..575)
        for k in range(6):
            x0 = 140 + k * 58
            cv2.line(arr, (x0, 455), (x0 + 55, 570), (238, 238, 238), 5)
        img = Image.fromarray(arr)
        mask = detect_hatched_pavement_zones(img)
        self.assertIsNotNone(mask)

        dets = [
            _det("motorcycle", [230, 445, 345, 535], 0.86),  # Parked squarely on hatched island (no rider -> static)
            _det("car", [210, 320, 420, 415], 0.90),         # Parked legally in bay ABOVE hatched island
            _det("car", [440, 322, 630, 416], 0.89),         # Neighboring parked car in row
            _det("car", [650, 324, 830, 418], 0.88),         # Neighboring parked car in row
        ]
        rep = analyze_traffic_violations(img, dets, yellow_lines=[], hatched_mask=mask)
        self.assertEqual(rep["violation_count"], 1)
        self.assertEqual(rep["compliant_count"], 3)
        viol = [v for v in rep["vehicle_results"] if v["status"] == "violation"][0]
        self.assertEqual(viol["label"], "motorcycle")
        self.assertIn("压导流禁停线", viol["reason_summary"])

        # Verify spanning group box filter drops giant multi-car box while preserving all 3 individual cars
        boxes = [[200.0, 310.0, 850.0, 430.0], [210.0, 320.0, 420.0, 415.0], [440.0, 322.0, 630.0, 416.0], [650.0, 324.0, 830.0, 418.0]]
        keep_mask = _filter_spanning_group_boxes(boxes, [0.40, 0.90, 0.89, 0.88], [False, False, False, False], 1000, 600)
        self.assertEqual(keep_mask, [False, True, True, True])

    def test_night_intersection_bus_without_crosswalk_and_yellow_glare_not_flagged(self):
        # Dark night intersection with wide warm-yellow streetlamp glare on asphalt & red light overhead
        arr = np.full((600, 1000, 3), 32, dtype=np.uint8)
        arr[45:75, 485:515] = [245, 25, 25]  # overhead red traffic light
        # Wide 90x140 warm yellow streetlamp road glare (must NOT be misread as a solid yellow line)
        cv2.ellipse(arr, (260, 430), (75, 55), 0, 0, 360, (235, 195, 45), -1)
        night_img = Image.fromarray(arr)

        self.assertEqual(detect_solid_yellow_lines(night_img), [])

        dets = [
            _det("bus", [120, 260, 430, 460], 0.91),
            _det("traffic light", [480, 40, 520, 110], 0.86),
        ]
        rep = analyze_traffic_violations(night_img, dets, motion_overrides={1: TOKEN_MOVING})
        self.assertEqual(rep["violation_count"], 0)
        self.assertEqual(rep["vehicle_results"][0]["status"], "compliant")
        self.assertEqual(rep["vehicle_results"][0]["reason_summary"], "正常（动态）")

    def test_video_tracker_ignores_single_frame_jitter_and_oncoming_lane_traffic(self):
        tracker = TrafficVideoViolationTracker(dwell_seconds=3.0, wrong_way_min_seconds=0.8, confirm_frames=2)
        for step in range(6):
            t = step * 0.5
            dx = step * 30.0
            noisy_viol = (
                [{"code": "red_light_running", "required_token": TOKEN_MOVING, "title": "闯红灯", "reason": "闯红灯"}]
                if step == 2 else []
            )
            items = [
                # Upper carriageway: 2 cars driving right
                {"track_id": "2:1", "label": "car", "bbox": [100 + dx, 180, 200 + dx, 245], "status": "compliant", "violations": noisy_viol},
                {"track_id": "2:2", "label": "car", "bbox": [240 + dx, 185, 340 + dx, 250], "status": "compliant", "violations": []},
                # Lower oncoming carriageway: 2 cars driving left (aligned with each other -> NOT wrong-way!)
                {"track_id": "2:3", "label": "car", "bbox": [900 - dx, 420, 1000 - dx, 485], "status": "compliant", "violations": []},
                {"track_id": "2:4", "label": "car", "bbox": [740 - dx, 425, 840 - dx, 490], "status": "compliant", "violations": []},
            ]
            out = tracker.update(items, timestamp=t, image_size=(1280, 720))

        for item in out:
            self.assertEqual(item["status"], "compliant", f"Track {item['track_id']} falsely flagged: {item['reason_summary']}")

    def test_foreground_corner_railing_rejected_while_curbside_foreground_car_preserved(self):
        from src.traffic_violation import _is_foreground_corner_occluder

        gray = np.full((600, 1000), 75, dtype=np.uint8)
        # Pitch-dark bottom-right balcony railing corner void
        gray[360:600, 620:1000] = 18

        railing_box = [600.0, 355.0, 996.0, 596.0]
        road_boxes = [
            [110.0, 150.0, 390.0, 300.0],  # city bus #1:172
            [550.0, 210.0, 640.0, 280.0],  # white car
            [200.0, 380.0, 290.0, 460.0],  # scooter 1
            [305.0, 370.0, 385.0, 465.0],  # scooter 2
            [595.0, 430.0, 665.0, 505.0],  # scooter driving INSIDE upper-left open road of railing_box!
            railing_box,
        ]
        scores = [0.88, 0.84, 0.76, 0.75, 0.72, 0.44]
        self.assertTrue(
            _is_foreground_corner_occluder(railing_box, 0.44, road_boxes, scores, gray, 1000, 600, False)
        )

        # Curbside parked queue where bottom-right foreground car has similarly sized neighboring foreground cars -> MUST NOT be rejected!
        curb_gray = np.full((600, 1000), 95, dtype=np.uint8)
        fg_car = [700.0, 340.0, 995.0, 592.0]
        curb_boxes = [
            [180.0, 230.0, 320.0, 340.0],
            [270.0, 260.0, 470.0, 400.0],
            [400.0, 295.0, 690.0, 490.0],
            [590.0, 315.0, 910.0, 530.0],  # adjacent VW Beetle of comparable scale
            fg_car,
        ]
        curb_scores = [0.82, 0.85, 0.89, 0.91, 0.90]
        self.assertFalse(
            _is_foreground_corner_occluder(fg_car, 0.90, curb_boxes, curb_scores, curb_gray, 1000, 600, True)
        )

        # Video-level pass-through suppression removes static corner railing when moving scooter passes inside it
        tracker = TrafficVideoViolationTracker()
        for step in range(4):
            t = step * 0.5
            dx = step * 35.0
            tracked = [
                {"track_id": "1:172", "label": "bus", "bbox": [110 + dx, 150, 390 + dx, 300], "status": "compliant", "violations": []},
                {"track_id": "1:180", "label": "motorcycle", "bbox": [595 + dx, 430, 665 + dx, 505], "status": "compliant", "violations": []},
                {"track_id": "1:179", "label": "car", "bbox": [600.0, 355.0, 996.0, 596.0], "status": "compliant", "violations": []},
            ]
            out = tracker.update(tracked, timestamp=t, image_size=(1000, 600))
        remaining_ids = [it["track_id"] for it in out]
        self.assertNotIn("1:179", remaining_ids)
        self.assertIn("1:172", remaining_ids)
        self.assertIn("1:180", remaining_ids)


if __name__ == "__main__":
    unittest.main()
