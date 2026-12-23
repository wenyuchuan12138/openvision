"""Intelligent traffic & vehicle violation recognition engine (image + continuous video).

Peer to the construction PPE analyzer: combines open-vocabulary detection (Route 2.5
MM-Grounding-DINO), HSV traffic-light verification, OpenCV solid-yellow-line detection,
geometric ground-contact rules, and temporal video tracking (wrong-way / illegal dwell /
red-light crossing) to output explainable per-vehicle violation reasons.
"""
from __future__ import annotations

import math
from collections import deque

import cv2
import numpy as np
from PIL import ImageDraw, ImageFont

from src.postprocess import calculate_iou, nms_by_label
from src.safety_geometry import area, box_center, get_head_region, intersection, is_center_inside_box

TRAFFIC_VEHICLE_PROMPT = "car. truck. bus. van. motorcycle. scooter. bicycle."
TRAFFIC_CONTEXT_PROMPT = (
    "crosswalk. zebra crossing. sidewalk. red traffic light. traffic light. "
    "no parking sign. fire hydrant. person. helmet."
)

VEHICLE_LABELS = {"car", "truck", "bus", "van", "motorcycle", "bicycle"}
MOTOR_VEHICLE_LABELS = {"car", "truck", "bus", "van", "motorcycle"}

VEHICLE_ZH = {
    "car": "小汽车",
    "truck": "货车",
    "bus": "公交车",
    "van": "面包车",
    "motorcycle": "摩托车/电动车",
    "bicycle": "自行车",
}

STATE_ZH = {
    "violation": "违规车辆",
    "uncertain": "疑似违规·待复核",
    "compliant": "未见明显违规",
}

STATE_COLORS = {
    "violation": "#EF4444",
    "uncertain": "#F1B543",
    "compliant": "#24E3A4",
}

LABEL_ALIASES = {
    "car": "car",
    "sedan": "car",
    "suv": "car",
    "taxi": "car",
    "automobile": "car",
    "vehicle": "car",
    "truck": "truck",
    "lorry": "truck",
    "pickup truck": "truck",
    "bus": "bus",
    "van": "van",
    "minivan": "van",
    "motorcycle": "motorcycle",
    "motorbike": "motorcycle",
    "scooter": "motorcycle",
    "moped": "motorcycle",
    "electric bike": "motorcycle",
    "bicycle": "bicycle",
    "bike": "bicycle",
    "crosswalk": "crosswalk",
    "zebra crossing": "crosswalk",
    "pedestrian crossing": "crosswalk",
    "sidewalk": "sidewalk",
    "pavement": "sidewalk",
    "footpath": "sidewalk",
    "red traffic light": "red traffic light",
    "traffic light": "traffic light",
    "no parking sign": "no parking sign",
    "stop sign": "no parking sign",
    "fire hydrant": "fire hydrant",
    "person": "person",
    "pedestrian": "person",
    "rider": "person",
    "helmet": "helmet",
    "hard hat": "helmet",
    "safety helmet": "helmet",
}


def normalize_traffic_label(raw_label: str) -> str | None:
    clean = " ".join(str(raw_label or "").replace("_", " ").replace("-", " ").strip().lower().split())
    if clean in LABEL_ALIASES:
        return LABEL_ALIASES[clean]
    for key, canonical in LABEL_ALIASES.items():
        if key in clean:
            return canonical
    return None


def vehicle_foot_box(bbox):
    """Ground-contact bottom 28% strip of a vehicle bounding box."""
    x1, y1, x2, y2 = (float(v) for v in bbox)
    h = max(1.0, y2 - y1)
    return [x1, y2 - 0.28 * h, x2, y2]


def classify_traffic_light_color(image, bbox) -> str:
    """Verify whether a detected traffic light box is showing red, green, or yellow via HSV."""
    if image is None:
        return "unknown"
    w, h = image.size
    x1 = max(0, int(round(bbox[0])))
    y1 = max(0, int(round(bbox[1])))
    x2 = min(w, int(round(bbox[2])))
    y2 = min(h, int(round(bbox[3])))
    if (x2 - x1) < 6 or (y2 - y1) < 6:
        return "unknown"
    crop = np.asarray(image.crop((x1, y1, x2, y2)).convert("RGB"))
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1] >= 90
    val = hsv[:, :, 2] >= 110
    bright = sat & val
    total = max(1, int(crop.shape[0] * crop.shape[1]))

    hue = hsv[:, :, 0]
    red_mask = bright & ((hue <= 12) | (hue >= 165))
    yellow_mask = bright & (hue >= 15) & (hue <= 36)
    green_mask = bright & (hue >= 40) & (hue <= 95)

    red_ratio = float(red_mask.sum()) / total
    yellow_ratio = float(yellow_mask.sum()) / total
    green_ratio = float(green_mask.sum()) / total

    best_color, best_ratio = max(
        (("red", red_ratio), ("yellow", yellow_ratio), ("green", green_ratio)),
        key=lambda item: item[1],
    )
    if best_ratio < 0.025:
        return "unknown"
    return best_color


def detect_solid_yellow_lines(image) -> list[tuple[float, float, float, float]]:
    """Detect continuous solid yellow road lane markings in the lower road region."""
    if image is None:
        return []
    arr = np.asarray(image.convert("RGB"))
    h, w = arr.shape[:2]
    if h < 120 or w < 160:
        return []
    y_start = int(round(h * 0.38))
    road = arr[y_start:, :]
    hsv = cv2.cvtColor(road, cv2.COLOR_RGB2HSV)
    # Typical road-paint yellow in OpenCV HSV (H: 15..36, high S and V)
    mask = cv2.inRange(hsv, np.array([15, 95, 120], dtype=np.uint8), np.array([36, 255, 255], dtype=np.uint8))
    kernel = np.ones((3, 3), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    min_len = max(36, int(round(min(w, h) * 0.14)))
    lines = cv2.HoughLinesP(mask, 1, np.pi / 180.0, threshold=35, minLineLength=min_len, maxLineGap=14)
    if lines is None:
        return []
    segments = []
    for seg in np.asarray(lines).reshape(-1, 4):
        x1, y1, x2, y2 = (float(v) for v in seg)
        # Road lane lines are not purely horizontal curbs; require vertical progression
        if abs(y2 - y1) >= 12.0:
            segments.append((x1, y1 + y_start, x2, y2 + y_start))
    return segments[:24]


def _line_x_at_y(seg, y: float) -> float | None:
    x1, y1, x2, y2 = seg
    lo, hi = (y1, y2) if y1 <= y2 else (y2, y1)
    if y < lo - 4.0 or y > hi + 4.0 or abs(y2 - y1) < 1e-6:
        return None
    t = (y - y1) / (y2 - y1)
    return x1 + t * (x2 - x1)


def _merge_vehicle_detections(detections):
    """Deduplicate overlapping vehicle boxes across vehicle classes."""
    normalized = []
    for d in detections or []:
        lbl = normalize_traffic_label(d.get("label", ""))
        if lbl is None:
            continue
        normalized.append({**d, "label": lbl})
    normalized = nms_by_label(normalized, iou_threshold=0.50)

    vehicles = [d for d in normalized if d["label"] in VEHICLE_LABELS]
    others = [d for d in normalized if d["label"] not in VEHICLE_LABELS]
    # Cross-class NMS among vehicles (e.g. same vehicle tagged both car and van)
    vehicles.sort(key=lambda d: float(d.get("score", 0.0)), reverse=True)
    kept_vehicles = []
    for v in vehicles:
        if not any(calculate_iou(v["bbox"], prev["bbox"]) > 0.65 for prev in kept_vehicles):
            kept_vehicles.append(v)
    return kept_vehicles, others


def _find_rider_for_motorcycle(moto_box, persons):
    mx1, my1, mx2, my2 = moto_box
    mw, mh = max(1.0, mx2 - mx1), max(1.0, my2 - my1)
    # Expanded rider zone above and overlapping the motorcycle
    rider_zone = [mx1 - 0.15 * mw, my1 - 0.75 * mh, mx2 + 0.15 * mw, my2]
    best = None
    best_overlap = 0.0
    for p in persons:
        pb = p["bbox"]
        ov = intersection(pb, rider_zone) / max(area(pb), 1e-9)
        if ov >= 0.45 and ov > best_overlap:
            best_overlap = ov
            best = p
    return best


def analyze_traffic_violations(
    image,
    detections,
    *,
    yellow_lines=None,
    image_size=None,
):
    """Analyze detected vehicles and road context to produce explainable violation verdicts."""
    if image_size is None and image is not None:
        image_size = image.size
    img_w, img_h = image_size or (1280, 720)

    vehicles, others = _merge_vehicle_detections(detections)
    crosswalks = [d for d in others if d["label"] == "crosswalk"]
    sidewalks = [d for d in others if d["label"] == "sidewalk"]
    no_parking_signs = [d for d in others if d["label"] == "no parking sign"]
    fire_hydrants = [d for d in others if d["label"] == "fire hydrant"]
    persons = [d for d in others if d["label"] == "person"]
    helmets = [d for d in others if d["label"] == "helmet"]

    # Confirm whether an active red traffic light exists in the scene
    red_lights = []
    for d in others:
        if d["label"] == "red traffic light":
            color = classify_traffic_light_color(image, d["bbox"]) if image is not None else "red"
            if color != "green":
                red_lights.append({**d, "light_color": "red"})
        elif d["label"] == "traffic light":
            color = classify_traffic_light_color(image, d["bbox"])
            if color == "red":
                red_lights.append({**d, "light_color": "red"})

    if yellow_lines is None and image is not None:
        yellow_lines = detect_solid_yellow_lines(image)
    yellow_lines = list(yellow_lines or [])

    vehicle_results = []
    for idx, v in enumerate(vehicles, 1):
        v_box = [float(x) for x in v["bbox"]]
        vw = max(1.0, v_box[2] - v_box[0])
        vh = max(1.0, v_box[3] - v_box[1])
        foot = vehicle_foot_box(v_box)
        foot_area = max(1e-9, area(foot))
        vcx, vcy = box_center(v_box)
        v_type = v["label"]
        v_zh = VEHICLE_ZH.get(v_type, v_type)

        violations = []
        uncertain_notes = []

        # Rule 1: Crosswalk / zebra crossing blocking
        on_crosswalk = False
        for cw in crosswalks:
            ov = intersection(foot, cw["bbox"]) / foot_area
            if ov >= 0.28:
                on_crosswalk = True
                pct = min(100, int(round(ov * 100)))
                violations.append({
                    "code": "crosswalk_blocking",
                    "title": "占用斑马线",
                    "reason": f"违规占用人行横道/斑马线（车底压占斑马线区域约 {pct}%）",
                    "severity": "high",
                    "evidence": {"overlap_ratio": round(ov, 3)},
                })
                break

        # Rule 2: Motor vehicle on sidewalk
        if v_type in MOTOR_VEHICLE_LABELS:
            for sw in sidewalks:
                ov = intersection(foot, sw["bbox"]) / foot_area
                if ov >= 0.45:
                    pct = min(100, int(round(ov * 100)))
                    violations.append({
                        "code": "sidewalk_parking",
                        "title": "占用人行道",
                        "reason": f"机动车违规驶入或停放在人行道区域（占压比例约 {pct}%）",
                        "severity": "high",
                        "evidence": {"overlap_ratio": round(ov, 3)},
                    })
                    break

        # Rule 3: No-parking sign or fire hydrant proximity
        if v_type in MOTOR_VEHICLE_LABELS:
            for sign in no_parking_signs:
                scx, scy = box_center(sign["bbox"])
                if abs(scx - vcx) <= max(1.25 * vw, 110.0) and scy <= v_box[3] + 0.35 * vh:
                    violations.append({
                        "code": "no_parking_zone",
                        "title": "禁停区违停",
                        "reason": "位于禁停标志影响范围内，疑似违规停放",
                        "severity": "medium",
                        "evidence": {"sign_bbox": sign["bbox"]},
                    })
                    break
            for hyd in fire_hydrants:
                hcx, hcy = box_center(hyd["bbox"])
                if abs(hcx - vcx) <= max(1.15 * vw, 95.0) and abs(hcy - v_box[3]) <= max(0.85 * vh, 80.0):
                    violations.append({
                        "code": "fire_hydrant_blocking",
                        "title": "占用消防栓旁车位",
                        "reason": "消防栓旁违规停放（遮挡或紧邻消防设施）",
                        "severity": "high",
                        "evidence": {"hydrant_bbox": hyd["bbox"]},
                    })
                    break

        # Rule 4: Red-light running (red traffic light active + vehicle on crosswalk / intersection zone)
        if red_lights and v_type in MOTOR_VEHICLE_LABELS:
            in_intersection_center = (
                0.15 * img_w <= vcx <= 0.85 * img_w
                and 0.38 * img_h <= v_box[3] <= 0.88 * img_h
                and vw * vh >= 0.008 * img_w * img_h
            )
            if on_crosswalk or (not crosswalks and in_intersection_center):
                violations.append({
                    "code": "red_light_running",
                    "title": "疑似闯红灯",
                    "reason": "前方红灯亮起期间车辆越线/位于路口通行区域（疑似闯红灯）",
                    "severity": "high",
                    "evidence": {"red_light_count": len(red_lights)},
                })

        # Rule 5: Motorcycle / e-bike rider without helmet
        if v_type == "motorcycle":
            rider = _find_rider_for_motorcycle(v_box, persons)
            if rider is not None:
                rb = rider["bbox"]
                rh = rb[3] - rb[1]
                head = get_head_region(rb)
                has_helmet = any(
                    is_center_inside_box(box_center(hm["bbox"]), head)
                    and intersection(hm["bbox"], head) / max(area(hm["bbox"]), 1e-9) >= 0.30
                    for hm in helmets
                )
                if not has_helmet:
                    if rh >= 48.0:
                        violations.append({
                            "code": "rider_no_helmet",
                            "title": "骑行未戴头盔",
                            "reason": "摩托车/电动车骑手头部区域未检出安全头盔",
                            "severity": "high",
                            "evidence": {"rider_height_px": round(rh, 1)},
                        })
                    else:
                        uncertain_notes.append("骑手画面像素偏小，头盔佩戴状态待复核")

        # Rule 6: Failure to yield to pedestrian on/near crosswalk
        if v_type in MOTOR_VEHICLE_LABELS and persons:
            for p in persons:
                pb = p["bbox"]
                pcx, pcy = box_center(pb)
                ped_on_crosswalk = any(
                    intersection(pb, cw["bbox"]) / max(area(pb), 1e-9) >= 0.15 for cw in crosswalks
                )
                close_horiz = abs(pcx - vcx) <= 0.65 * vw + 0.5 * (pb[2] - pb[0])
                close_vert = abs(pb[3] - v_box[3]) <= 0.45 * vh
                if (on_crosswalk or ped_on_crosswalk) and close_horiz and close_vert:
                    violations.append({
                        "code": "pedestrian_conflict",
                        "title": "未礼让行人",
                        "reason": "斑马线/通行区与行人距离过近，疑似未礼让行人",
                        "severity": "high",
                        "evidence": {"pedestrian_bbox": pb},
                    })
                    break

        # Rule 7: Straddling continuous solid yellow lane line
        if v_type in MOTOR_VEHICLE_LABELS and yellow_lines:
            inner_l = v_box[0] + 0.18 * vw
            inner_r = v_box[2] - 0.18 * vw
            for seg in yellow_lines:
                lx = _line_x_at_y(seg, v_box[3] - 0.08 * vh)
                if lx is not None and inner_l <= lx <= inner_r:
                    violations.append({
                        "code": "solid_line_crossing",
                        "title": "压实线/跨黄线",
                        "reason": "车辆底边跨骑道路黄色实线，疑似违规压实线变道或越线",
                        "severity": "medium",
                        "evidence": {"line_x": round(lx, 1)},
                    })
                    break

        if violations:
            status = "violation"
            reasons = [item["reason"] for item in violations]
            reason_summary = "违规原因：" + "；".join(reasons)
        elif uncertain_notes:
            status = "uncertain"
            reasons = list(uncertain_notes)
            reason_summary = "待复核：" + "；".join(reasons)
        else:
            status = "compliant"
            reasons = []
            reason_summary = "未检出明显交通违规"

        vehicle_results.append({
            "vehicle_id": idx,
            "label": v_type,
            "label_zh": v_zh,
            "bbox": [round(x, 2) for x in v_box],
            "score": round(float(v.get("score", 0.0)), 4),
            "status": status,
            "violations": violations,
            "violation_reasons": reasons,
            "reason_summary": reason_summary,
        })

    violation_count = sum(v["status"] == "violation" for v in vehicle_results)
    uncertain_count = sum(v["status"] == "uncertain" for v in vehicle_results)
    compliant_count = sum(v["status"] == "compliant" for v in vehicle_results)

    return {
        "schema_version": 1,
        "total_vehicles": len(vehicle_results),
        "violation_count": violation_count,
        "uncertain_count": uncertain_count,
        "compliant_count": compliant_count,
        "context_counts": {
            "crosswalk": len(crosswalks),
            "sidewalk": len(sidewalks),
            "red_light": len(red_lights),
            "no_parking_sign": len(no_parking_signs),
            "fire_hydrant": len(fire_hydrants),
            "person": len(persons),
            "yellow_lines": len(yellow_lines),
        },
        "vehicle_results": vehicle_results,
    }


class TrafficVideoViolationTracker:
    """Temporal violation tracker adding wrong-way, illegal dwell, and red-light motion rules."""

    def __init__(self, dwell_seconds: float = 3.0, wrong_way_min_seconds: float = 0.8):
        self.dwell_seconds = float(dwell_seconds)
        self.wrong_way_min_seconds = float(wrong_way_min_seconds)
        self.history: dict[str, deque] = {}
        self.confirmed_violations: dict[str, dict[str, dict]] = {}

    def update(self, tracked_vehicles: list[dict], timestamp: float, image_size: tuple[int, int]):
        """Update temporal state for tracked vehicles and append dynamic violation reasons."""
        img_w, img_h = max(1, image_size[0]), max(1, image_size[1])
        diag = math.hypot(img_w, img_h)

        # Record positions and compute per-track displacements
        velocities = {}
        for item in tracked_vehicles:
            tid = str(item["track_id"])
            cx, cy = box_center(item["bbox"])
            buf = self.history.setdefault(tid, deque(maxlen=40))
            buf.append((float(timestamp), cx, cy))
            if len(buf) >= 2:
                t0, x0, y0 = buf[0]
                dt = max(1e-3, float(timestamp) - t0)
                dx, dy = cx - x0, cy - y0
                speed = math.hypot(dx, dy) / dt
                velocities[tid] = (dx, dy, speed, dt)

        # Estimate dominant traffic flow direction from actively moving vehicles
        moving_vecs = []
        min_move_speed = 0.025 * diag
        for tid, (dx, dy, speed, dt) in velocities.items():
            if dt >= 0.4 and speed >= min_move_speed:
                norm = max(1e-6, math.hypot(dx, dy))
                moving_vecs.append((dx / norm, dy / norm))

        flow_vec = None
        if len(moving_vecs) >= 3:
            mx = sum(v[0] for v in moving_vecs) / len(moving_vecs)
            my = sum(v[1] for v in moving_vecs) / len(moving_vecs)
            coherence = math.hypot(mx, my)
            if coherence >= 0.45:
                flow_vec = (mx / coherence, my / coherence)

        # Evaluate dynamic rules per tracked vehicle
        for item in tracked_vehicles:
            tid = str(item["track_id"])
            extra = list(item.get("violations") or [])
            existing_codes = {v["code"] for v in extra}
            vel = velocities.get(tid)

            # Dynamic Rule A: Wrong-way driving (opposite to dominant flow > 135 deg)
            if flow_vec is not None and vel is not None:
                dx, dy, speed, dt = vel
                if dt >= self.wrong_way_min_seconds and speed >= min_move_speed:
                    norm = max(1e-6, math.hypot(dx, dy))
                    cos_sim = (dx / norm) * flow_vec[0] + (dy / norm) * flow_vec[1]
                    if cos_sim < -0.70 and "wrong_way" not in existing_codes:
                        extra.append({
                            "code": "wrong_way",
                            "title": "疑似逆向行驶",
                            "reason": "疑似逆向行驶（持续行驶方向与主车流方向相反）",
                            "severity": "high",
                            "evidence": {"cos_similarity": round(cos_sim, 3), "duration_sec": round(dt, 2)},
                        })
                        existing_codes.add("wrong_way")

            # Dynamic Rule B: Illegal prolonged stopping / dwell in crosswalk, sidewalk, or no-parking zone
            if vel is not None:
                dx, dy, speed, dt = vel
                stationary = math.hypot(dx, dy) <= 0.018 * img_w
                in_restricted = bool(existing_codes & {"crosswalk_blocking", "sidewalk_parking", "no_parking_zone", "fire_hydrant_blocking"})
                if stationary and dt >= self.dwell_seconds and in_restricted and "illegal_stop_dwell" not in existing_codes:
                    extra.append({
                        "code": "illegal_stop_dwell",
                        "title": "禁停区长时间滞留",
                        "reason": f"禁停/斑马线/人行道区域违规长时间停放（已滞留 {dt:.1f} 秒）",
                        "severity": "high",
                        "evidence": {"dwell_seconds": round(dt, 2)},
                    })
                    existing_codes.add("illegal_stop_dwell")

            # Latch confirmed violations on this track so brief occlusions don't flicker away
            track_cache = self.confirmed_violations.setdefault(tid, {})
            for v in extra:
                track_cache[v["code"]] = v

            merged = list(track_cache.values())
            item["violations"] = merged
            if merged:
                item["status"] = "violation"
                item["violation_reasons"] = [v["reason"] for v in merged]
                item["reason_summary"] = "违规原因：" + "；".join(item["violation_reasons"])
            elif item.get("status") != "uncertain":
                item["status"] = "compliant"
                item["violation_reasons"] = []
                item["reason_summary"] = "未检出明显交通违规"
        return tracked_vehicles


def draw_traffic_detections(image, traffic_report, save_path=None):
    """Draw color-coded vehicle violation boxes (red=violation, yellow=uncertain, green=compliant)."""
    result = image.copy()
    draw = ImageDraw.Draw(result)
    font = ImageFont.load_default(size=max(11, min(18, image.width // 75)))
    occupied = []
    for v in (traffic_report or {}).get("vehicle_results", []):
        x1, y1, x2, y2 = v["bbox"]
        state = v.get("status", "compliant")
        color = STATE_COLORS.get(state, "#24E3A4")
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3 if state == "violation" else 2)
        if (x2 - x1) < 64 or (y2 - y1) < 48:
            continue
        short_tag = v["violations"][0]["title"] if v.get("violations") else STATE_ZH.get(state, "")
        text = f"#{v['vehicle_id']} {v.get('label_zh', v['label'])}·{short_tag}"
        if len(text) > 22:
            text = text[:19] + "..."
        bounds = draw.textbbox((0, 0), text, font=font)
        tw, th = bounds[2] - bounds[0] + 8, bounds[3] - bounds[1] + 6
        candidates = [(x1, y1 - th), (x1, y2), (x1, y1), (x2 - tw, y1 - th)]

        def rect(pt):
            rx = max(0, min(pt[0], image.width - tw))
            ry = max(0, min(pt[1], image.height - th))
            return (rx, ry, rx + tw, ry + th)

        def overlap(box):
            return sum(
                max(0, min(box[2], b[2]) - max(box[0], b[0])) * max(0, min(box[3], b[3]) - max(box[1], b[1]))
                for b in occupied
            )

        lbox = min(map(rect, candidates), key=overlap)
        occupied.append(lbox)
        draw.rectangle(lbox, fill="#17212B", outline=color, width=1)
        draw.text((lbox[0] + 4 - bounds[0], lbox[1] + 3 - bounds[1]), text, font=font, fill="white")

    if save_path is not None:
        result.save(save_path)
    return result


def build_traffic_summary(traffic_report) -> str:
    """Build a concise Chinese summary report for traffic violation inspection."""
    tr = traffic_report or {}
    total = tr.get("total_vehicles", 0)
    viol = tr.get("violation_count", 0)
    unc = tr.get("uncertain_count", 0)
    comp = tr.get("compliant_count", 0)
    lines = [
        "==========违规车辆检测摘要==========",
        f"检出车辆：{total} 辆 ｜ 违规车辆：{viol} 辆 ｜ 待复核：{unc} 辆 ｜ 未见明显违规：{comp} 辆",
    ]
    for v in tr.get("vehicle_results", []):
        if v["status"] == "violation":
            lines.append(f"- 违规车辆 #{v['vehicle_id']}（{v['label_zh']}）：{'；'.join(v['violation_reasons'])}")
        elif v["status"] == "uncertain":
            lines.append(f"- 待复核车辆 #{v['vehicle_id']}（{v['label_zh']}）：{'；'.join(v['violation_reasons'])}")
    if total == 0:
        lines.append("当前画面未检出明确车辆目标。")
    elif viol == 0 and unc == 0:
        lines.append("当前画面未检出明显违规车辆。")
    return "\n".join(lines)
