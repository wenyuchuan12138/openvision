"""Two-Stage Intelligent Traffic Violation Engine (Motion-State Token -> Chinese Traffic Rules).

Stage 1 (`src/traffic_motion.py`):
    Classifies each detected vehicle into an explicit Motion-State Token:
    - `<STATE_STATIC>`   (静态停放)
    - `<STATE_MOVING>`   (动态行驶)
    - `<STATE_UNCERTAIN>` (动静待复核)

Stage 2 (this module):
    Evaluates official Chinese traffic regulations strictly gated by each vehicle's
    motion token:
    - 《中华人民共和国道路交通安全法》 (第35/38/47/51/56条)
    - 《中华人民共和国道路交通安全法实施条例》 (第38/63/82条)
    - 《道路交通安全违法行为记分管理办法》（公安部令第163号）
"""
from __future__ import annotations

import math
from collections import deque

import cv2
import numpy as np
from PIL import ImageDraw, ImageFont

from src.postprocess import calculate_iou, nms_by_label
from src.safety_geometry import area, box_center, get_head_region, intersection, is_center_inside_box
from src.traffic_motion import (
    MOTION_LABEL_ZH,
    TOKEN_MOVING,
    TOKEN_STATIC,
    TOKEN_UNCERTAIN,
    MotionStateToken,
    estimate_image_motion_token,
    estimate_video_motion_token,
)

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

# Official Chinese Traffic Regulations Registry (PRC Road Traffic Safety Law & MPS Order 163)
CN_TRAFFIC_RULES = {
    "sidewalk_parking": {
        "required_token": TOKEN_STATIC,
        "title": "人行道违停",
        "law": "《道路交通安全法》第56条（禁止在人行道停放机动车）",
        "points": "罚款（不记分）",
        "severity": "high",
    },
    "crosswalk_blocking": {
        "required_token": TOKEN_STATIC,
        "title": "斑马线违停",
        "law": "《道路交通安全法实施条例》第63条第1项（人行横道不得停车）",
        "points": "罚款/违反禁止标线记1分",
        "severity": "high",
    },
    "no_parking_zone": {
        "required_token": TOKEN_STATIC,
        "title": "禁停路段违停",
        "law": "《道路交通安全法实施条例》第63条第1项、公安部令第163号（违反禁令标志指示）",
        "points": "一次记1分",
        "severity": "medium",
    },
    "fire_hydrant_blocking": {
        "required_token": TOKEN_STATIC,
        "title": "消防栓30米内违停",
        "law": "《道路交通安全法实施条例》第63条第3项（消防栓及30米以内不得停车）",
        "points": "罚款（阻碍消防设施）",
        "severity": "high",
    },
    "illegal_stop_dwell": {
        "required_token": TOKEN_STATIC,
        "title": "禁停区长时间滞留",
        "law": "《道路交通安全法实施条例》第63条（禁停区域禁止长时间停放）",
        "points": "违停处罚",
        "severity": "high",
    },
    "red_light_running": {
        "required_token": TOKEN_MOVING,
        "title": "闯红灯",
        "law": "《道路交通安全法》第38条、公安部令第163号（违反道路交通信号灯通行）",
        "points": "一次记6分",
        "severity": "high",
    },
    "solid_line_crossing": {
        "required_token": TOKEN_MOVING,
        "title": "压实线/跨黄线",
        "law": "《道路交通安全法》第38条、公安部令第163号（违反禁止标线指示）",
        "points": "一次记1分",
        "severity": "medium",
    },
    "pedestrian_conflict": {
        "required_token": TOKEN_MOVING,
        "title": "斑马线未礼让行人",
        "law": "《道路交通安全法》第47条、公安部令第163号（行经人行横道未避让行人）",
        "points": "一次记1分",
        "severity": "high",
    },
    "rider_no_helmet": {
        "required_token": TOKEN_MOVING,
        "title": "骑行未戴头盔",
        "law": "《道路交通安全法》第51条（摩托车驾驶人及乘坐人员应当按规定戴安全头盔）",
        "points": "一次记1分/警告罚款",
        "severity": "high",
    },
    "wrong_way": {
        "required_token": TOKEN_MOVING,
        "title": "逆向行驶",
        "law": "《道路交通安全法》第35条、公安部令第163号（机动车逆向行驶）",
        "points": "普通道路记3分；高速/快速路记12分",
        "severity": "high",
    },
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
    bright = (hsv[:, :, 1] >= 90) & (hsv[:, :, 2] >= 110)
    total = max(1, int(crop.shape[0] * crop.shape[1]))

    hue = hsv[:, :, 0]
    red_ratio = float((bright & ((hue <= 12) | (hue >= 165))).sum()) / total
    yellow_ratio = float((bright & (hue >= 15) & (hue <= 36)).sum()) / total
    green_ratio = float((bright & (hue >= 40) & (hue <= 95)).sum()) / total

    best_color, best_ratio = max(
        (("red", red_ratio), ("yellow", yellow_ratio), ("green", green_ratio)),
        key=lambda item: item[1],
    )
    return best_color if best_ratio >= 0.025 else "unknown"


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
    mask = cv2.inRange(hsv, np.array([15, 95, 120], dtype=np.uint8), np.array([36, 255, 255], dtype=np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
    min_len = max(36, int(round(min(w, h) * 0.14)))
    lines = cv2.HoughLinesP(mask, 1, np.pi / 180.0, threshold=35, minLineLength=min_len, maxLineGap=14)
    if lines is None:
        return []
    segments = []
    for seg in np.asarray(lines).reshape(-1, 4):
        x1, y1, x2, y2 = (float(v) for v in seg)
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
    normalized = []
    for d in detections or []:
        lbl = normalize_traffic_label(d.get("label", ""))
        if lbl is None:
            continue
        normalized.append({**d, "label": lbl})
    normalized = nms_by_label(normalized, iou_threshold=0.50)

    vehicles = [d for d in normalized if d["label"] in VEHICLE_LABELS]
    others = [d for d in normalized if d["label"] not in VEHICLE_LABELS]
    vehicles.sort(key=lambda d: float(d.get("score", 0.0)), reverse=True)
    kept_vehicles = []
    for v in vehicles:
        if not any(calculate_iou(v["bbox"], prev["bbox"]) > 0.65 for prev in kept_vehicles):
            kept_vehicles.append(v)
    return kept_vehicles, others


def _find_rider_for_motorcycle(moto_box, persons):
    mx1, my1, mx2, my2 = moto_box
    mw, mh = max(1.0, mx2 - mx1), max(1.0, my2 - my1)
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


def _make_violation(code: str, detail_text: str, evidence: dict) -> dict:
    meta = CN_TRAFFIC_RULES[code]
    return {
        "code": code,
        "title": meta["title"],
        "required_token": meta["required_token"],
        "law": meta["law"],
        "points": meta["points"],
        "reason": f"{detail_text}（依据：{meta['law']}，{meta['points']}）",
        "severity": meta["severity"],
        "evidence": evidence,
    }


def _format_vehicle_summary(motion_token: str, status: str, reasons: list[str]) -> str:
    m_zh = MOTION_LABEL_ZH.get(motion_token, "动静待复核")
    prefix = f"状态：{m_zh} ({motion_token})"
    if status == "violation" and reasons:
        return f"{prefix} ｜ 违规原因：" + "；".join(reasons)
    if status == "uncertain" and reasons:
        return f"{prefix} ｜ 待复核：" + "；".join(reasons)
    return f"{prefix} ｜ 未检出明显交通违规"


def analyze_traffic_violations(
    image,
    detections,
    *,
    yellow_lines=None,
    image_size=None,
    motion_overrides: dict[int, MotionStateToken | str] | None = None,
    vlm=None,
):
    """Two-stage traffic violation analyzer: Motion-State Token -> Chinese Traffic Regulations."""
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
    motion_overrides = motion_overrides or {}

    vehicle_results = []
    for idx, v in enumerate(vehicles, 1):
        v_box = [float(x) for x in v["bbox"]]
        vw = max(1.0, v_box[2] - v_box[0])
        vh = max(1.0, v_box[3] - v_box[1])
        foot = vehicle_foot_box(v_box)
        foot_area = max(1e-9, area(foot))
        vcx, _ = box_center(v_box)
        v_type = v["label"]
        v_zh = VEHICLE_ZH.get(v_type, v_type)

        rider = _find_rider_for_motorcycle(v_box, persons) if v_type in ("motorcycle", "bicycle") else None

        # Stage 1: Obtain explicit Motion-State Token (<STATE_STATIC> / <STATE_MOVING> / <STATE_UNCERTAIN>)
        override = motion_overrides.get(idx)
        if isinstance(override, MotionStateToken):
            m_tok = override
        elif isinstance(override, str) and override in MOTION_LABEL_ZH:
            m_tok = MotionStateToken(
                token=override,
                label_zh=MOTION_LABEL_ZH[override],
                prob_moving=0.95 if override == TOKEN_MOVING else (0.05 if override == TOKEN_STATIC else 0.5),
                prob_static=0.95 if override == TOKEN_STATIC else (0.05 if override == TOKEN_MOVING else 0.5),
                source="override",
                cues=["外部动静状态指定"],
            )
        else:
            m_tok = estimate_image_motion_token(
                image,
                v_box,
                v_type,
                others,
                image_size=(img_w, img_h),
                has_rider=(rider is not None) if v_type in ("motorcycle", "bicycle") else None,
                vlm=vlm,
            )

        # Stage 2: Collect raw rule candidates, then gate strictly by Motion-State Token
        raw_candidates: list[dict] = []
        uncertain_notes: list[str] = []

        # --- Static / Parking Candidate Cues ---
        on_crosswalk = False
        for cw in crosswalks:
            ov = intersection(foot, cw["bbox"]) / foot_area
            if ov >= 0.28:
                on_crosswalk = True
                pct = min(100, int(round(ov * 100)))
                raw_candidates.append(_make_violation(
                    "crosswalk_blocking",
                    f"违规占用人行横道/斑马线停放（车底压占约 {pct}%）",
                    {"overlap_ratio": round(ov, 3)},
                ))
                break

        if v_type in MOTOR_VEHICLE_LABELS:
            for sw in sidewalks:
                ov = intersection(foot, sw["bbox"]) / foot_area
                if ov >= 0.45:
                    pct = min(100, int(round(ov * 100)))
                    raw_candidates.append(_make_violation(
                        "sidewalk_parking",
                        f"机动车违规停放在人行道区域（占压约 {pct}%）",
                        {"overlap_ratio": round(ov, 3)},
                    ))
                    break

            for sign in no_parking_signs:
                scx, scy = box_center(sign["bbox"])
                if abs(scx - vcx) <= max(1.25 * vw, 110.0) and scy <= v_box[3] + 0.35 * vh:
                    raw_candidates.append(_make_violation(
                        "no_parking_zone",
                        "在设有禁停标志的路段违规停放",
                        {"sign_bbox": sign["bbox"]},
                    ))
                    break

            for hyd in fire_hydrants:
                hcx, hcy = box_center(hyd["bbox"])
                if abs(hcx - vcx) <= max(1.15 * vw, 95.0) and abs(hcy - v_box[3]) <= max(0.85 * vh, 80.0):
                    raw_candidates.append(_make_violation(
                        "fire_hydrant_blocking",
                        "紧邻消防栓30米禁停范围内违规停放",
                        {"hydrant_bbox": hyd["bbox"]},
                    ))
                    break

        # --- Dynamic / Driving Candidate Cues ---
        if red_lights and v_type in MOTOR_VEHICLE_LABELS:
            in_intersection_center = (
                0.15 * img_w <= vcx <= 0.85 * img_w
                and 0.38 * img_h <= v_box[3] <= 0.88 * img_h
                and vw * vh >= 0.008 * img_w * img_h
            )
            if on_crosswalk or (not crosswalks and in_intersection_center):
                raw_candidates.append(_make_violation(
                    "red_light_running",
                    "红灯亮起期间越线/驶入路口通行",
                    {"red_light_count": len(red_lights)},
                ))

        if v_type == "motorcycle" and rider is not None:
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
                    raw_candidates.append(_make_violation(
                        "rider_no_helmet",
                        "摩托车/电动车行驶中骑手未佩戴安全头盔",
                        {"rider_height_px": round(rh, 1)},
                    ))
                else:
                    uncertain_notes.append("骑手画面像素偏小，头盔佩戴状态待复核")

        if v_type in MOTOR_VEHICLE_LABELS and persons:
            for p in persons:
                pb = p["bbox"]
                pcx, _ = box_center(pb)
                ped_on_crosswalk = any(
                    intersection(pb, cw["bbox"]) / max(area(pb), 1e-9) >= 0.15 for cw in crosswalks
                )
                close_horiz = abs(pcx - vcx) <= 0.65 * vw + 0.5 * (pb[2] - pb[0])
                close_vert = abs(pb[3] - v_box[3]) <= 0.45 * vh
                if (on_crosswalk or ped_on_crosswalk) and close_horiz and close_vert:
                    raw_candidates.append(_make_violation(
                        "pedestrian_conflict",
                        "行经斑马线与行人距离过近，未按规定减速避让行人",
                        {"pedestrian_bbox": pb},
                    ))
                    break

        if v_type in MOTOR_VEHICLE_LABELS and yellow_lines:
            inner_l = v_box[0] + 0.18 * vw
            inner_r = v_box[2] - 0.18 * vw
            for seg in yellow_lines:
                lx = _line_x_at_y(seg, v_box[3] - 0.08 * vh)
                if lx is not None and inner_l <= lx <= inner_r:
                    raw_candidates.append(_make_violation(
                        "solid_line_crossing",
                        "行驶中底边跨骑道路黄色实线（压实线变道/越线）",
                        {"line_x": round(lx, 1)},
                    ))
                    break

        # Strict Motion-State Token Gating:
        # - Keep rules whose required_token matches m_tok.token.
        # - Discard rules that contradict m_tok.token (e.g. moving car passing a no-parking sign).
        # - If m_tok.token is <STATE_UNCERTAIN>, downgrade candidate violations to uncertain review.
        confirmed_violations = []
        for cand in raw_candidates:
            req = cand["required_token"]
            if m_tok.token == req:
                confirmed_violations.append(cand)
            elif m_tok.token == TOKEN_UNCERTAIN:
                uncertain_notes.append(f"疑似{cand['title']}（单图动静状态未确认，需复核）")

        if confirmed_violations:
            status = "violation"
            reasons = [item["reason"] for item in confirmed_violations]
        elif uncertain_notes:
            status = "uncertain"
            reasons = list(uncertain_notes)
        else:
            status = "compliant"
            reasons = []

        vehicle_results.append({
            "vehicle_id": idx,
            "label": v_type,
            "label_zh": v_zh,
            "bbox": [round(x, 2) for x in v_box],
            "score": round(float(v.get("score", 0.0)), 4),
            "motion_token": m_tok.token,
            "motion_label_zh": m_tok.label_zh,
            "motion_info": m_tok.to_dict(),
            "status": status,
            "violations": confirmed_violations,
            "raw_candidate_codes": [c["code"] for c in raw_candidates],
            "violation_reasons": reasons,
            "reason_summary": _format_vehicle_summary(m_tok.token, status, reasons),
        })

    violation_count = sum(v["status"] == "violation" for v in vehicle_results)
    uncertain_count = sum(v["status"] == "uncertain" for v in vehicle_results)
    compliant_count = sum(v["status"] == "compliant" for v in vehicle_results)

    return {
        "schema_version": 2,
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
    """Video-level physical Motion-State Token + dynamic Chinese traffic violation tracker."""

    def __init__(self, dwell_seconds: float = 3.0, wrong_way_min_seconds: float = 0.8):
        self.dwell_seconds = float(dwell_seconds)
        self.wrong_way_min_seconds = float(wrong_way_min_seconds)
        self.history: dict[str, deque] = {}
        self.confirmed_violations: dict[str, dict[str, dict]] = {}

    def update(self, tracked_vehicles: list[dict], timestamp: float, image_size: tuple[int, int]):
        """Compute physical video motion tokens (<STATE_STATIC>/<STATE_MOVING>) and update violations."""
        img_w, img_h = max(1, image_size[0]), max(1, image_size[1])
        diag = math.hypot(img_w, img_h)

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
                disp = math.hypot(dx, dy)
                velocities[tid] = (dx, dy, disp / dt, disp, dt)

        moving_vecs = []
        min_move_speed = 0.025 * diag
        for tid, (dx, dy, speed, disp, dt) in velocities.items():
            if dt >= 0.4 and speed >= min_move_speed:
                norm = max(1e-6, disp)
                moving_vecs.append((dx / norm, dy / norm))

        flow_vec = None
        if len(moving_vecs) >= 3:
            mx = sum(v[0] for v in moving_vecs) / len(moving_vecs)
            my = sum(v[1] for v in moving_vecs) / len(moving_vecs)
            coherence = math.hypot(mx, my)
            if coherence >= 0.45:
                flow_vec = (mx / coherence, my / coherence)

        for item in tracked_vehicles:
            tid = str(item["track_id"])
            vel = velocities.get(tid)
            if vel is not None:
                dx, dy, speed, disp, dt = vel
                m_tok = estimate_video_motion_token(speed / diag, disp / img_w, dt)
            else:
                m_tok = MotionStateToken(
                    token=item.get("motion_token", TOKEN_UNCERTAIN),
                    label_zh=MOTION_LABEL_ZH.get(item.get("motion_token", TOKEN_UNCERTAIN), "动静待复核"),
                    prob_moving=0.5,
                    prob_static=0.5,
                    source="video_init",
                    cues=["首帧初始化"],
                )

            item["motion_token"] = m_tok.token
            item["motion_label_zh"] = m_tok.label_zh
            item["motion_info"] = m_tok.to_dict()

            # Re-filter frame-level violations using physical video motion token
            extra = [
                v for v in (item.get("violations") or [])
                if v.get("required_token") in (None, m_tok.token) or m_tok.token == TOKEN_UNCERTAIN
            ]
            existing_codes = {v["code"] for v in extra}

            # Dynamic Rule A: Wrong-way driving (requires <STATE_MOVING>)
            if m_tok.token == TOKEN_MOVING and flow_vec is not None and vel is not None:
                dx, dy, speed, disp, dt = vel
                if dt >= self.wrong_way_min_seconds and speed >= min_move_speed:
                    norm = max(1e-6, disp)
                    cos_sim = (dx / norm) * flow_vec[0] + (dy / norm) * flow_vec[1]
                    if cos_sim < -0.70 and "wrong_way" not in existing_codes:
                        extra.append(_make_violation(
                            "wrong_way",
                            "疑似逆向行驶（持续行驶方向与主车流方向相反）",
                            {"cos_similarity": round(cos_sim, 3), "duration_sec": round(dt, 2)},
                        ))
                        existing_codes.add("wrong_way")

            # Dynamic Rule B: Illegal prolonged stopping / dwell (requires <STATE_STATIC>)
            if m_tok.token == TOKEN_STATIC and vel is not None:
                dx, dy, speed, disp, dt = vel
                in_restricted = bool(existing_codes & {"crosswalk_blocking", "sidewalk_parking", "no_parking_zone", "fire_hydrant_blocking"})
                if dt >= self.dwell_seconds and in_restricted and "illegal_stop_dwell" not in existing_codes:
                    extra.append(_make_violation(
                        "illegal_stop_dwell",
                        f"禁停/斑马线/人行道区域违规长时间停放（已滞留 {dt:.1f} 秒）",
                        {"dwell_seconds": round(dt, 2)},
                    ))
                    existing_codes.add("illegal_stop_dwell")

            track_cache = self.confirmed_violations.setdefault(tid, {})
            for v in extra:
                track_cache[v["code"]] = v

            merged = list(track_cache.values())
            item["violations"] = merged
            if merged:
                item["status"] = "violation"
                item["violation_reasons"] = [v["reason"] for v in merged]
            elif item.get("status") != "uncertain":
                item["status"] = "compliant"
                item["violation_reasons"] = []
            item["reason_summary"] = _format_vehicle_summary(
                m_tok.token, item.get("status", "compliant"), item.get("violation_reasons", [])
            )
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
        short_tag = v["violations"][0]["title"] if v.get("violations") else v.get("motion_label_zh", STATE_ZH.get(state, ""))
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
    """Build a concise Chinese summary report including motion-state tokens and legal basis."""
    tr = traffic_report or {}
    total = tr.get("total_vehicles", 0)
    viol = tr.get("violation_count", 0)
    unc = tr.get("uncertain_count", 0)
    comp = tr.get("compliant_count", 0)
    lines = [
        "==========违规车辆检测摘要（静动Token + 中国交规）==========",
        f"检出车辆：{total} 辆 ｜ 违规车辆：{viol} 辆 ｜ 待复核：{unc} 辆 ｜ 未见明显违规：{comp} 辆",
    ]
    for v in tr.get("vehicle_results", []):
        m_tag = f"{v.get('motion_label_zh', '动静待复核')} {v.get('motion_token', TOKEN_UNCERTAIN)}"
        if v["status"] == "violation":
            lines.append(f"- 违规车辆 #{v['vehicle_id']}（{v['label_zh']} · {m_tag}）：{'；'.join(v['violation_reasons'])}")
        elif v["status"] == "uncertain":
            lines.append(f"- 待复核车辆 #{v['vehicle_id']}（{v['label_zh']} · {m_tag}）：{'；'.join(v['violation_reasons'])}")
    if total == 0:
        lines.append("当前画面未检出明确车辆目标。")
    elif viol == 0 and unc == 0:
        lines.append("当前画面未检出明显违规车辆。")
    return "\n".join(lines)
