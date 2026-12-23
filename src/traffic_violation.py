"""Zero-Shot All-Vehicle & Violation Recognition Engine (Low-Altitude Aerial + Street Views).

0 custom trained branch models — 100% generalist zero-shot architecture:
1. Batched dual-grid SAHI zero-shot vehicle recall (`detect_all_vehicles_zeroshot`):
   Recovers all small/dense overhead & distant vehicles (e.g. 55+ cars in low-altitude
   drone views) while filtering tree crowns, cast shadows, and translucent cart shelters.
2. Two-stage Motion-State Token (`<STATE_STATIC>` / `<STATE_MOVING>` / `<STATE_UNCERTAIN>`)
   + Chinese Traffic & Parking Regulation rules covering BOTH low-altitude overhead views
   (占用通道违停 / 越位占道 / 压车位线 / 压禁停线 / 斜停越位) and street/video views
   (人行道违停 / 斑马线违停 / 禁停区违停 / 消防栓违停 / 闯红灯 / 压黄实线 / 未礼让行人 / 骑行未戴头盔 / 逆向行驶).
3. Concise hover tooltip signals (e.g. `违规：占用通道违停（静态）`, `违规：闯红灯（动态）`).
"""
from __future__ import annotations

import math
from collections import deque

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision.ops import nms

from src.focus_enhancer import sahi_slice_regions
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

TRAFFIC_VEHICLE_PROMPT = "car. suv. van. truck. bus. motorcycle. bicycle."
AERIAL_TILE_VEHICLE_PROMPT = "car. suv. van. truck. bus."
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

MOTION_SHORT_ZH = {
    TOKEN_STATIC: "静态",
    TOKEN_MOVING: "动态",
    TOKEN_UNCERTAIN: "待确认",
}

STATE_ZH = {
    "violation": "违规",
    "uncertain": "待复核",
    "compliant": "正常",
}

STATE_COLORS = {
    "violation": "#EF4444",
    "uncertain": "#F1B543",
    "compliant": "#24E3A4",
}

# Official Chinese Traffic Regulations Registry (concise display title + legal metadata)
CN_TRAFFIC_RULES = {
    # Street / general static parking violations
    "sidewalk_parking": {
        "required_token": TOKEN_STATIC,
        "title": "人行道违停",
        "law": "《道路交通安全法》第56条",
        "severity": "high",
    },
    "crosswalk_blocking": {
        "required_token": TOKEN_STATIC,
        "title": "斑马线违停",
        "law": "《道路交通安全法实施条例》第63条",
        "severity": "high",
    },
    "no_parking_zone": {
        "required_token": TOKEN_STATIC,
        "title": "禁停区违停",
        "law": "《道路交通安全法实施条例》第63条",
        "severity": "medium",
    },
    "fire_hydrant_blocking": {
        "required_token": TOKEN_STATIC,
        "title": "消防栓旁违停",
        "law": "《道路交通安全法实施条例》第63条",
        "severity": "high",
    },
    "illegal_stop_dwell": {
        "required_token": TOKEN_STATIC,
        "title": "长时间违停",
        "law": "《道路交通安全法实施条例》第63条",
        "severity": "high",
    },
    # Low-altitude / overhead parking & channel violations
    "aisle_blocking": {
        "required_token": TOKEN_STATIC,
        "title": "占用通道违停",
        "law": "《道路交通安全法》第56条",
        "severity": "high",
    },
    "inter_column_blocking": {
        "required_token": TOKEN_STATIC,
        "title": "越位占道停放",
        "law": "《道路交通安全法》第56条",
        "severity": "high",
    },
    "parking_line_straddling": {
        "required_token": TOKEN_STATIC,
        "title": "压车位线跨位",
        "law": "《道路交通安全法》第56条",
        "severity": "medium",
    },
    "hatched_zone_parking": {
        "required_token": TOKEN_STATIC,
        "title": "压导流禁停线",
        "law": "《道路交通安全法》第38条",
        "severity": "high",
    },
    "crooked_parking": {
        "required_token": TOKEN_STATIC,
        "title": "斜停越位",
        "law": "《道路交通安全法》第56条",
        "severity": "medium",
    },
    # Dynamic driving violations
    "red_light_running": {
        "required_token": TOKEN_MOVING,
        "title": "闯红灯",
        "law": "《道路交通安全法》第38条（记6分）",
        "severity": "high",
    },
    "solid_line_crossing": {
        "required_token": TOKEN_MOVING,
        "title": "压黄实线",
        "law": "《道路交通安全法》第38条（记1分）",
        "severity": "medium",
    },
    "pedestrian_conflict": {
        "required_token": TOKEN_MOVING,
        "title": "未礼让行人",
        "law": "《道路交通安全法》第47条（记1分）",
        "severity": "high",
    },
    "rider_no_helmet": {
        "required_token": TOKEN_MOVING,
        "title": "骑行未戴头盔",
        "law": "《道路交通安全法》第51条",
        "severity": "high",
    },
    "wrong_way": {
        "required_token": TOKEN_MOVING,
        "title": "逆向行驶",
        "law": "《道路交通安全法》第35条（记3/12分）",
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
    x1, y1, x2, y2 = (float(v) for v in bbox)
    h = max(1.0, y2 - y1)
    return [x1, y2 - 0.28 * h, x2, y2]


def detect_all_vehicles_zeroshot(
    detector,
    image: Image.Image,
    threshold: float = 0.25,
    text_threshold: float = 0.20,
    allow_tiling: bool = True,
) -> list[dict]:
    """Zero-shot high-recall vehicle detector for both low-altitude aerial & street images."""
    w, h = image.size
    boxes_all: list[list[float]] = []
    scores_all: list[float] = []
    labels_all: list[str] = []

    # 1. Global pass
    if hasattr(detector, "predict_batch_crops"):
        global_raw = detector.predict_batch_crops(
            [image],
            TRAFFIC_VEHICLE_PROMPT,
            threshold=max(0.16, float(threshold) * 0.72),
            text_threshold=max(0.14, float(text_threshold) * 0.75),
            shortest_edge=720,
            longest_edge=1280,
            batch_size=1,
        )[0]
    else:
        global_raw, _ = detector.predict(
            image_path=image,
            text_prompt=TRAFFIC_VEHICLE_PROMPT,
            threshold=max(0.16, float(threshold) * 0.72),
            text_threshold=float(text_threshold),
            small_objects=False,
        )

    global_cars = []
    for d in global_raw:
        mv = normalize_traffic_label(d.get("label", ""))
        if mv in VEHICLE_LABELS:
            bx = d["bbox"]
            if (bx[2] - bx[0]) >= 12 and (bx[3] - bx[1]) >= 9:
                global_cars.append((bx, float(d["score"]), mv))

    need_tiling = bool(allow_tiling) and min(w, h) >= 360
    if need_tiling and global_cars:
        sides = [max(b[2] - b[0], b[3] - b[1]) for b, _, _ in global_cars]
        med_side = float(np.median(sides))
        max_side = float(max(sides))
        # Close-up street view: even 1-2 large foreground cars (>18% of short side) do not need 260px aerial slicing
        if med_side > 0.14 * min(w, h) or (len(global_cars) < 3 and max_side > 0.18 * min(w, h)):
            need_tiling = False

    for bx, sc, mv in global_cars:
        boxes_all.append(list(bx))
        scores_all.append(sc)
        labels_all.append(mv)

    # 2. Dual-grid overlapping SAHI slicing for low-altitude aerial / distant small vehicles
    if need_tiling:
        on_cuda = str(getattr(detector, "device", "cpu")).startswith("cuda")
        slices_fine = sahi_slice_regions(w, h, slice_size=260, overlap_ratio=0.28 if on_cuda else 0.22, max_slices=24 if on_cuda else 18)
        slices_mid = sahi_slice_regions(w, h, slice_size=390, overlap_ratio=0.25 if on_cuda else 0.20, max_slices=12 if on_cuda else 6)
        all_slices = slices_fine + slices_mid
        tile_imgs = [image.crop(reg) for reg in all_slices]
        tile_thr = max(0.205, float(threshold) * 0.76)

        if hasattr(detector, "predict_batch_crops"):
            b_sz = 8 if on_cuda else 1
            tile_outputs = detector.predict_batch_crops(
                tile_imgs,
                AERIAL_TILE_VEHICLE_PROMPT,
                threshold=tile_thr,
                text_threshold=0.14,
                shortest_edge=512,
                longest_edge=768,
                batch_size=b_sz,
            )
        else:
            tile_outputs = [
                detector.predict(t_im, AERIAL_TILE_VEHICLE_PROMPT, threshold=tile_thr, text_threshold=0.14, small_objects=False)[0]
                for t_im in tile_imgs
            ]

        for (sx1, sy1, sx2, sy2), t_dets in zip(all_slices, tile_outputs):
            tw, th = sx2 - sx1, sy2 - sy1
            for d in t_dets:
                mv = normalize_traffic_label(d.get("label", ""))
                if mv not in VEHICLE_LABELS:
                    continue
                bx1, by1, bx2, by2 = d["bbox"]
                bw, bh = bx2 - bx1, by2 - by1
                if bw < 12 or bh < 9 or bw > tw * 0.72 or bh > th * 0.72:
                    continue
                if max(bw, bh) / max(1.0, min(bw, bh)) > 2.85:
                    continue
                if ((sx1 > 0 and bx1 <= 1.5) or (sy1 > 0 and by1 <= 1.5)
                        or (sx2 < w and bx2 >= tw - 1.5) or (sy2 < h and by2 >= th - 1.5)):
                    if min(bw, bh) < 12:
                        continue
                boxes_all.append([bx1 + sx1, by1 + sy1, bx2 + sx1, by2 + sy1])
                scores_all.append(float(d["score"]))
                labels_all.append(mv)

    if not boxes_all:
        return []

    # 3. Dense low-altitude aerial outlier rejection (median car-scale consensus + tree/shadow/shed filter)
    areas = np.array([(b[2] - b[0]) * (b[3] - b[1]) for b in boxes_all], dtype=np.float32)
    med_area = float(np.median(areas))
    is_aerial_dense = len(boxes_all) >= 18 and med_area < 0.0045 * (w * h)

    arr = np.asarray(image)
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    local_bg = cv2.GaussianBlur(gray, (31, 31), 0)
    white_bright = ((gray.astype(np.int16) - local_bg.astype(np.int16)) >= 36) & (gray >= 165)
    hatched_band = cv2.boxFilter(white_bright.astype(np.float32), -1, (25, 13)) > 0.27
    hatched_rows = hatched_band.mean(axis=1) > 0.25

    valid_idx = []
    for i, (b, sc) in enumerate(zip(boxes_all, scores_all)):
        if is_aerial_dense:
            if areas[i] > 2.15 * med_area or areas[i] < 0.35 * med_area:
                continue
            x1, y1, x2, y2 = b
            bw, bh = x2 - x1, y2 - y1
            ix1, iy1 = max(0, int(round(x1))), max(0, int(round(y1)))
            ix2, iy2 = min(w, int(round(x2))), min(h, int(round(y2)))
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            phsv = hsv[iy1:iy2, ix1:ix2]
            pgray = gray[iy1:iy2, ix1:ix2]
            # Reject green tree/bush crowns
            if float(((phsv[:, :, 0] >= 32) & (phsv[:, :, 0] <= 88) & (phsv[:, :, 1] >= 48)).mean()) > 0.25:
                continue
            # Reject boxes on continuous hatched divider roofs/shadows at low score
            if hatched_rows[min(h - 1, int(round((y1 + y2) * 0.5)))] and sc < 0.30:
                continue
            # Reject translucent shopping-cart shelters sitting over white grid lines
            wr = float(white_bright[iy1:iy2, ix1:ix2].mean())
            if (wr > 0.16 and float(np.median(pgray)) < 155.0 and sc < 0.32) or (
                bw > 34 and bw / max(1.0, bh) > 2.15 and sc < 0.34
            ):
                continue
            # Reject pure blue-gray cast shadows on asphalt
            prgb = arr[iy1:iy2, ix1:ix2]
            bmr = float(np.mean(prgb[:, :, 2].astype(float) - prgb[:, :, 0].astype(float)))
            if bmr > 51.5 and float(np.percentile(pgray, 95)) < 135.0 and sc < 0.23:
                continue
        valid_idx.append(i)

    if not valid_idx:
        return []

    bt = torch.tensor([boxes_all[i] for i in valid_idx], dtype=torch.float32)
    st = torch.tensor([scores_all[i] for i in valid_idx], dtype=torch.float32)
    lt = [labels_all[i] for i in valid_idx]
    keep = nms(bt, st, 0.35 if is_aerial_dense else 0.50).tolist()

    dedup = []
    ios_limit = 0.52 if is_aerial_dense else 0.78
    for k in keep:
        b = bt[k].tolist()
        a1 = (b[2] - b[0]) * (b[3] - b[1])
        if any(
            (max(0.0, min(b[2], prev["bbox"][2]) - max(b[0], prev["bbox"][0]))
             * max(0.0, min(b[3], prev["bbox"][3]) - max(b[1], prev["bbox"][1])))
            / max(1e-6, min(a1, (prev["bbox"][2] - prev["bbox"][0]) * (prev["bbox"][3] - prev["bbox"][1]))) > ios_limit
            for prev in dedup
        ):
            continue
        dedup.append({
            "label": lt[k],
            "score": round(float(st[k].item()), 4),
            "bbox": [round(float(x), 2) for x in b],
        })
    return dedup


def classify_traffic_light_color(image, bbox) -> str:
    if image is None:
        return "unknown"
    w, h = image.size
    x1, y1 = max(0, int(round(bbox[0]))), max(0, int(round(bbox[1])))
    x2, y2 = min(w, int(round(bbox[2]))), min(h, int(round(bbox[3])))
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


def _make_violation(code: str, evidence: dict | None = None) -> dict:
    meta = CN_TRAFFIC_RULES[code]
    return {
        "code": code,
        "title": meta["title"],
        "required_token": meta["required_token"],
        "law": meta["law"],
        "reason": meta["title"],
        "severity": meta["severity"],
        "evidence": evidence or {},
    }


def _format_concise_summary(motion_token: str, status: str, titles: list[str]) -> str:
    """Short, punchy hover signal (e.g. `违规：占用通道违停（静态）` or `正常（静态）`)."""
    m_short = MOTION_SHORT_ZH.get(motion_token, "待确认")
    if status == "violation" and titles:
        return f"违规：{'、'.join(dict.fromkeys(titles))}（{m_short}）"
    if status == "uncertain" and titles:
        return f"待复核：{'、'.join(dict.fromkeys(titles))}"
    return f"正常（{m_short}）"


def _detect_aerial_lot_violations(image: Image.Image, vehicles: list[dict]) -> dict[int, list[dict]] | None:
    """Zero-shot periodic stall-ladder & driving-aisle violation detector for low-altitude overhead views."""
    if image is None or len(vehicles) < 10:
        return None
    w, h = image.size
    widths = np.array([v["bbox"][2] - v["bbox"][0] for v in vehicles], dtype=np.float32)
    heights = np.array([v["bbox"][3] - v["bbox"][1] for v in vehicles], dtype=np.float32)
    med_w, med_h = float(np.median(widths)), float(np.median(heights))
    if (med_w * med_h) >= 0.005 * (w * h):
        return None  # Not a small-vehicle overhead / low-altitude scene

    arr = np.asarray(image.convert("RGB"))
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    local_bg = cv2.GaussianBlur(gray, (31, 31), 0)
    white_road = ((gray.astype(np.int16) - local_bg.astype(np.int16)) >= 24) & (gray >= 118)
    for v in vehicles:
        ix1, iy1, ix2, iy2 = (int(round(z)) for z in v["bbox"])
        white_road[max(0, iy1):min(h, iy2), max(0, ix1):min(w, ix2)] = False

    dense_zebra = cv2.boxFilter(white_road.astype(np.float32), -1, (19, 19)) > 0.20
    horiz_ticks = cv2.morphologyEx(white_road.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (13, 1)))
    thick_blobs = cv2.morphologyEx(white_road.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (6, 6)))
    pure_ticks = (horiz_ticks.astype(bool) & (~thick_blobs.astype(bool)) & (~dense_zebra)).astype(np.uint8)

    close_h = max(18, int(round(1.65 * med_h)))
    min_ladder_h = max(28, int(round(2.4 * med_h)))
    stall_ladders = cv2.morphologyEx(
        cv2.dilate(pure_ticks, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))),
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, close_h)),
    )
    stall_ladders = cv2.morphologyEx(
        stall_ladders,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (9, min_ladder_h)),
    )

    ladder_row_mean = stall_ladders.mean(axis=1)
    peak_ladder = float(ladder_row_mean.max())
    if peak_ladder < 0.055:
        return None  # No structured overhead parking stall grid present

    raw_bay_y = (ladder_row_mean >= max(0.045, 0.25 * peak_ladder)).astype(np.uint8)
    pad_y = max(10, int(round(0.85 * med_h)))
    bay_y_mask = cv2.dilate(raw_bay_y.reshape(-1, 1), np.ones((pad_y * 2 + 1, 1), np.uint8)).ravel().astype(bool)

    centers = np.array([[(v["bbox"][0] + v["bbox"][2]) * 0.5, (v["bbox"][1] + v["bbox"][3]) * 0.5] for v in vehicles])
    bay_x_score = stall_ladders.mean(axis=0)
    bay_car_xs = sorted(centers[i, 0] for i in range(len(vehicles)) if bay_y_mask[min(h - 1, max(0, int(round(centers[i, 1]))))])
    car_cols = []
    for xv in bay_car_xs:
        if not car_cols or abs(xv - np.mean(car_cols[-1])) > 0.55 * med_w:
            car_cols.append([xv])
        else:
            car_cols[-1].append(xv)
    full_col_centers = [float(np.mean(c)) for c in car_cols if len(c) >= 2]
    horiz_bays = float(np.mean(widths >= 1.15 * heights)) >= 0.65

    per_vehicle: dict[int, list[dict]] = {}
    for idx_zero, v in enumerate(vehicles):
        vid = idx_zero + 1
        x1, y1, x2, y2 = v["bbox"]
        cx, cy = centers[idx_zero]
        bw, bh = x2 - x1, y2 - y1
        cxi = min(w - 1, max(0, int(round(cx))))
        cyi = min(h - 1, max(0, int(round(cy))))
        viols: list[dict] = []

        if not bay_y_mask[cyi]:
            viols.append(_make_violation("aisle_blocking"))
        else:
            in_stall_x = (bay_x_score[cxi] >= 0.04) or any(abs(cx - cc) <= 0.54 * med_w for cc in full_col_centers)
            if not in_stall_x:
                viols.append(_make_violation("inter_column_blocking"))

        ix1, iy1 = max(0, int(round(x1))), max(0, int(round(y1)))
        ix2, iy2 = min(w, int(round(x2))), min(h, int(round(y2)))
        my0, my1 = int(round(y1 + 0.30 * bh)), int(round(y2 - 0.30 * bh))
        if not viols and my1 > my0 and ix1 >= 9 and ix2 <= w - 9:
            l_out = pure_ticks[my0:my1, ix1 - 8:ix1 - 1].mean(axis=1)
            r_out = pure_ticks[my0:my1, ix2 + 1:ix2 + 8].mean(axis=1)
            if float(np.max(np.minimum(l_out, r_out))) >= 0.45:
                viols.append(_make_violation("parking_line_straddling"))

        if not viols and horiz_bays and bh > bw * 1.75:
            viols.append(_make_violation("crooked_parking"))

        per_vehicle[vid] = viols
    return per_vehicle


def analyze_traffic_violations(
    image,
    detections,
    *,
    yellow_lines=None,
    image_size=None,
    motion_overrides: dict[int, MotionStateToken | str] | None = None,
    vlm=None,
):
    """Two-stage traffic violation analyzer supporting both low-altitude aerial & street views."""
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

    # Check if this is a low-altitude overhead structured parking / road scene
    aerial_map = _detect_aerial_lot_violations(image, vehicles)

    if yellow_lines is None and image is not None and aerial_map is None:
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

        # Stage 1: Motion-State Token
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
        elif aerial_map is not None:
            # In overhead parking lots, cars parked in stalls or stopped in aisles default to <STATE_STATIC>
            m_tok = MotionStateToken(
                token=TOKEN_STATIC,
                label_zh=MOTION_LABEL_ZH[TOKEN_STATIC],
                prob_moving=0.08,
                prob_static=0.92,
                source="aerial_overhead",
                cues=["低空俯视静态车辆"],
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

        raw_candidates: list[dict] = []
        uncertain_notes: list[str] = []

        if aerial_map is not None:
            raw_candidates.extend(aerial_map.get(idx, []))
        else:
            # --- Street Static / Parking Cues ---
            on_crosswalk = False
            for cw in crosswalks:
                ov = intersection(foot, cw["bbox"]) / foot_area
                if ov >= 0.28:
                    on_crosswalk = True
                    raw_candidates.append(_make_violation("crosswalk_blocking", {"overlap_ratio": round(ov, 3)}))
                    break

            if v_type in MOTOR_VEHICLE_LABELS:
                for sw in sidewalks:
                    ov = intersection(foot, sw["bbox"]) / foot_area
                    if ov >= 0.45:
                        raw_candidates.append(_make_violation("sidewalk_parking", {"overlap_ratio": round(ov, 3)}))
                        break

                for sign in no_parking_signs:
                    scx, scy = box_center(sign["bbox"])
                    if abs(scx - vcx) <= max(1.25 * vw, 110.0) and scy <= v_box[3] + 0.35 * vh:
                        raw_candidates.append(_make_violation("no_parking_zone", {"sign_bbox": sign["bbox"]}))
                        break

                for hyd in fire_hydrants:
                    hcx, hcy = box_center(hyd["bbox"])
                    if abs(hcx - vcx) <= max(1.15 * vw, 95.0) and abs(hcy - v_box[3]) <= max(0.85 * vh, 80.0):
                        raw_candidates.append(_make_violation("fire_hydrant_blocking", {"hydrant_bbox": hyd["bbox"]}))
                        break

            # --- Street Dynamic / Driving Cues ---
            if red_lights and v_type in MOTOR_VEHICLE_LABELS:
                in_intersection_center = (
                    0.15 * img_w <= vcx <= 0.85 * img_w
                    and 0.38 * img_h <= v_box[3] <= 0.88 * img_h
                    and vw * vh >= 0.008 * img_w * img_h
                )
                if on_crosswalk or (not crosswalks and in_intersection_center):
                    raw_candidates.append(_make_violation("red_light_running", {"red_light_count": len(red_lights)}))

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
                        raw_candidates.append(_make_violation("rider_no_helmet", {"rider_height_px": round(rh, 1)}))
                    else:
                        uncertain_notes.append("骑手头盔待复核")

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
                        raw_candidates.append(_make_violation("pedestrian_conflict", {"pedestrian_bbox": pb}))
                        break

            if v_type in MOTOR_VEHICLE_LABELS and yellow_lines:
                inner_l = v_box[0] + 0.18 * vw
                inner_r = v_box[2] - 0.18 * vw
                for seg in yellow_lines:
                    lx = _line_x_at_y(seg, v_box[3] - 0.08 * vh)
                    if lx is not None and inner_l <= lx <= inner_r:
                        raw_candidates.append(_make_violation("solid_line_crossing", {"line_x": round(lx, 1)}))
                        break

        # Strict Motion-State Token Gating
        confirmed_violations = []
        for cand in raw_candidates:
            req = cand["required_token"]
            if m_tok.token == req:
                confirmed_violations.append(cand)
            elif m_tok.token == TOKEN_UNCERTAIN:
                uncertain_notes.append(f"疑似{cand['title']}")

        if confirmed_violations:
            status = "violation"
            reasons = [item["title"] for item in confirmed_violations]
        elif uncertain_notes:
            status = "uncertain"
            reasons = list(dict.fromkeys(uncertain_notes))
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
            "reason_summary": _format_concise_summary(m_tok.token, status, reasons),
        })

    violation_count = sum(v["status"] == "violation" for v in vehicle_results)
    uncertain_count = sum(v["status"] == "uncertain" for v in vehicle_results)
    compliant_count = sum(v["status"] == "compliant" for v in vehicle_results)

    return {
        "schema_version": 3,
        "view_mode": "aerial_overhead" if aerial_map is not None else "street_level",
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

            extra = [
                v for v in (item.get("violations") or [])
                if v.get("required_token") in (None, m_tok.token) or m_tok.token == TOKEN_UNCERTAIN
            ]
            existing_codes = {v["code"] for v in extra}

            if m_tok.token == TOKEN_MOVING and flow_vec is not None and vel is not None:
                dx, dy, speed, disp, dt = vel
                if dt >= self.wrong_way_min_seconds and speed >= min_move_speed:
                    norm = max(1e-6, disp)
                    cos_sim = (dx / norm) * flow_vec[0] + (dy / norm) * flow_vec[1]
                    if cos_sim < -0.70 and "wrong_way" not in existing_codes:
                        extra.append(_make_violation("wrong_way", {"cos_similarity": round(cos_sim, 3)}))
                        existing_codes.add("wrong_way")

            if m_tok.token == TOKEN_STATIC and vel is not None:
                dx, dy, speed, disp, dt = vel
                in_restricted = bool(existing_codes & {
                    "crosswalk_blocking", "sidewalk_parking", "no_parking_zone",
                    "fire_hydrant_blocking", "aisle_blocking", "inter_column_blocking",
                })
                if dt >= self.dwell_seconds and in_restricted and "illegal_stop_dwell" not in existing_codes:
                    extra.append(_make_violation("illegal_stop_dwell", {"dwell_seconds": round(dt, 1)}))
                    existing_codes.add("illegal_stop_dwell")

            track_cache = self.confirmed_violations.setdefault(tid, {})
            for v in extra:
                track_cache[v["code"]] = v

            merged = list(track_cache.values())
            item["violations"] = merged
            if merged:
                item["status"] = "violation"
                item["violation_reasons"] = [v["title"] for v in merged]
            elif item.get("status") != "uncertain":
                item["status"] = "compliant"
                item["violation_reasons"] = []
            item["reason_summary"] = _format_concise_summary(
                m_tok.token, item.get("status", "compliant"), item.get("violation_reasons", [])
            )
        return tracked_vehicles


def _load_cjk_font(size: int):
    """Load a CJK-capable TrueType font on Windows/Linux/Colab; return (font, has_cjk)."""
    from pathlib import Path
    candidates = (
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/simsun.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    )
    for fp in candidates:
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size=size), True
            except Exception:
                continue
    return ImageFont.load_default(size=size), False


def draw_traffic_detections(image, traffic_report, save_path=None):
    """Draw clean color-coded vehicle boxes (red=violation, yellow=uncertain, green=compliant)."""
    result = image.copy()
    draw = ImageDraw.Draw(result)
    font, has_cjk = _load_cjk_font(max(11, min(17, image.width // 78)))
    occupied = []
    for v in (traffic_report or {}).get("vehicle_results", []):
        x1, y1, x2, y2 = v["bbox"]
        state = v.get("status", "compliant")
        color = STATE_COLORS.get(state, "#24E3A4")
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3 if state == "violation" else 2)
        if (x2 - x1) < 64 or (y2 - y1) < 48:
            continue
        if has_cjk:
            short_tag = v["violations"][0]["title"] if v.get("violations") else STATE_ZH.get(state, "")
            text = f"#{v['vehicle_id']} {short_tag}"
        else:
            ascii_tag = "VIOL" if state == "violation" else ("CHECK" if state == "uncertain" else "OK")
            text = f"#{v['vehicle_id']} {ascii_tag}"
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
    """Concise Chinese summary of detected vehicles and violations."""
    tr = traffic_report or {}
    total = tr.get("total_vehicles", 0)
    viol = tr.get("violation_count", 0)
    unc = tr.get("uncertain_count", 0)
    comp = tr.get("compliant_count", 0)
    lines = [
        f"检出车辆 {total} 辆 ｜ 违规 {viol} 辆 ｜ 待复核 {unc} 辆 ｜ 正常 {comp} 辆",
    ]
    for v in tr.get("vehicle_results", []):
        if v["status"] == "violation":
            lines.append(f"- #{v['vehicle_id']} {v['label_zh']}：{v['reason_summary']}")
        elif v["status"] == "uncertain":
            lines.append(f"- #{v['vehicle_id']} {v['label_zh']}：{v['reason_summary']}")
    return "\n".join(lines)
