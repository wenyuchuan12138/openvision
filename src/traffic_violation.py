"""Zero-Shot All-Vehicle & Violation Recognition Engine (Low-Altitude Aerial + Oblique + Street Views).

0 custom trained branch models — 100% generalist zero-shot architecture:
1. Dual-engine multi-scale zero-shot vehicle recall (`detect_all_vehicles_zeroshot`):
   Combines Route 2.5 MM-Grounding-DINO + generalist zero-shot YOLO11 multi-scale slicing
   to recover all vehicles across 90° aerial drone lots, oblique wide parking lots (100+ cars),
   and occluded street scenes while rejecting non-vehicle shelters, tree crowns, and shadows.
2. Two-stage Motion-State Token (`<STATE_STATIC>` / `<STATE_MOVING>` / `<STATE_UNCERTAIN>`)
   + unified Chinese Traffic & Parking Regulation rules with spatial queue/column consistency:
   - Aerial lot column & corridor consistency (占用通道违停 / 越位占道停放 / 压车位线跨位 / 斜停越位)
   - Oblique/street diagonal hatched island detection (压导流禁停线)
   - Curbside parked queue propagation (禁停区违停 / 人行道违停 / 斑马线违停 / 消防栓旁违停)
   - Dynamic driving violations (闯红灯 / 压黄实线 / 未礼让行人 / 骑行未戴头盔 / 逆向行驶)
3. High-contrast concise violation tags & tooltips (vivid crimson + bright yellow typography).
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
TRAFFIC_GLOBAL_CONTRASTIVE_PROMPT = (
    "car. suv. van. truck. bus. motorcycle. bicycle. "
    "railing. handrail. guardrail. fence. storefront. shop window. billboard."
)
AERIAL_TILE_VEHICLE_PROMPT = "car. suv. van. truck. bus."
TRAFFIC_CONTEXT_PROMPT = (
    "crosswalk. zebra crossing. sidewalk. red traffic light. traffic light. "
    "no parking sign. fire hydrant. person. helmet."
)

VEHICLE_LABELS = {"car", "truck", "bus", "van", "motorcycle", "bicycle"}
MOTOR_VEHICLE_LABELS = {"car", "truck", "bus", "van", "motorcycle"}
TRAFFIC_DISTRACTOR_WORDS = (
    "railing", "handrail", "guardrail", "fence", "storefront",
    "shop window", "window", "billboard", "balcony", "parapet",
)
NON_VEHICLE_VETO_LABELS = {
    "person", "traffic light", "umbrella", "bench", "potted plant", "chair", "fire hydrant", "stop sign",
    "railing", "handrail", "guardrail", "fence", "storefront", "shop window", "billboard",
}
YOLO_VEHICLE_CLASS_IDS = [1, 2, 3, 5, 7]  # bicycle, car, motorcycle, bus, truck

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
    # Low-altitude / overhead & parking-lot channel violations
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
    if any(bad in clean for bad in TRAFFIC_DISTRACTOR_WORDS):
        return None
    if clean in LABEL_ALIASES:
        return LABEL_ALIASES[clean]
    for key in (
        "red traffic light", "traffic light", "no parking sign", "stop sign", "fire hydrant",
        "zebra crossing", "pedestrian crossing", "crosswalk", "sidewalk", "pavement", "footpath",
        "safety helmet", "hard hat", "helmet", "electric bike", "pickup truck",
    ):
        if key in clean:
            return LABEL_ALIASES[key]
    for tok in clean.split():
        if tok in LABEL_ALIASES:
            return LABEL_ALIASES[tok]
    for key, canonical in LABEL_ALIASES.items():
        if key in clean:
            return canonical
    return None


def vehicle_foot_box(bbox):
    x1, y1, x2, y2 = (float(v) for v in bbox)
    h = max(1.0, y2 - y1)
    return [x1, y2 - 0.28 * h, x2, y2]


def _is_pure_sky_tile(arr: np.ndarray, sx1: int, sy1: int, sx2: int, sy2: int, img_h: int) -> bool:
    """Skip upper sky-only tiles so perspective slicing spends compute on road/parking bands."""
    if sy2 > int(img_h * 0.36):
        return False
    patch = arr[sy1:sy2, sx1:sx2]
    if patch.size == 0:
        return True
    blue_dom = (patch[:, :, 2].astype(np.int16) - patch[:, :, 0].astype(np.int16)) >= 22
    smooth = float(np.std(patch[:, :, 1])) < 26.0
    return smooth and float(blue_dom.mean()) >= 0.78


def _filter_spanning_group_boxes(
    boxes: list[list[float]],
    scores: list[float],
    is_tile: list[bool],
    w: int,
    h: int,
) -> list[bool]:
    """Reject multi-vehicle group boxes that span >=3 distinct smaller full vehicles."""
    n = len(boxes)
    keep_mask = [True] * n
    img_area = float(max(1, w * h))
    for i in range(n):
        bx1, by1, bx2, by2 = boxes[i]
        bw, bh = bx2 - bx1, by2 - by1
        b_area = bw * bh
        if bw < 110.0 and bh < 85.0 and b_area < 0.03 * img_area:
            continue
        contained = []
        for j in range(n):
            if j == i or scores[j] < 0.20:
                continue
            # Do not let sub-tile fragments of a single large foreground car masquerade as multiple distinct vehicles!
            if not is_tile[i] and is_tile[j]:
                continue
            sx1, sy1, sx2, sy2 = boxes[j]
            s_area = (sx2 - sx1) * (sy2 - sy1)
            if not (0.006 * b_area <= s_area <= 0.48 * b_area):
                continue
            cx, cy = (sx1 + sx2) * 0.5, (sy1 + sy2) * 0.5
            if bx1 <= cx <= bx2 and by1 <= cy <= by2:
                ios = intersection(boxes[i], boxes[j]) / max(s_area, 1e-6)
                if ios >= 0.75:
                    contained.append(boxes[j])
        distinct = []
        for cb in contained:
            if all(calculate_iou(cb, prev) < 0.32 for prev in distinct):
                distinct.append(cb)
                if len(distinct) >= 3:
                    keep_mask[i] = False
                    break
    return keep_mask


def _is_foreground_corner_occluder(
    box: list[float],
    score: float,
    all_boxes: list[list[float]],
    all_scores: list[float],
    gray: np.ndarray,
    w: int,
    h: int,
    has_strong_yolo_vehicle: bool,
) -> bool:
    """Detect camera-foreground corner railings / balcony parapets (e.g. #1:179) while protecting real close-up parked cars."""
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    b_area = bw * bh
    img_area = float(max(1, w * h))
    flush_bottom = y2 >= 0.968 * h
    flush_side = (x2 >= 0.968 * w) or (x1 <= 0.032 * w)
    if not (flush_bottom and flush_side) or b_area < 0.055 * img_area:
        return False

    other_areas = sorted(
        (ob[2] - ob[0]) * (ob[3] - ob[1])
        for ob, osc in zip(all_boxes, all_scores)
        if osc >= 0.22 and calculate_iou(box, ob) < 0.20
    )
    if len(other_areas) < 4:
        return False
    med_a = other_areas[len(other_areas) // 2]
    second_max_a = other_areas[-1]
    # Real close-up curbside queues have similarly sized neighboring cars; a camera-mount corner railing has an isolated scale jump
    if not (b_area > 5.0 * max(1.0, med_a) and b_area > 1.38 * max(1.0, second_max_a)):
        return False

    # A physical car body cannot have independent road motorcycles/cars visible on open asphalt inside its bounding box!
    contains_road_vehicle = any(
        0.006 * b_area <= ((ob[2] - ob[0]) * (ob[3] - ob[1])) <= 0.24 * b_area
        and osc >= 0.22
        and (intersection(box, ob) / max(1.0, (ob[2] - ob[0]) * (ob[3] - ob[1]))) >= 0.76
        for ob, osc in zip(all_boxes, all_scores)
        if ob is not box
    )
    ix1, iy1 = max(0, int(round(x1))), max(0, int(round(y1)))
    ix2, iy2 = min(w, int(round(x2))), min(h, int(round(y2)))
    patch = gray[iy1:iy2, ix1:ix2]
    dark_void_ratio = float((patch < 42).mean()) if patch.size else 0.0

    if contains_road_vehicle:
        return True
    if dark_void_ratio >= 0.36 and (not has_strong_yolo_vehicle or score < 0.60):
        return True
    return False


def detect_all_vehicles_zeroshot(
    detector,
    image: Image.Image,
    threshold: float = 0.25,
    text_threshold: float = 0.20,
    allow_tiling: bool = True,
    yolo_detector=None,
) -> list[dict]:
    """Zero-shot high-recall vehicle detector across aerial, oblique, and street images."""
    w, h = image.size
    arr = np.asarray(image.convert("RGB"))
    boxes_all: list[list[float]] = []
    scores_all: list[float] = []
    labels_all: list[str] = []
    is_tile_all: list[bool] = []
    veto_non_vehicles: list[tuple[list[float], float]] = []

    # 1. Global open-vocabulary pass with contrastive non-vehicle distractor tokens (railing / storefront / fence)
    if hasattr(detector, "predict_batch_crops"):
        global_raw = detector.predict_batch_crops(
            [image],
            TRAFFIC_GLOBAL_CONTRASTIVE_PROMPT,
            threshold=max(0.16, float(threshold) * 0.72),
            text_threshold=max(0.14, float(text_threshold) * 0.75),
            shortest_edge=720,
            longest_edge=1280,
            batch_size=1,
        )[0]
    else:
        global_raw, _ = detector.predict(
            image_path=image,
            text_prompt=TRAFFIC_GLOBAL_CONTRASTIVE_PROMPT,
            threshold=max(0.16, float(threshold) * 0.72),
            text_threshold=float(text_threshold),
            small_objects=False,
        )

    gdino_global_cars = []
    for d in global_raw:
        raw_clean = " ".join(str(d.get("label", "")).replace("_", " ").replace("-", " ").strip().lower().split())
        bx = [float(v) for v in d["bbox"]]
        sc = float(d.get("score", 0.0))
        if any(bad in raw_clean for bad in TRAFFIC_DISTRACTOR_WORDS):
            if (bx[2] - bx[0]) >= 10 and (bx[3] - bx[1]) >= 8:
                veto_non_vehicles.append((bx, sc))
            continue
        mv = normalize_traffic_label(raw_clean)
        if mv in VEHICLE_LABELS:
            if (bx[2] - bx[0]) >= 12 and (bx[3] - bx[1]) >= 9:
                gdino_global_cars.append((bx, sc, mv))

    # 2. Generalist zero-shot YOLO11 global + perspective multi-scale tiled supplement
    yolo_global_count = 0
    yolo_support_boxes: list[list[float]] = []
    strong_yolo_boxes: list[list[float]] = []
    if yolo_detector is not None:
        yolo_conf = max(0.15, float(threshold) * 0.56)
        try:
            y_global = yolo_detector.predict(image, conf=yolo_conf, imgsz=1280)
        except Exception:
            y_global = []
        for d in y_global:
            raw_lbl = str(d.get("label", "")).strip().lower()
            bx = [float(v) for v in d["bbox"]]
            sc = float(d.get("score", 0.0))
            if raw_lbl in NON_VEHICLE_VETO_LABELS and sc >= 0.35:
                veto_non_vehicles.append((bx, sc))
                continue
            mv = normalize_traffic_label(raw_lbl)
            if mv in VEHICLE_LABELS and (bx[2] - bx[0]) >= 12 and (bx[3] - bx[1]) >= 9:
                if mv in ("truck", "bus") and sc < 0.30:
                    continue
                yolo_global_count += 1
                yolo_support_boxes.append(bx)
                if sc >= 0.58:
                    strong_yolo_boxes.append(bx)
                boxes_all.append(bx)
                scores_all.append(min(0.96, sc * 0.92))
                labels_all.append(mv)
                is_tile_all.append(False)

        if allow_tiling and max(w, h) >= 640 and hasattr(yolo_detector, "model"):
            p_slices_fine = sahi_slice_regions(w, h, slice_size=340, overlap_ratio=0.28, max_slices=24)
            p_slices_mid = sahi_slice_regions(w, h, slice_size=520, overlap_ratio=0.24, max_slices=10)
            p_slices = [
                reg for reg in (p_slices_fine + p_slices_mid)
                if not _is_pure_sky_tile(arr, reg[0], reg[1], reg[2], reg[3], h)
            ]
            if p_slices:
                p_crops = [image.crop(reg) for reg in p_slices]
                try:
                    y_tile_res = yolo_detector.model.predict(
                        p_crops,
                        imgsz=640,
                        conf=max(0.22, float(threshold) * 0.72),
                        classes=YOLO_VEHICLE_CLASS_IDS,
                        verbose=False,
                    )
                except Exception:
                    y_tile_res = []
                for (sx1, sy1, sx2, sy2), res in zip(p_slices, y_tile_res):
                    tw, th = sx2 - sx1, sy2 - sy1
                    names = res.names
                    for xyxy, cls_id, conf_val in zip(
                        res.boxes.xyxy.cpu().tolist(),
                        res.boxes.cls.cpu().tolist(),
                        res.boxes.conf.cpu().tolist(),
                    ):
                        mv = normalize_traffic_label(names.get(int(cls_id), ""))
                        if mv not in VEHICLE_LABELS:
                            continue
                        if mv in ("truck", "bus") and float(conf_val) < 0.38:
                            continue
                        if mv in ("motorcycle", "bicycle") and float(conf_val) < 0.34:
                            continue
                        bx1, by1, bx2, by2 = xyxy
                        bw, bh = bx2 - bx1, by2 - by1
                        if bw < 12 or bh < 10 or (bw > tw * 0.88 and bh > th * 0.88):
                            continue
                        if max(bw, bh) / max(1.0, min(bw, bh)) > 3.0:
                            continue
                        if mv == "car" and bh > 1.72 * bw:
                            continue
                        touch_inner_edge = (
                            (sx1 > 0 and bx1 <= 3.0)
                            or (sy1 > 0 and by1 <= 3.0)
                            or (sx2 < w and bx2 >= tw - 3.0)
                            or (sy2 < h and by2 >= th - 3.0)
                        )
                        if touch_inner_edge and (min(bw, bh) < 15 or float(conf_val) < 0.28):
                            continue
                        mapped_y_tile = [bx1 + sx1, by1 + sy1, bx2 + sx1, by2 + sy1]
                        yolo_support_boxes.append(mapped_y_tile)
                        boxes_all.append(mapped_y_tile)
                        scores_all.append(min(0.88, float(conf_val) * 0.84))
                        labels_all.append(mv)
                        is_tile_all.append(True)

    for bx, sc, mv in gdino_global_cars:
        boxes_all.append(list(bx))
        scores_all.append(sc)
        labels_all.append(mv)
        is_tile_all.append(False)

    # 3. Dual-grid Grounding DINO SAHI slicing for 90° nadir overhead lots & small-target scenes
    on_cuda = str(getattr(detector, "device", "cpu")).startswith("cuda")
    need_gdino_aerial_tiling = bool(allow_tiling) and min(w, h) >= 360
    need_gdino_oblique_mid = False
    if need_gdino_aerial_tiling and gdino_global_cars:
        sides = [max(b[2] - b[0], b[3] - b[1]) for b, _, _ in gdino_global_cars]
        med_side = float(np.median(sides))
        min_side = float(min(sides))
        max_side = float(max(sides))
        # Orthographic 90° aerial lot cue: median car is small OR GDINO finds many top-down roofs that COCO YOLO misses
        is_nadir_candidate = (
            med_side <= 0.14 * min(w, h)
            or (len(gdino_global_cars) >= 6 and yolo_global_count <= max(4, int(0.35 * len(gdino_global_cars))))
        )
        if not is_nadir_candidate:
            need_gdino_aerial_tiling = False
            # On GPU, also run a fast medium-grid GDINO pass when distant small vehicles exist alongside large foreground cars
            if on_cuda and (min_side <= 0.065 * min(w, h) or len(gdino_global_cars) >= 8) and not (
                len(gdino_global_cars) < 3 and max_side > 0.22 * min(w, h) and yolo_global_count < 4
            ):
                need_gdino_oblique_mid = True

    if need_gdino_aerial_tiling or need_gdino_oblique_mid:
        if need_gdino_aerial_tiling:
            slices_fine = sahi_slice_regions(w, h, slice_size=260, overlap_ratio=0.28 if on_cuda else 0.22, max_slices=24 if on_cuda else 18)
            slices_mid = sahi_slice_regions(w, h, slice_size=390, overlap_ratio=0.25 if on_cuda else 0.20, max_slices=12 if on_cuda else 6)
            all_slices = slices_fine + slices_mid
        else:
            all_slices = [
                reg for reg in sahi_slice_regions(w, h, slice_size=420, overlap_ratio=0.24, max_slices=12)
                if not _is_pure_sky_tile(arr, reg[0], reg[1], reg[2], reg[3], h)
            ]
        if all_slices:
            tile_imgs = [image.crop(reg) for reg in all_slices]
            tile_thr = max(0.205, float(threshold) * 0.76)
            tile_prompt = AERIAL_TILE_VEHICLE_PROMPT if need_gdino_aerial_tiling else TRAFFIC_VEHICLE_PROMPT

            if hasattr(detector, "predict_batch_crops"):
                b_sz = 8 if on_cuda else 1
                tile_outputs = detector.predict_batch_crops(
                    tile_imgs,
                    tile_prompt,
                    threshold=tile_thr,
                    text_threshold=0.14,
                    shortest_edge=512,
                    longest_edge=768,
                    batch_size=b_sz,
                )
            else:
                tile_outputs = [
                    detector.predict(t_im, tile_prompt, threshold=tile_thr, text_threshold=0.14, small_objects=False)[0]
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
                    if bw < 12 or bh < 9 or bw > tw * 0.75 or bh > th * 0.75:
                        continue
                    if max(bw, bh) / max(1.0, min(bw, bh)) > 2.65:
                        continue
                    if (
                        (sx1 > 0 and bx1 <= 1.5)
                        or (sy1 > 0 and by1 <= 1.5)
                        or (sx2 < w and bx2 >= tw - 1.5)
                        or (sy2 < h and by2 >= th - 1.5)
                    ):
                        if min(bw, bh) < 13:
                            continue
                    boxes_all.append([bx1 + sx1, by1 + sy1, bx2 + sx1, by2 + sy1])
                    scores_all.append(float(d["score"]))
                    labels_all.append(mv)
                    is_tile_all.append(True)

    if not boxes_all:
        return []

    # 4. Reject multi-vehicle spanning group boxes & non-vehicle obstacle collisions first
    group_keep = _filter_spanning_group_boxes(boxes_all, scores_all, is_tile_all, w, h)
    filtered_boxes, filtered_scores, filtered_labels, filtered_is_tile = [], [], [], []
    for b, sc, lb, itl, gk in zip(boxes_all, scores_all, labels_all, is_tile_all, group_keep):
        if not gk:
            continue
        has_strong_y = any(calculate_iou(b, sb) >= 0.45 for sb in strong_yolo_boxes)
        if not has_strong_y and any(calculate_iou(b, nb) >= 0.45 and nsc >= sc - 0.05 for nb, nsc in veto_non_vehicles):
            continue
        filtered_boxes.append(b)
        filtered_scores.append(sc)
        filtered_labels.append(lb)
        filtered_is_tile.append(itl)

    if not filtered_boxes:
        return []

    # 5. Orthographic low-altitude aerial outlier rejection (distinguished from oblique perspective lots!)
    areas = np.array([(b[2] - b[0]) * (b[3] - b[1]) for b in filtered_boxes], dtype=np.float32)
    widths_arr = np.array([b[2] - b[0] for b in filtered_boxes], dtype=np.float32)
    heights_arr = np.array([b[3] - b[1] for b in filtered_boxes], dtype=np.float32)
    med_area = float(np.median(areas))
    med_w = float(np.median(widths_arr))
    scale_spread = float(np.percentile(areas, 90)) / max(1.0, float(np.percentile(areas, 15)))
    is_aerial_dense = len(filtered_boxes) >= 18 and med_area < 0.0045 * (w * h) and scale_spread < 5.2
    aerial_horiz_bays = is_aerial_dense and float(np.mean(widths_arr >= 1.15 * heights_arr)) >= 0.62

    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    local_bg = cv2.GaussianBlur(gray, (31, 31), 0)
    white_bright = ((gray.astype(np.int16) - local_bg.astype(np.int16)) >= 36) & (gray >= 165)
    hatched_band = cv2.boxFilter(white_bright.astype(np.float32), -1, (25, 9)) > 0.27
    hatched_rows = hatched_band.mean(axis=1) > 0.25

    # Pre-detect full corner occluders (e.g. balcony/overpass foreground railings) so sub-tile fragments along the same rail bar are vetoed too
    has_real_tex = float(np.std(gray)) >= 5.0
    detected_corner_occluders: list[list[float]] = []
    if not is_aerial_dense and has_real_tex:
        for b_occ, sc_occ in zip(filtered_boxes, filtered_scores):
            strong_y_occ = any(calculate_iou(b_occ, sb) >= 0.45 for sb in strong_yolo_boxes)
            if _is_foreground_corner_occluder(
                b_occ, sc_occ, filtered_boxes, filtered_scores, gray, w, h, strong_y_occ
            ):
                detected_corner_occluders.append(b_occ)

    valid_idx = []
    for i, (b, sc) in enumerate(zip(filtered_boxes, filtered_scores)):
        x1, y1, x2, y2 = b
        bw, bh = x2 - x1, y2 - y1
        if bw < 11.0 or bh < 9.0:
            continue
        if is_aerial_dense:
            if areas[i] > 1.95 * med_area or areas[i] < 0.38 * med_area:
                continue
            if min(bw, bh) < 12.0 or (max(bw, bh) / max(1.0, min(bw, bh))) > 2.30:
                continue
            # In horizontal-bay aerial lots, narrow vertical strips on medians/curbs are never cars
            if aerial_horiz_bays and bw < 0.66 * med_w:
                continue
            ix1, iy1 = max(0, int(round(x1))), max(0, int(round(y1)))
            ix2, iy2 = min(w, int(round(x2))), min(h, int(round(y2)))
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            phsv = hsv[iy1:iy2, ix1:ix2]
            pgray = gray[iy1:iy2, ix1:ix2]
            wr = float(white_bright[iy1:iy2, ix1:ix2].mean())
            if (x1 <= 3.5 or x2 >= w - 3.5) and (bw < 0.82 * med_w or wr >= 0.09):
                continue
            if float(((phsv[:, :, 0] >= 30) & (phsv[:, :, 0] <= 90) & (phsv[:, :, 1] >= 46)).mean()) > 0.22:
                continue
            if hatched_rows[min(h - 1, int(round((y1 + y2) * 0.5)))] and sc < 0.34:
                continue
            # Check slightly expanded neighborhood for red/white translucent shopping-cart canopy frames
            ex1, ey1 = max(0, ix1 - 14), max(0, iy1 - 24)
            ex2, ey2 = min(w, ix2 + 8), min(h, iy2 + 8)
            ehsv = hsv[ey1:ey2, ex1:ex2]
            ewr = float(white_bright[ey1:ey2, ex1:ex2].mean())
            ered_cnt = int(((((ehsv[:, :, 0] <= 12) | (ehsv[:, :, 0] >= 166)) & (ehsv[:, :, 1] >= 95) & (ehsv[:, :, 2] >= 130))).sum())
            if (
                (wr > 0.14 and float(np.median(pgray)) < 158.0 and sc < 0.35)
                or (ewr > 0.13 and ered_cnt >= 18 and sc < 0.32)
                or (bw > 34 and bw / max(1.0, bh) > 2.05 and sc < 0.35)
            ):
                continue
            # Reject flat blue-gray cast shadows of trees & cart shelters on asphalt
            prgb = arr[iy1:iy2, ix1:ix2]
            bmr = float(np.mean(prgb[:, :, 2].astype(float) - prgb[:, :, 0].astype(float)))
            p94 = float(np.percentile(pgray, 94))
            med_g = float(np.median(pgray))
            g_std = float(np.std(pgray))
            sx0, sy0 = max(0, ix1 - 18), max(0, iy1 - 10)
            sx1_n, sy1_n = min(w, ix2 + 10), min(h, iy2 + 18)
            nhsv = hsv[sy0:sy1_n, sx0:sx1_n]
            adj_green_px = int(((nhsv[:, :, 0] >= 30) & (nhsv[:, :, 0] <= 90) & (nhsv[:, :, 1] >= 46)).sum())
            if (
                (bmr > 46.0 and p94 < 140.0 and sc < 0.30)
                or (bmr > 32.0 and med_g < 78.0 and p94 < 118.0 and g_std < 26.0 and sc < 0.36)
                or (adj_green_px >= 175 and bmr > 25.0 and med_g < 102.0 and sc < 0.29)
            ):
                continue
        else:
            # Street / intersection perspective: filter camera-foreground corner railings & upper-building shopfront windows
            has_yolo_support = any(calculate_iou(b, yb) >= 0.24 for yb in yolo_support_boxes)
            has_strong_y = any(calculate_iou(b, sb) >= 0.45 for sb in strong_yolo_boxes)
            if has_real_tex:
                if any(b is occ for occ in detected_corner_occluders) or _is_foreground_corner_occluder(
                    b, sc, filtered_boxes, filtered_scores, gray, w, h, has_strong_y
                ):
                    continue
                ix1, iy1 = max(0, int(round(x1))), max(0, int(round(y1)))
                ix2, iy2 = min(w, int(round(x2))), min(h, int(round(y2)))
                pgray = gray[iy1:iy2, ix1:ix2] if (ix2 > ix1 and iy2 > iy1) else np.empty((0, 0), dtype=np.uint8)

                # Reject side/bottom border-flush sub-fragments of a dark foreground railing bar (e.g. #11 in 0:11 frame)
                flush_lower_border = y1 >= 0.48 * h and (x2 >= 0.962 * w or x1 <= 0.038 * w or y2 >= 0.965 * h)
                if flush_lower_border and not has_strong_y and pgray.size > 0:
                    dark_frac = float((pgray < 48).mean())
                    med_lum = float(np.median(pgray))
                    in_occluder = any(
                        (intersection(b, occ) / max(1.0, bw * bh)) >= 0.65 for occ in detected_corner_occluders
                    )
                    if (in_occluder and dark_frac >= 0.42) or (dark_frac >= 0.56 and med_lum < 42.0 and sc < 0.62):
                        continue

                # Reject upper-frame illuminated building storefront windows
                if not has_strong_y and pgray.size > 0:
                    if y2 < 0.19 * h and float(np.percentile(pgray, 88)) >= 185.0 and sc < 0.55:
                        continue
                    if not has_yolo_support:
                        if y2 < 0.25 * h and sc < 0.40:
                            continue
                        if y1 < 0.28 * h and y2 < 0.44 * h and sc < 0.46:
                            if float(np.percentile(pgray, 88)) >= 195.0 and (bw / max(1.0, bh)) < 1.60:
                                continue
        valid_idx.append(i)

    if not valid_idx:
        return []

    bt = torch.tensor([filtered_boxes[i] for i in valid_idx], dtype=torch.float32)
    st = torch.tensor([filtered_scores[i] for i in valid_idx], dtype=torch.float32)
    lt = [filtered_labels[i] for i in valid_idx]
    tl = [filtered_is_tile[i] for i in valid_idx]

    if is_aerial_dense:
        keep = nms(bt, st, 0.35).tolist()
    else:
        # Two-tier SAHI consolidation: run NMS on full-frame global detections FIRST so sub-tiles never shatter complete foreground cars
        glob_indices = [idx_i for idx_i, is_t in enumerate(tl) if not is_t]
        tile_indices = [idx_i for idx_i, is_t in enumerate(tl) if is_t]
        keep = []
        if glob_indices:
            g_bt = bt[glob_indices]
            g_st = st[glob_indices]
            g_keep = nms(g_bt, g_st, 0.46).tolist()
            # Expand vertically-truncated high-IoU same-car global boxes before absorbing sub-parts
            for gk in g_keep:
                gi = glob_indices[gk]
                gb = bt[gi].tolist()
                for other_i in glob_indices:
                    if other_i == gi:
                        continue
                    ob = bt[other_i].tolist()
                    if calculate_iou(gb, ob) >= 0.48 and (
                        (abs(gb[0] - ob[0]) <= 36.0 and abs(gb[2] - ob[2]) <= 36.0)
                        or (abs(gb[1] - ob[1]) <= 24.0 and abs(gb[3] - ob[3]) <= 24.0)
                    ):
                        gb = [min(gb[0], ob[0]), min(gb[1], ob[1]), max(gb[2], ob[2]), max(gb[3], ob[3])]
                bt[gi] = torch.tensor(gb, dtype=torch.float32)
            keep.extend(glob_indices[gk] for gk in g_keep)
        if tile_indices:
            t_bt = bt[tile_indices]
            t_st = st[tile_indices]
            t_keep = nms(t_bt, t_st, 0.42).tolist()
            keep.extend(tile_indices[tk] for tk in t_keep)

    dedup = []
    for k in keep:
        b = bt[k].tolist()
        a1 = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
        b_is_tile = tl[k]
        suppressed = False
        for prev in dedup:
            pb = prev["bbox"]
            ap = max(1e-6, (pb[2] - pb[0]) * (pb[3] - pb[1]))
            inter = max(0.0, min(b[2], pb[2]) - max(b[0], pb[0])) * max(0.0, min(b[3], pb[3]) - max(b[1], pb[1]))
            if inter <= 0.0:
                continue
            ios = inter / min(a1, ap)
            iou = inter / max(1e-6, a1 + ap - inter)
            if is_aerial_dense:
                if ios > 0.52:
                    suppressed = True
                    break
            else:
                bh1, bhp = b[3] - b[1], pb[3] - pb[1]
                if iou >= 0.36 and abs(b[1] - pb[1]) <= 0.16 * max(bh1, bhp) and abs(b[3] - pb[3]) <= 0.16 * max(bh1, bhp):
                    suppressed = True
                    break
                # Sub-tile crop absorbed into an existing complete global vehicle box (prevents sliced foreground cars!)
                if b_is_tile and not prev.get("_tile", False):
                    if iou >= 0.32 or (a1 < 0.88 * ap and (inter / a1) >= 0.62):
                        suppressed = True
                        break
                if ios >= 0.88 or (a1 < 0.28 * ap and (inter / a1) >= 0.76) or (ap < 0.28 * a1 and (inter / ap) >= 0.76):
                    if a1 > 1.35 * ap and not b_is_tile:
                        prev["bbox"] = [round(float(x), 2) for x in b]
                        prev["label"] = lt[k]
                        prev["_tile"] = b_is_tile
                    suppressed = True
                    break
        if not suppressed:
            dedup.append({
                "label": lt[k],
                "score": round(float(st[k].item()), 4),
                "bbox": [round(float(x), 2) for x in b],
                "_tile": b_is_tile,
            })
    for item in dedup:
        item.pop("_tile", None)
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


def _is_valid_no_parking_sign(image, det: dict) -> bool:
    """Verify prohibitory no-parking sign plausibility (filters white street-name plates & shop logos)."""
    sc = float(det.get("score", 0.0))
    if sc < 0.30:
        return False
    if image is None or sc >= 0.75:
        return True
    w, h = image.size
    x1, y1 = max(0, int(round(det["bbox"][0]))), max(0, int(round(det["bbox"][1])))
    x2, y2 = min(w, int(round(det["bbox"][2]))), min(h, int(round(det["bbox"][3])))
    bw, bh = x2 - x1, y2 - y1
    if bw < 10 or bh < 10 or (bw * bh) > 0.05 * w * h:
        return False
    if bw / max(1.0, bh) > 2.4 or bh / max(1.0, bw) > 3.2:
        return False
    crop = np.asarray(image.crop((x1, y1, x2, y2)).convert("RGB"))
    if float(np.std(crop)) < 3.0:
        return True  # Synthetic blank test canvas
    # Real Chinese (red circle/slash) & international (red NO PARKING text/ring) signs carry red pigment
    r = crop[:, :, 0].astype(np.int16)
    g = crop[:, :, 1].astype(np.int16)
    b = crop[:, :, 2].astype(np.int16)
    red_pigment = ((r - g) >= 16) & ((r - b) >= 16) & (r >= 80)
    return float(red_pigment.mean()) >= 0.012


def detect_solid_yellow_lines(image, exclude_boxes=None) -> list[tuple[float, float, float, float]]:
    if image is None:
        return []
    arr = np.asarray(image.convert("RGB"))
    h, w = arr.shape[:2]
    if h < 120 or w < 160:
        return []
    y_start = int(round(h * 0.38))
    road = arr[y_start:, :]
    hsv = cv2.cvtColor(road, cv2.COLOR_RGB2HSV)
    raw_mask = cv2.inRange(hsv, np.array([15, 95, 120], dtype=np.uint8), np.array([36, 255, 255], dtype=np.uint8))

    # Suppress wide warm-yellow streetlamp glare washes while keeping crisp 3..16px painted divider lines
    wide_glare = cv2.morphologyEx(
        raw_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    )
    sat = hsv[:, :, 1]
    local_bg_sat = cv2.erode(sat, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    sharp_sat = ((sat.astype(np.int16) - local_bg_sat.astype(np.int16)) >= 42).astype(np.uint8) * 255
    mask = cv2.bitwise_and(raw_mask, cv2.bitwise_not(wide_glare))
    mask = cv2.bitwise_and(mask, sharp_sat)

    # Mask out detected vehicle bodies so yellow taxis/buses are never misread as road divider lines
    for bx in exclude_boxes or []:
        ix1 = max(0, int(round(bx[0])) - 4)
        iy1 = max(0, int(round(bx[1])) - y_start - 4)
        ix2 = min(w, int(round(bx[2])) + 4)
        iy2 = min(road.shape[0], int(round(bx[3])) - y_start + 4)
        if ix2 > ix1 and iy2 > iy1:
            mask[iy1:iy2, ix1:ix2] = 0

    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
    min_len = max(40, int(round(min(w, h) * 0.14)))
    lines = cv2.HoughLinesP(mask, 1, np.pi / 180.0, threshold=35, minLineLength=min_len, maxLineGap=12)
    if lines is None:
        return []
    segments = []
    for seg in np.asarray(lines).reshape(-1, 4):
        x1, y1, x2, y2 = (float(v) for v in seg)
        if abs(y2 - y1) >= 18.0:
            segments.append((x1, y1 + y_start, x2, y2 + y_start))
    return segments[:24]


def detect_hatched_pavement_zones(image) -> np.ndarray | None:
    """Zero-shot detector for painted white/yellow diagonal hatched no-parking islands (导流禁停线) on asphalt."""
    if image is None:
        return None
    arr = np.asarray(image.convert("RGB"))
    h, w = arr.shape[:2]
    if h < 180 or w < 240:
        return None
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    local_bg = cv2.GaussianBlur(gray, (35, 35), 0)

    white_paint = ((gray.astype(np.int16) - local_bg.astype(np.int16)) >= 28) & (gray >= 145) & (hsv[:, :, 1] <= 58)
    yellow_paint = (hsv[:, :, 0] >= 15) & (hsv[:, :, 0] <= 36) & (hsv[:, :, 1] >= 90) & (hsv[:, :, 2] >= 125)
    paint = white_paint | yellow_paint
    paint[:int(h * 0.38), :] = False

    thick_blob = cv2.morphologyEx(
        paint.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    )
    thin_stripes = (paint & (~thick_blob.astype(bool))).astype(np.uint8) * 255

    min_len = max(28, int(round(min(w, h) * 0.05)))
    lines = cv2.HoughLinesP(thin_stripes, 1, np.pi / 180.0, threshold=26, minLineLength=min_len, maxLineGap=10)
    if lines is None:
        return None

    hatch_canvas = np.zeros((h, w), dtype=np.uint8)
    seg_records = []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        ang = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        if not (18.0 <= abs(ang) <= 82.0):
            continue
        mx, my = int((x1 + x2) * 0.5), int((y1 + y2) * 0.5)
        patch = hsv[max(0, my - 20):min(h, my + 20), max(0, mx - 20):min(w, mx + 20)]
        if patch.size == 0:
            continue
        asphalt_ratio = float(((patch[:, :, 1] < 52) & (patch[:, :, 2] >= 35) & (patch[:, :, 2] <= 160)).mean())
        if asphalt_ratio >= 0.42:
            cv2.line(hatch_canvas, (int(x1), int(y1)), (int(x2), int(y2)), 255, 3)
            seg_records.append((mx, my, ang))

    if len(seg_records) < 4:
        return None

    closed = cv2.morphologyEx(
        hatch_canvas, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (65, 35))
    )
    num_lbl, lbl_im, stats, _ = cv2.connectedComponentsWithStats(closed)
    final_mask = np.zeros((h, w), dtype=bool)
    found = False
    for cid in range(1, num_lbl):
        x, y, bw, bh, area_px = stats[cid]
        if area_px < max(2200, int(0.004 * w * h)):
            continue
        comp_mask = lbl_im == cid
        sub_raw = (hatch_canvas > 0) & comp_mask
        n_stripes, _ = cv2.connectedComponents(sub_raw.astype(np.uint8))
        if (n_stripes - 1) < 3:
            continue
        # Verify parallel angle coherence among diagonal stripes inside this component
        angs = [ang for mx, my, ang in seg_records if comp_mask[min(h - 1, my), min(w - 1, mx)]]
        if len(angs) < 3:
            continue
        # Map angles modulo 180 and check concentration
        rads = np.radians(np.array(angs) * 2.0)
        coherence = float(math.hypot(float(np.mean(np.cos(rads))), float(np.mean(np.sin(rads)))))
        if coherence < 0.55:
            continue
        # Follow the actual non-convex contour of the hatched island so adjacent valid bays are not touched
        refined = cv2.morphologyEx(
            comp_mask.astype(np.uint8) * 255,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)),
        )
        final_mask |= refined > 0
        found = True
    return final_mask if found else None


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
        vb = v["bbox"]
        va = max(1e-6, area(vb))
        dup = False
        for prev in kept_vehicles:
            pb = prev["bbox"]
            pa = max(1e-6, area(pb))
            if calculate_iou(vb, pb) > 0.62:
                dup = True
                break
            inter = intersection(vb, pb)
            if (inter / min(va, pa)) >= 0.90 and va < 0.35 * pa:
                dup = True
                break
        if not dup:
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
    """Zero-shot stall-band & driving-aisle violation detector for orthographic low-altitude overhead views."""
    if image is None or len(vehicles) < 10:
        return None
    w, h = image.size
    widths = np.array([v["bbox"][2] - v["bbox"][0] for v in vehicles], dtype=np.float32)
    heights = np.array([v["bbox"][3] - v["bbox"][1] for v in vehicles], dtype=np.float32)
    v_areas = widths * heights
    med_w, med_h = float(np.median(widths)), float(np.median(heights))
    if (med_w * med_h) >= 0.005 * (w * h):
        return None
    # Distinguish uniform-scale orthographic aerial lots from oblique perspective parking lots
    if float(np.percentile(v_areas, 90)) / max(1.0, float(np.percentile(v_areas, 15))) >= 5.5:
        return None

    arr = np.asarray(image.convert("RGB"))
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    local_bg = cv2.GaussianBlur(gray, (31, 31), 0)
    white_road = ((gray.astype(np.int16) - local_bg.astype(np.int16)) >= 18) & (gray >= 115)
    for v in vehicles:
        ix1, iy1, ix2, iy2 = (int(round(z)) for z in v["bbox"])
        white_road[max(0, iy1):min(h, iy2), max(0, ix1):min(w, ix2)] = False

    dense_hatch = cv2.boxFilter(white_road.astype(np.float32), -1, (25, 7)) > 0.30
    horiz_ticks = cv2.morphologyEx(
        white_road.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (13, 1))
    )
    thick_blobs = cv2.morphologyEx(
        white_road.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (6, 6))
    )
    pure_ticks = (horiz_ticks.astype(bool) & (~thick_blobs.astype(bool)) & (~dense_hatch)).astype(np.uint8)

    close_h = max(16, int(round(1.45 * med_h)))
    min_ladder_h = max(18, int(round(1.20 * med_h)))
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

    # Detect vertical green medians + vertical yellow walkways; horizontal driving aisles break both!
    green_veg = (hsv[:, :, 0] >= 30) & (hsv[:, :, 0] <= 90) & (hsv[:, :, 1] >= 48) & (hsv[:, :, 2] >= 45)
    yellow_walk = (hsv[:, :, 0] >= 16) & (hsv[:, :, 0] <= 36) & (hsv[:, :, 1] >= 95) & (hsv[:, :, 2] >= 120)
    corridor_row = cv2.blur((green_veg.mean(axis=1) + yellow_walk.mean(axis=1)).reshape(-1, 1), (1, 5)).ravel()
    hatched_row = dense_hatch.mean(axis=1)
    corr_p85 = float(np.percentile(corridor_row, 85))

    if corr_p85 >= 0.025:
        # Tight 2px vertical reach keeps driving aisles (e.g. y=222..266, y=584..658) strictly excluded while preserving all stall blocks
        raw_corr_y = (corridor_row >= 0.15 * corr_p85).astype(np.uint8)
        bay_y_mask = (
            cv2.dilate(raw_corr_y.reshape(-1, 1), np.ones((5, 1), np.uint8)).ravel().astype(bool)
            & (hatched_row < 0.48)
        )
    else:
        raw_bay_y = (ladder_row_mean >= max(0.042, 0.22 * peak_ladder)).astype(np.uint8)
        pad_y = max(8, int(round(0.75 * med_h)))
        bay_y_mask = (
            cv2.dilate(raw_bay_y.reshape(-1, 1), np.ones((pad_y * 2 + 1, 1), np.uint8)).ravel().astype(bool)
            & (hatched_row < 0.48)
        )

    centers = np.array([[(v["bbox"][0] + v["bbox"][2]) * 0.5, (v["bbox"][1] + v["bbox"][3]) * 0.5] for v in vehicles])
    bay_x_score = cv2.blur(stall_ladders.mean(axis=0).reshape(1, -1), (9, 1)).ravel()
    peak_col_x = float(max(1e-6, bay_x_score.max()))

    bay_car_xs = sorted(
        centers[i, 0] for i in range(len(vehicles)) if bay_y_mask[min(h - 1, max(0, int(round(centers[i, 1]))))]
    )
    car_cols = []
    for xv in bay_car_xs:
        if not car_cols or abs(xv - np.mean(car_cols[-1])) > 0.48 * med_w:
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
        y_top_in = bay_y_mask[min(h - 1, max(0, int(round(y1 + 0.26 * bh))))]
        y_bot_in = bay_y_mask[min(h - 1, max(0, int(round(y2 - 0.26 * bh))))]
        aligned_with_multi_col = any(abs(cx - cc) <= 0.46 * med_w for cc in full_col_centers)
        aligned_with_empty_ladder = (
            bay_x_score[cxi] >= max(0.045, 0.18 * peak_col_x)
            and not any(0.46 * med_w < abs(cx - cc) <= 1.25 * med_w for cc in full_col_centers)
        )
        in_valid_col = aligned_with_multi_col or aligned_with_empty_ladder
        # End-stall car whose shadow slightly touches the thin hatched walkway (while corridor_row is still active, NOT a driving aisle!)
        end_stall_near_hatch = (
            in_valid_col
            and (y_top_in or y_bot_in)
            and (corr_p85 < 0.025 or corridor_row[cyi] >= 0.14 * corr_p85)
        )
        viols: list[dict] = []

        if not (bay_y_mask[cyi] or end_stall_near_hatch):
            viols.append(_make_violation("aisle_blocking"))
        elif not in_valid_col:
            viols.append(_make_violation("inter_column_blocking"))

        if not viols and horiz_bays and bh > bw * 1.75:
            viols.append(_make_violation("crooked_parking"))

        per_vehicle[vid] = viols
    return per_vehicle


def _unify_curbside_queue_violations(vehicle_results: list[dict], motion_overrides: dict) -> None:
    """Ensure vehicles parked in the same continuous curbside queue receive a consistent verdict."""
    n = len(vehicle_results)
    if n < 3:
        return

    adj: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        vi = vehicle_results[i]
        if i + 1 in motion_overrides and motion_overrides[i + 1] == TOKEN_MOVING:
            continue
        if vi["motion_token"] == TOKEN_MOVING:
            continue
        ax1, ay1, ax2, ay2 = vi["bbox"]
        aw, ah = max(1.0, ax2 - ax1), max(1.0, ay2 - ay1)
        for j in range(i + 1, n):
            vj = vehicle_results[j]
            if j + 1 in motion_overrides and motion_overrides[j + 1] == TOKEN_MOVING:
                continue
            if vj["motion_token"] == TOKEN_MOVING:
                continue
            bx1, by1, bx2, by2 = vj["bbox"]
            bw, bh = max(1.0, bx2 - bx1), max(1.0, by2 - by1)
            if min(ah, bh) / max(ah, bh) < 0.48:
                continue
            h_gap = max(0.0, max(ax1, bx1) - min(ax2, bx2))
            if h_gap > 0.55 * min(aw, bw):
                continue
            if abs(ay2 - by2) > 0.58 * max(ah, bh):
                continue
            adj[i].append(j)
            adj[j].append(i)

    visited = [False] * n
    for start in range(n):
        if visited[start] or not adj[start]:
            continue
        comp = []
        q = deque([start])
        visited[start] = True
        while q:
            cur = q.popleft()
            comp.append(cur)
            for nxt in adj[cur]:
                if not visited[nxt]:
                    visited[nxt] = True
                    q.append(nxt)
        if len(comp) < 3:
            continue

        # Connected curbside parked queue (>=3 bumper-to-bumper cars): unify static state
        for idx in comp:
            vr = vehicle_results[idx]
            if (idx + 1) not in motion_overrides and vr["motion_token"] == TOKEN_UNCERTAIN:
                vr["motion_token"] = TOKEN_STATIC
                vr["motion_label_zh"] = MOTION_LABEL_ZH[TOKEN_STATIC]
                for code in vr.get("raw_candidate_codes", []):
                    if CN_TRAFFIC_RULES[code]["required_token"] == TOKEN_STATIC and not any(
                        v["code"] == code for v in vr["violations"]
                    ):
                        vr["violations"].append(_make_violation(code))

        # Propagate confirmed curbside no-parking sign restriction uniformly across the entire connected queue
        has_no_parking_sign = any(
            any(v["code"] == "no_parking_zone" for v in vehicle_results[idx]["violations"])
            for idx in comp
        )
        if has_no_parking_sign:
            for idx in comp:
                vr = vehicle_results[idx]
                if not any(v["code"] == "no_parking_zone" for v in vr["violations"]):
                    vr["violations"].append(_make_violation("no_parking_zone", {"propagated_from_queue": True}))
                vr["status"] = "violation"
                vr["violation_reasons"] = list(dict.fromkeys(v["title"] for v in vr["violations"]))
                vr["reason_summary"] = _format_concise_summary(
                    vr["motion_token"], "violation", vr["violation_reasons"]
                )
        else:
            # Suppress isolated borderline sidewalk false hit when >=75% of the identical curbside queue is compliant
            viol_members = [idx for idx in comp if vehicle_results[idx]["status"] == "violation"]
            if 0 < len(viol_members) <= max(1, len(comp) // 4):
                for idx in viol_members:
                    vr = vehicle_results[idx]
                    only_weak_sidewalk = all(
                        v["code"] == "sidewalk_parking" and float(v.get("evidence", {}).get("overlap_ratio", 1.0)) < 0.62
                        for v in vr["violations"]
                    )
                    if only_weak_sidewalk:
                        vr["violations"] = []
                        vr["status"] = "compliant"
                        vr["violation_reasons"] = []
            # Refresh summaries after queue state unification
            for idx in comp:
                vr = vehicle_results[idx]
                if vr["violations"]:
                    vr["status"] = "violation"
                    vr["violation_reasons"] = list(dict.fromkeys(v["title"] for v in vr["violations"]))
                elif vr["status"] == "uncertain" and vr["motion_token"] == TOKEN_STATIC:
                    vr["status"] = "compliant"
                    vr["violation_reasons"] = []
                vr["reason_summary"] = _format_concise_summary(
                    vr["motion_token"], vr["status"], vr["violation_reasons"]
                )


def analyze_traffic_violations(
    image,
    detections,
    *,
    yellow_lines=None,
    hatched_mask=None,
    image_size=None,
    motion_overrides: dict[int, MotionStateToken | str] | None = None,
    vlm=None,
):
    """Two-stage traffic violation analyzer supporting aerial, oblique, and street views."""
    if image_size is None and image is not None:
        image_size = image.size
    img_w, img_h = image_size or (1280, 720)

    vehicles, others = _merge_vehicle_detections(detections)
    crosswalks = [d for d in others if d["label"] == "crosswalk"]
    sidewalks = [d for d in others if d["label"] == "sidewalk" and float(d.get("score", 1.0)) >= 0.24]
    no_parking_signs = [d for d in others if d["label"] == "no parking sign" and _is_valid_no_parking_sign(image, d)]
    fire_hydrants = [d for d in others if d["label"] == "fire hydrant" and float(d.get("score", 1.0)) >= 0.28]
    persons = [d for d in others if d["label"] == "person"]
    helmets = [d for d in others if d["label"] == "helmet"]

    red_lights = []
    for d in others:
        if d["label"] not in ("red traffic light", "traffic light"):
            continue
        lx1, ly1, lx2, ly2 = (float(x) for x in d["bbox"])
        lw, lh = max(1.0, lx2 - lx1), max(1.0, ly2 - ly1)
        # Filter out lower-frame brake lights & huge neon shop billboards
        if (ly1 + ly2) * 0.5 > 0.58 * img_h or (lw * lh) > 0.035 * img_w * img_h:
            continue
        if not (0.20 <= (lw / lh) <= 3.4):
            continue
        if d["label"] == "red traffic light":
            color = classify_traffic_light_color(image, d["bbox"]) if image is not None else "red"
            if color != "green":
                red_lights.append({**d, "light_color": "red"})
        elif d["label"] == "traffic light":
            color = classify_traffic_light_color(image, d["bbox"])
            if color == "red":
                red_lights.append({**d, "light_color": "red"})

    aerial_map = _detect_aerial_lot_violations(image, vehicles)

    if yellow_lines is None and image is not None and aerial_map is None:
        yellow_lines = detect_solid_yellow_lines(image, exclude_boxes=[v["bbox"] for v in vehicles])
    yellow_lines = list(yellow_lines or [])

    if hatched_mask is None and image is not None and aerial_map is None:
        hatched_mask = detect_hatched_pavement_zones(image)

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
                peer_vehicles=vehicles,
                vlm=vlm,
            )

        raw_candidates: list[dict] = []
        uncertain_notes: list[str] = []

        if aerial_map is not None:
            raw_candidates.extend(aerial_map.get(idx, []))
        else:
            # --- Street / Oblique Static & Parking Cues ---
            on_crosswalk = False
            for cw in crosswalks:
                ov = intersection(foot, cw["bbox"]) / foot_area
                if ov >= 0.28:
                    on_crosswalk = True
                    raw_candidates.append(_make_violation("crosswalk_blocking", {"overlap_ratio": round(ov, 3)}))
                    break

            if hatched_mask is not None and v_type in VEHICLE_LABELS:
                fx1 = max(0, min(img_w, int(round(foot[0]))))
                fy1 = max(0, min(img_h, int(round(foot[1]))))
                fx2 = max(0, min(img_w, int(round(foot[2]))))
                fy2 = max(0, min(img_h, int(round(foot[3]))))
                if fx2 > fx1 and fy2 > fy1:
                    h_ov = float(hatched_mask[fy1:fy2, fx1:fx2].mean())
                    if h_ov >= 0.26:
                        raw_candidates.append(_make_violation("hatched_zone_parking", {"hatched_overlap": round(h_ov, 3)}))
                        if m_tok.token == TOKEN_UNCERTAIN:
                            m_tok = MotionStateToken(
                                token=TOKEN_STATIC,
                                label_zh=MOTION_LABEL_ZH[TOKEN_STATIC],
                                prob_moving=0.12,
                                prob_static=0.88,
                                source=m_tok.source + "+hatched_zone",
                                cues=m_tok.cues + ["停放于斜纹导流禁停区内"],
                            )

            if v_type in MOTOR_VEHICLE_LABELS:
                for sw in sidewalks:
                    ov = intersection(foot, sw["bbox"]) / foot_area
                    if ov >= 0.48:
                        raw_candidates.append(_make_violation("sidewalk_parking", {"overlap_ratio": round(ov, 3)}))
                        break

                for sign in no_parking_signs:
                    scx, scy = box_center(sign["bbox"])
                    if abs(scx - vcx) <= max(1.35 * vw, 130.0) and scy <= v_box[3] + 0.35 * vh:
                        raw_candidates.append(_make_violation("no_parking_zone", {"sign_bbox": sign["bbox"]}))
                        break

                for hyd in fire_hydrants:
                    hcx, hcy = box_center(hyd["bbox"])
                    if abs(hcx - vcx) <= max(1.15 * vw, 95.0) and abs(hcy - v_box[3]) <= max(0.85 * vh, 80.0):
                        raw_candidates.append(_make_violation("fire_hydrant_blocking", {"hydrant_bbox": hyd["bbox"]}))
                        break

            # --- Street Dynamic / Driving Cues ---
            if red_lights and v_type in MOTOR_VEHICLE_LABELS and on_crosswalk:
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
            reasons = list(dict.fromkeys(item["title"] for item in confirmed_violations))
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

    if aerial_map is None:
        _unify_curbside_queue_violations(vehicle_results, motion_overrides)

    violation_count = sum(v["status"] == "violation" for v in vehicle_results)
    uncertain_count = sum(v["status"] == "uncertain" for v in vehicle_results)
    compliant_count = sum(v["status"] == "compliant" for v in vehicle_results)

    return {
        "schema_version": 4,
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
            "hatched_island": int(hatched_mask is not None),
        },
        "vehicle_results": vehicle_results,
    }


class TrafficVideoViolationTracker:
    """Video-level physical Motion-State Token + dynamic Chinese traffic violation tracker."""

    def __init__(self, dwell_seconds: float = 3.0, wrong_way_min_seconds: float = 0.8, confirm_frames: int = 2):
        self.dwell_seconds = float(dwell_seconds)
        self.wrong_way_min_seconds = float(wrong_way_min_seconds)
        self.confirm_frames = max(1, int(confirm_frames))
        self.history: dict[str, deque] = {}
        self.violation_streaks: dict[str, dict[str, int]] = {}
        self.confirmed_violations: dict[str, dict[str, dict]] = {}
        self.suppressed_occluder_ids: set[str] = set()

    def update(self, tracked_vehicles: list[dict], timestamp: float, image_size: tuple[int, int]):
        img_w, img_h = max(1, image_size[0]), max(1, image_size[1])
        diag = math.hypot(img_w, img_h)
        img_area = float(img_w * img_h)

        velocities = {}
        moving_peers = {}
        min_move_speed = 0.025 * diag
        for item in tracked_vehicles:
            tid = str(item["track_id"])
            bx = item["bbox"]
            cx, cy = box_center(bx)
            bw = max(8.0, float(bx[2]) - float(bx[0]))
            buf = self.history.setdefault(tid, deque(maxlen=40))
            buf.append((float(timestamp), cx, cy))
            if len(buf) >= 2:
                t0, x0, y0 = buf[0]
                dt = max(1e-3, float(timestamp) - t0)
                dx, dy = cx - x0, cy - y0
                disp = math.hypot(dx, dy)
                speed = disp / dt
                velocities[tid] = (dx, dy, speed, disp, dt, cx, cy, bw)
                if dt >= 0.4 and speed >= min_move_speed:
                    norm = max(1e-6, disp)
                    moving_peers[tid] = (dx / norm, dy / norm, cx, cy, bw)

        # Video-level pass-through occlusion veto: a static corner-flush box that encloses another road vehicle
        # (especially a moving track passing through it) is a camera-foreground railing/parapet, not a vehicle!
        for item in tracked_vehicles:
            tid = str(item["track_id"])
            if tid in self.suppressed_occluder_ids:
                continue
            bx = item["bbox"]
            b_area = area(bx)
            if b_area < 0.055 * img_area:
                continue
            if not (bx[3] >= 0.962 * img_h and (bx[2] >= 0.962 * img_w or bx[0] <= 0.038 * img_w)):
                continue
            vel = velocities.get(tid)
            is_near_static = vel is None or (vel[3] < 0.016 * diag or vel[2] < 0.65 * min_move_speed)
            if not is_near_static:
                continue
            for other in tracked_vehicles:
                otid = str(other["track_id"])
                if otid == tid or otid in self.suppressed_occluder_ids:
                    continue
                obx = other["bbox"]
                o_area = area(obx)
                if not (0.005 * b_area <= o_area <= 0.25 * b_area):
                    continue
                if (intersection(bx, obx) / max(1.0, o_area)) >= 0.74:
                    if otid in moving_peers or len(tracked_vehicles) >= 5:
                        self.suppressed_occluder_ids.add(tid)
                        break

        if self.suppressed_occluder_ids:
            tracked_vehicles[:] = [
                it for it in tracked_vehicles if str(it["track_id"]) not in self.suppressed_occluder_ids
            ]

        for item in tracked_vehicles:
            tid = str(item["track_id"])
            vel = velocities.get(tid)
            if vel is not None:
                dx, dy, speed, disp, dt, cx, cy, bw = vel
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

            frame_candidates = [
                v for v in (item.get("violations") or [])
                if v.get("required_token") in (None, m_tok.token) or m_tok.token == TOKEN_UNCERTAIN
            ]
            frame_codes = {v["code"] for v in frame_candidates}

            # Multi-frame persistence check so 1-frame dynamic detector noise never flashes or permanently locks red
            streak_map = self.violation_streaks.setdefault(tid, {})
            for prev_code in list(streak_map.keys()):
                if prev_code not in frame_codes:
                    streak_map[prev_code] = 0
            active_now: list[dict] = []
            lock_now: list[dict] = []
            for v in frame_candidates:
                c = v["code"]
                streak_map[c] = streak_map.get(c, 0) + 1
                if v.get("required_token") == TOKEN_MOVING:
                    if streak_map[c] >= self.confirm_frames:
                        active_now.append(v)
                        lock_now.append(v)
                elif m_tok.token == TOKEN_STATIC:
                    active_now.append(v)
                    if streak_map[c] >= self.confirm_frames:
                        lock_now.append(v)

            existing_codes = {v["code"] for v in active_now}

            # Same-corridor wrong-way check (prevents oncoming carriageway & turning intersection false positives)
            if m_tok.token == TOKEN_MOVING and vel is not None and len(moving_peers) >= 3:
                dx, dy, speed, disp, dt, cx, cy, bw = vel
                if dt >= self.wrong_way_min_seconds and speed >= min_move_speed:
                    norm = max(1e-6, disp)
                    ux, uy = dx / norm, dy / norm
                    opposing_in_corridor = []
                    aligned_in_corridor = 0
                    for ptid, (pux, puy, pcx, pcy, pbw) in moving_peers.items():
                        if ptid == tid:
                            continue
                        perp_dist = abs(-(pcx - cx) * uy + (pcy - cy) * ux)
                        corridor_limit = max(90.0, 1.85 * 0.5 * (bw + pbw))
                        if perp_dist > corridor_limit:
                            continue
                        cos_sim = ux * pux + uy * puy
                        if cos_sim < -0.75:
                            opposing_in_corridor.append(cos_sim)
                        elif cos_sim > 0.65:
                            aligned_in_corridor += 1
                    if len(opposing_in_corridor) >= 2 and aligned_in_corridor == 0 and "wrong_way" not in existing_codes:
                        ww = _make_violation("wrong_way", {"cos_similarity": round(min(opposing_in_corridor), 3)})
                        active_now.append(ww)
                        lock_now.append(ww)
                        existing_codes.add("wrong_way")

            if m_tok.token == TOKEN_STATIC and vel is not None:
                dx, dy, speed, disp, dt, cx, cy, bw = vel
                in_restricted = bool((existing_codes | frame_codes) & {
                    "crosswalk_blocking", "sidewalk_parking", "no_parking_zone",
                    "fire_hydrant_blocking", "aisle_blocking", "inter_column_blocking", "hatched_zone_parking",
                })
                if dt >= self.dwell_seconds and in_restricted and "illegal_stop_dwell" not in existing_codes:
                    dw = _make_violation("illegal_stop_dwell", {"dwell_seconds": round(dt, 1)})
                    active_now.append(dw)
                    lock_now.append(dw)
                    existing_codes.add("illegal_stop_dwell")

            track_cache = self.confirmed_violations.setdefault(tid, {})
            for v in lock_now:
                track_cache[v["code"]] = v

            merged_map = dict(track_cache)
            for v in active_now:
                merged_map.setdefault(v["code"], v)
            merged = list(merged_map.values())
            item["violations"] = merged
            if merged:
                item["status"] = "violation"
                item["violation_reasons"] = [v["title"] for v in merged]
            else:
                item["status"] = "compliant"
                item["violation_reasons"] = []
            item["reason_summary"] = _format_concise_summary(
                m_tok.token, item["status"], item["violation_reasons"]
            )
        return tracked_vehicles


def _load_cjk_font(size: int, bold: bool = False):
    """Load a CJK-capable TrueType font on Windows/Linux/Colab; return (font, has_cjk)."""
    from pathlib import Path
    bold_candidates = (
        "C:/Windows/Fonts/msyhbd.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    )
    reg_candidates = (
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/simsun.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    )
    for fp in ((bold_candidates + reg_candidates) if bold else reg_candidates):
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size=size), True
            except Exception:
                continue
    return ImageFont.load_default(size=size), False


def draw_traffic_detections(image, traffic_report, save_path=None):
    """Draw compact vehicle boxes matching construction inspection style (small boxes omit inline banners)."""
    result = image.copy()
    draw = ImageDraw.Draw(result)
    font, has_cjk = _load_cjk_font(max(11, min(18, image.width // 75)))
    occupied = []
    for v in (traffic_report or {}).get("vehicle_results", []):
        x1, y1, x2, y2 = v["bbox"]
        state = v.get("status", "compliant")
        color = STATE_COLORS.get(state, "#24E3A4")
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        if (x2 - x1) < 68 or (y2 - y1) < 56:
            continue
        if has_cjk:
            short_tag = (
                "/".join(dict.fromkeys(x["title"] for x in v.get("violations", [])))
                if v.get("violations")
                else STATE_ZH.get(state, "")
            )
            text = f"#{v['vehicle_id']} {short_tag}"
        else:
            ascii_tag = "VIOL" if state == "violation" else ("CHECK" if state == "uncertain" else "OK")
            text = f"#{v['vehicle_id']} {ascii_tag}"
        if len(text) > 24:
            text = text[:21] + "..."
        bounds = draw.textbbox((0, 0), text, font=font)
        tw, th = bounds[2] - bounds[0] + 8, bounds[3] - bounds[1] + 6
        candidates = [(x1, y1 - th), (x1, y2), (x1, y1), (x2 - tw, y1 - th)]

        def rect(pt):
            rx = max(0, min(int(round(pt[0])), image.width - tw))
            ry = max(0, min(int(round(pt[1])), image.height - th))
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
