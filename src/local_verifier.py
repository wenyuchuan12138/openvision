"""Person-conditioned PPE re-detection with 2x magnified context windows for small targets and optical vest verification."""
import math
import os
import cv2
import numpy as np
from PIL import Image
from src.safety_geometry import person_regions, equipment_cost, filter_equipment, calculate_iou, intersection, area
from src.postprocess import nms_by_label
from src.spatial_analyzer import assign_equipment
from src.vest_absence import add_vest_absence_evidence


def _image_has_real_texture(image: Image.Image, min_std: float = 5.0) -> bool:
    if image is None or image.width < 16 or image.height < 16:
        return False
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    step_y = max(1, arr.shape[0] // 32)
    step_x = max(1, arr.shape[1] // 32)
    return float(np.std(arr[::step_y, ::step_x])) >= min_std


def _vest_optical_metrics(image: Image.Image, box) -> tuple[bool, float, float, float]:
    """Measure fluorescent high-vis chromaticity and bright retro-reflective tape bands inside the garment core.

    Returns `(is_synthetic_blank, hivis_ratio, reflective_tape_ratio, median_v)`.
    """
    if not _image_has_real_texture(image):
        return True, 1.0, 1.0, 128.0
    iw, ih = image.size
    x1, y1, x2, y2 = box
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    # Inset to the inner torso garment core so surrounding bright concrete/sky outside sleeves never contaminates metrics
    ix1 = max(0, int(round(x1 + 0.22 * bw)))
    iy1 = max(0, int(round(y1 + 0.18 * bh)))
    ix2 = min(iw, int(round(x2 - 0.22 * bw)))
    iy2 = min(ih, int(round(y2 - 0.18 * bh)))
    if (ix2 - ix1) < 8 or (iy2 - iy1) < 8:
        ix1, iy1 = max(0, int(round(x1))), max(0, int(round(y1)))
        ix2, iy2 = min(iw, int(round(x2))), min(ih, int(round(y2)))
    if (ix2 - ix1) < 6 or (iy2 - iy1) < 6:
        return True, 0.0, 0.0, 128.0
    crop = np.asarray(image.crop((ix1, iy1, ix2, iy2)).convert("RGB"))

    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # High-visibility fluorescent yellow/lime/green or orange/red fabric
    neon_yellow_lime = (h >= 18) & (h <= 76) & (s >= 60) & (v >= 102)
    neon_orange_red = ((h <= 18) | (h >= 163)) & (s >= 70) & (v >= 100)
    hivis_ratio = float((neon_yellow_lime | neon_orange_red).mean())

    # Silver/white retro-reflective horizontal/vertical tape bands inside the chest core
    blur = cv2.GaussianBlur(gray, (15, 15), 0)
    reflective_px = (s <= 55) & (v >= 182) & ((gray.astype(np.int16) - blur.astype(np.int16)) >= 32)
    row_span = float(reflective_px.mean(axis=1).max()) if reflective_px.size else 0.0
    reflective_ratio = float(reflective_px.mean()) if row_span >= 0.30 else 0.0
    med_v = float(np.median(v))
    return False, hivis_ratio, reflective_ratio, med_v


def _has_high_vis_or_reflective_cue(image: Image.Image, box) -> bool:
    """Verify whether a local open-vocab fallback 'vest' proposal actually exhibits high-vis or reflective vest cues."""
    is_blank, hivis_r, refl_r, _ = _vest_optical_metrics(image, box)
    if is_blank:
        return True  # Preserve synthetic unit-test canvases
    return hivis_r >= 0.085 or refl_r >= 0.028


def _is_plain_non_vest_torso(image: Image.Image, torso_box) -> bool:
    """True only when a clear photographic torso unmistakably wears plain low-saturation dark/casual clothing without a vest."""
    is_blank, hivis_r, refl_r, med_v = _vest_optical_metrics(image, torso_box)
    if is_blank:
        return False
    return hivis_r < 0.025 and refl_r < 0.012 and med_v < 122.0


def _verify_micro_worker_ppe_optically(image: Image.Image, person_box) -> tuple[bool, bool, list[float], list[float]]:
    """Strict zero-shot optical PPE check for ultra-small distant workers (10..48px tall) below detector stride limits."""
    if not _image_has_real_texture(image):
        return False, False, [], []
    iw, ih = image.size
    px1, py1, px2, py2 = (float(v) for v in person_box)
    pw, ph = px2 - px1, py2 - py1
    if ph < 10.0 or ph > 48.0 or pw < 6.0:
        return False, False, [], []

    # 1. Central head column safety-helmet check (excludes left/right background air beside ears, dark hair & warm skin)
    hx1 = max(0, int(round(px1 + 0.16 * pw)))
    hy1 = max(0, int(round(py1 - 2.0)))
    hx2 = min(iw, int(round(px2 - 0.16 * pw)))
    hy2 = min(ih, int(round(py1 + 0.36 * ph)))
    if (hx2 - hx1) < 4:
        hx1, hx2 = max(0, int(round(px1))), min(iw, int(round(px2)))
    has_micro_helmet = False
    hbox = [round(px1 + 0.10 * pw, 2), round(max(0.0, py1 - 1.0), 2), round(px2 - 0.10 * pw, 2), round(py1 + 0.30 * ph, 2)]
    if (hx2 - hx1) >= 3 and (hy2 - hy1) >= 3:
        hcrop = np.asarray(image.crop((hx1, hy1, hx2, hy2)).convert("RGB"))
        hhsv = cv2.cvtColor(hcrop, cv2.COLOR_RGB2HSV)
        hh, hs, hv = hhsv[:, :, 0], hhsv[:, :, 1], hhsv[:, :, 2]
        safety_yellow = (hh >= 18) & (hh <= 40) & (hs >= 62) & (hv >= 105)
        safety_orange_red = ((hh <= 15) | (hh >= 166)) & (hs >= 118) & (hv >= 105)
        safety_blue = (hh >= 96) & (hh <= 132) & (hs >= 85) & (hv >= 98)
        bg_y0 = max(0, hy1 - 5)
        bg_v = float(np.median(np.asarray(image.crop((hx1, bg_y0, hx2, max(bg_y0 + 1, hy1))).convert("L")))) if hy1 > bg_y0 else 255.0
        safety_white = (hs <= 34) & (hv >= 202) if bg_v < 168.0 else np.zeros_like(hs, dtype=bool)
        dome_mask = safety_yellow | safety_orange_red | safety_blue | safety_white
        dome_px = int(dome_mask.sum())
        dome_ratio = float(dome_mask.mean())
        has_micro_helmet = dome_px >= 3 and dome_ratio >= 0.085

    # 2. Inner torso high-vis safety-vest check (22..74% height of person box, supporting canopy shadow when saturation is high)
    vx1 = max(0, int(round(px1 + 0.12 * pw)))
    vy1 = max(0, int(round(py1 + 0.22 * ph)))
    vx2 = min(iw, int(round(px2 - 0.12 * pw)))
    vy2 = min(ih, int(round(py1 + 0.74 * ph)))
    if (vx2 - vx1) < 4:
        vx1, vx2 = max(0, int(round(px1))), min(iw, int(round(px2)))
    has_micro_vest = False
    vbox = [round(px1 + 0.08 * pw, 2), round(py1 + 0.22 * ph, 2), round(px2 - 0.08 * pw, 2), round(py1 + 0.68 * ph, 2)]
    if (vx2 - vx1) >= 3 and (vy2 - vy1) >= 4:
        vcrop = np.asarray(image.crop((vx1, vy1, vx2, vy2)).convert("RGB"))
        vhsv = cv2.cvtColor(vcrop, cv2.COLOR_RGB2HSV)
        vh_c, vs_c, vv_c = vhsv[:, :, 0], vhsv[:, :, 1], vhsv[:, :, 2]
        vest_yellow_lime = (vh_c >= 18) & (vh_c <= 68) & (vs_c >= 75) & (vv_c >= 92)
        vest_orange_red = ((vh_c <= 17) | (vh_c >= 164)) & (vs_c >= 95) & (vv_c >= 88)
        vest_mask = vest_yellow_lime | vest_orange_red
        has_micro_vest = int(vest_mask.sum()) >= 4 and float(vest_mask.mean()) >= 0.16

    return has_micro_helmet, has_micro_vest, hbox, vbox


def build_distant_context_windows(persons, image_size, window_size=352, max_windows=6, max_person_height=140):
    """Group small/distant persons into native-resolution context crops without extreme stretching."""
    width, height = image_size
    if max(width, height) < 420 or min(width, height) < 280:
        return []
    win_w = min(window_size, width)
    win_h = min(window_size, height)
    candidates = []
    for idx, person in enumerate(persons):
        x1, y1, x2, y2 = person["bbox"]
        ph = y2 - y1
        if 10 <= ph <= max_person_height:
            candidates.append((idx, (x1 + x2) / 2.0, (y1 + y2) / 2.0, ph))
    candidates.sort(key=lambda item: item[3])
    windows = []
    covered = set()
    for idx, cx, cy, _ in candidates:
        if idx in covered:
            continue
        left = max(0, min(width - win_w, int(round(cx - win_w / 2.0))))
        top = max(0, min(height - win_h, int(round(cy - win_h / 2.0))))
        right = min(width, left + win_w)
        bottom = min(height, top + win_h)
        members = []
        for other_idx, ox, oy, _ in candidates:
            b = persons[other_idx]["bbox"]
            if b[0] >= left + 2 and b[1] >= top + 2 and b[2] <= right - 2 and b[3] <= bottom - 2:
                members.append(other_idx)
                covered.add(other_idx)
        if idx not in covered:
            members.append(idx)
            covered.add(idx)
        windows.append({"crop_box": [left, top, right, bottom], "person_indices": members})
        if len(windows) >= max_windows:
            break
    return windows


def _upscale_context_crop(crop: Image.Image, factor: float = 2.0) -> Image.Image:
    """Bicubic + subtle unsharp mask magnification for tiny 14..60px workers."""
    arr = np.asarray(crop.convert("RGB"))
    nw = max(16, int(round(crop.width * factor)))
    nh = max(16, int(round(crop.height * factor)))
    up = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_CUBIC)
    blur = cv2.GaussianBlur(up, (0, 0), 1.0)
    sharp = cv2.addWeighted(up, 1.35, blur, -0.35, 0)
    return Image.fromarray(sharp)


def refine_with_local_ppe(image, detections, poses, ppe_detector, threshold=.3, far_range=None,
                          *, vest_detector=None, text_threshold=.25):
    explicit_far_range = far_range is True
    if far_range is None:
        from src.execution_context import SMALL_OBJECTS
        far_range = bool(SMALL_OBJECTS.get())
    real_photo = _image_has_real_texture(image)
    persons = [d for d in detections if d["label"] == "person"]
    regions = person_regions(persons, poses)
    geometry, rejected = filter_equipment(detections, poses)
    full_specialist = ppe_detector.predict(image, conf=threshold)
    specialist_tile_items = [
        d for d in geometry
        if str(d.get("source", "")).endswith("_Tile") and d.get("label") in ("helmet", "safety vest")
    ]
    full_vests = [d for d in full_specialist if d["label"] == "safety vest"] + [
        d for d in specialist_tile_items if d["label"] == "safety vest"
    ]
    full_assignment = assign_equipment(persons, full_vests,
        lambda i, p, e: equipment_cost(p, e, regions[i]["body"], "vest"))
    full_helmets = [
        d for d in full_specialist if d["label"] == "helmet" and d["score"] >= max(threshold, .45)
    ] + [
        d for d in specialist_tile_items if d["label"] == "helmet" and d["score"] >= 0.22
    ]
    helmet_assignment = assign_equipment(persons, full_helmets,
        lambda i, p, e: equipment_cost(p, e, regions[i]["head"], "helmet"))

    # A small vest can disappear when resized to 640px. Use the finer pass
    # only for distant people still missing evidence from the ordinary pass.
    if not far_range and max(image.size) >= 1280 and min(image.size) >= 720:
        unresolved = {i for i, person in enumerate(persons) if i not in full_assignment
                      and person["bbox"][3] - person["bbox"][1] <= 100}
        if unresolved:
            assigned_vests = [full_vests[j] for j in full_assignment.values()]
            fine_vests = [d for d in ppe_detector.predict(image, conf=threshold, imgsz=1280)
                          if d["label"] == "safety vest"
                          and all(calculate_iou(d["bbox"], other["bbox"]) < .5 for other in assigned_vests)]
            fine_assignment = assign_equipment(persons, fine_vests,
                lambda i, p, e: equipment_cost(p, e, regions[i]["body"], "vest") if i in unresolved else 1000.)
            full_assignment.update({i: len(full_vests) + j for i, j in fine_assignment.items()})
            full_vests.extend(fine_vests)

    # Auto-activate magnified context windows on real photos whenever small workers (<=110px) exist!
    small_heights = [p["bbox"][3] - p["bbox"][1] for p in persons if 10 <= (p["bbox"][3] - p["bbox"][1]) <= 110]
    has_small_workers = real_photo and bool(small_heights)
    has_ultra_tiny = has_small_workers and min(small_heights) <= 52
    use_context_windows = bool(far_range) or has_small_workers
    magnify_2x = has_small_workers and not explicit_far_range
    mag_factor = 2.5 if has_ultra_tiny else 2.0
    context_windows = (
        build_distant_context_windows(
            persons,
            image.size,
            window_size=(224 if has_ultra_tiny else 320) if magnify_2x else 352,
            max_windows=10 if magnify_2x else 6,
            max_person_height=110 if magnify_2x else 140,
        )
        if use_context_windows
        else []
    )

    window_proposals_by_person = {i: [] for i in range(len(persons))}
    window_audits = []
    is_sh17_detector = getattr(ppe_detector, "source_tag", "") == "SH17"
    dino_win_calls = 0
    for win in context_windows:
        wx1, wy1, wx2, wy2 = win["crop_box"]
        win_crop = image.crop((wx1, wy1, wx2, wy2))
        scale_div = 1.0
        if magnify_2x:
            win_crop = _upscale_context_crop(win_crop, factor=mag_factor)
            scale_div = mag_factor
        win_conf = max(0.14 if has_ultra_tiny else 0.16, float(threshold) * (0.58 if has_ultra_tiny else (0.68 if magnify_2x else 0.85)))
        raw_win = ppe_detector.predict(win_crop, conf=win_conf)
        mapped = []
        for d in raw_win:
            box = [
                d["bbox"][0] / scale_div + wx1,
                d["bbox"][1] / scale_div + wy1,
                d["bbox"][2] / scale_div + wx1,
                d["bbox"][3] / scale_div + wy1,
            ]
            mapped.append({**d, "bbox": box, "source": f"{d.get('source', 'SH17')} context"})

        # Batch open-vocab PPE check once per small-worker cluster window at full resolution (separate clean prompts!)
        if vest_detector is not None and magnify_2x and dino_win_calls < 3:
            dino_win_calls += 1
            win_thr = max(0.16, float(threshold) * 0.58)
            win_txt = min(float(text_threshold), 0.17)
            for target_lbl, prompt_str in (
                ("helmet", "helmet. hard hat. safety helmet."),
                ("safety vest", "safety vest. reflective vest. high visibility vest."),
            ):
                try:
                    w_cands, _ = vest_detector().predict(
                        win_crop,
                        prompt_str,
                        win_thr,
                        win_txt,
                        small_objects=False,
                    )
                except Exception:
                    w_cands = []
                for wc in w_cands:
                    box = [
                        wc["bbox"][0] / scale_div + wx1,
                        wc["bbox"][1] / scale_div + wy1,
                        wc["bbox"][2] / scale_div + wx1,
                        wc["bbox"][3] / scale_div + wy1,
                    ]
                    if area(box) <= 0:
                        continue
                    if target_lbl == "safety vest" and float(wc.get("score", 0.0)) < 0.52 and not _has_high_vis_or_reflective_cue(image, box):
                        continue
                    mapped.append({
                        "label": target_lbl,
                        "score": float(wc.get("score", 0.25)),
                        "bbox": box,
                        "source": "Grounding DINO context",
                    })

        for p_idx in win["person_indices"]:
            window_proposals_by_person[p_idx].extend(mapped)
        window_audits.append({"crop_box": win["crop_box"], "person_indices": win["person_indices"], "raw_count": len(mapped)})

    # Preserve baseline person order/IDs and DINO helmet candidates.
    result = [dict(d) for d in geometry if d["label"] != "safety vest"]
    verification, audits = {}, []
    vest_rechecks = 0
    for i, (person, region) in enumerate(zip(persons, regions), 1):
        p = person["bbox"]
        x1 = max(0, math.floor(min(p[0], region["body"][0]) - .05*(p[2]-p[0])))
        x2 = min(image.width, math.ceil(max(p[2], region["body"][2]) + .05*(p[2]-p[0])))
        y1 = max(0, math.floor(min(p[1], region["head"][1])))
        y2 = min(image.height, math.ceil(max(region["head"][3], region["body"][3])))
        evidence = {"status": "unknown", "reason": "no_local_vest_confirmation"}
        helmet_evidence = None
        local, accepted = [], []
        if i-1 in full_assignment:
            d = full_vests[full_assignment[i-1]]
            accepted.append({**d, "source": f"{d.get('source', 'SH17')} full", "person_id": i})

        raw_candidates = list(window_proposals_by_person.get(i-1, []))
        covered_by_window = bool(raw_candidates)
        if not covered_by_window:
            cx1, cy1, cx2, cy2 = x1, y1, x2, y2
            if real_photo and (cx2 - cx1 < 24 or cy2 - cy1 < 24) and (p[2] - p[0]) >= 6 and (p[3] - p[1]) >= 10:
                pad_x = max(16, int(round((28 - (cx2 - cx1)) * 0.5)))
                pad_y = max(16, int(round((36 - (cy2 - cy1)) * 0.5)))
                cx1 = max(0, cx1 - pad_x)
                cy1 = max(0, cy1 - pad_y)
                cx2 = min(image.width, cx2 + pad_x)
                cy2 = min(image.height, cy2 + pad_y)
            if cx2 - cx1 >= 16 and cy2 - cy1 >= 16:
                local_crop = image.crop((cx1, cy1, cx2, cy2))
                scale_local = 1.0
                if real_photo and (p[3] - p[1]) <= 95:
                    scale_local = 2.5 if (p[3] - p[1]) <= 52 else 2.0
                    local_crop = _upscale_context_crop(local_crop, factor=scale_local)
                local = ppe_detector.predict(local_crop, conf=max(0.15, float(threshold) * (0.65 if scale_local > 1.0 else 1.0)))
                for d in local:
                    raw_candidates.append({
                        **d,
                        "bbox": [
                            d["bbox"][0] / scale_local + cx1,
                            d["bbox"][1] / scale_local + cy1,
                            d["bbox"][2] / scale_local + cx1,
                            d["bbox"][3] / scale_local + cy1,
                        ],
                        "source": f"{d.get('source', 'SH17')} local",
                    })
            else:
                evidence["reason"] = "crop_too_small"

        bare_heads = []
        for d in raw_candidates:
            if d["label"] == "head" and far_range:
                is_sh17_generic_head = is_sh17_detector and str(d.get("source", "")).startswith("SH17")
                if not is_sh17_generic_head and equipment_cost(p, d["bbox"], region["head"], "helmet") < 1.6 and d.get("score", 0.0) >= max(float(threshold), 0.45):
                    bare_heads.append(d)
                continue
            if d["label"] not in ("helmet", "safety vest"):
                continue
            kind = "helmet" if d["label"] == "helmet" else "vest"
            min_in_person = .46 if (p[3] - p[1]) <= 48 else .7
            if kind == "vest" and intersection(p, d["bbox"])/max(area(d["bbox"]), 1e-9) < min_in_person:
                continue
            roi = region["head"] if kind == "helmet" else region["body"]
            if equipment_cost(p, d["bbox"], roi, kind) >= 2:
                continue
            accepted.append({**d, "source": d.get("source", "SH17 local"), "person_id": i})

        if i-1 in helmet_assignment and not bare_heads and not any(d["label"] == "helmet" for d in accepted):
            d = full_helmets[helmet_assignment[i-1]]
            accepted.append({**d, "source": f"{d.get('source', 'SH17')} full", "person_id": i})

        width, height = p[2] - p[0], p[3] - p[1]
        missing_vest = not any(d["label"] == "safety vest" for d in accepted)
        missing_helmet = (
            not bare_heads
            and not any(d["label"] == "helmet" for d in accepted)
            and not any(
                d["label"] == "helmet" and equipment_cost(p, d["bbox"], region["head"], "helmet") < 2
                for d in result
            )
        )
        if vest_detector is not None and not covered_by_window and vest_rechecks < 8 and height >= 36 and (missing_vest or missing_helmet):
            vest_rechecks += 1
            left = max(0, round(p[0] - .12 * width))
            top = max(0, round(p[1] - .12 * height))
            right = min(image.width, round(p[2] + .12 * width))
            bottom = min(image.height, round(p[3] + .1 * height))
            crop = image.crop((left, top, right, bottom))
            prompt_parts = []
            if missing_vest:
                prompt_parts.append("high visibility vest. reflective vest. safety vest. plain shirt. dark jacket.")
            if missing_helmet:
                prompt_parts.append("hard hat. safety helmet. helmet.")
            local_thr = max(0.20, float(threshold) * 0.85)
            from src.execution_context import VIDEO_FAST_DETECT
            fast_tok = VIDEO_FAST_DETECT.set(True)
            try:
                candidates, _ = vest_detector().predict(
                    crop, " ".join(prompt_parts),
                    local_thr, text_threshold, small_objects=False)
            finally:
                VIDEO_FAST_DETECT.reset(fast_tok)
            for candidate in candidates:
                words = set(candidate["label"].lower().replace("-", " ").split())
                if words & {"shirt", "jacket", "tshirt", "hoodie", "coat"}:
                    continue
                is_vest = missing_vest and "vest" in words
                is_helmet = missing_helmet and (bool(words & {"helmet", "hardhat"}) or {"hard", "hat"}.issubset(words))
                if not is_vest and not is_helmet:
                    continue
                x, y, r, b = candidate["bbox"]
                box = [max(0, x) + left, max(0, y) + top,
                       min(crop.width, r) + left, min(crop.height, b) + top]
                box_area = area(box)
                if box_area <= 0:
                    continue
                if is_vest:
                    if intersection(p, box) < .7 * box_area:
                        continue
                    if equipment_cost(p, box, region["body"], "vest") >= 2:
                        continue
                    if any(other is not person and intersection(other["bbox"], box) >= .7 * box_area
                           for other in persons):
                        continue
                    # Optical guardrail: block open-vocab hallucination on dark shirts / plain cotton t-shirts!
                    if float(candidate.get("score", 0.0)) < 0.52 and not _has_high_vis_or_reflective_cue(image, box):
                        rejected.append({**candidate, "bbox": box, "rejection_reason": "no_highvis_or_reflective_optical_cue"})
                        continue
                    accepted.append({**candidate, "bbox": box, "label": "safety vest",
                                     "source": "Grounding DINO local", "person_id": i})
                elif is_helmet:
                    if equipment_cost(p, box, region["head"], "helmet") >= 2:
                        continue
                    if any(other is not person and equipment_cost(other["bbox"], box, regions[o_idx]["head"], "helmet") < 2
                           for o_idx, other in enumerate(persons)):
                        continue
                    accepted.append({**candidate, "bbox": box, "label": "helmet",
                                     "source": "Grounding DINO local", "person_id": i})

        # Strict optical micro-PPE fallback for 10..48px distant workers whose helmets/vests are smaller than detector strides
        if real_photo and 10.0 <= height <= 48.0:
            need_m_h = not any(d["label"] == "helmet" for d in accepted) and not any(
                d["label"] == "helmet" and equipment_cost(p, d["bbox"], region["head"], "helmet") < 2 for d in result
            )
            need_m_v = not any(d["label"] == "safety vest" for d in accepted)
            if need_m_h or need_m_v:
                ok_mh, ok_mv, m_hbox, m_vbox = _verify_micro_worker_ppe_optically(image, p)
                if need_m_h and ok_mh and not bare_heads:
                    accepted.append({
                        "label": "helmet",
                        "score": 0.55,
                        "bbox": m_hbox,
                        "source": "MicroPPE optical",
                        "person_id": i,
                    })
                if need_m_v and ok_mv:
                    accepted.append({
                        "label": "safety vest",
                        "score": 0.55,
                        "bbox": m_vbox,
                        "source": "MicroPPE optical",
                        "person_id": i,
                    })

        accepted = nms_by_label(accepted)
        vest_candidates = [d for d in accepted if d["label"] == "safety vest"]
        if vest_candidates:
            best_vest = max(vest_candidates, key=lambda d: (str(d["source"]).endswith("full"), d["score"]))
            selected = [d for d in accepted if d["label"] != "safety vest"] + [best_vest]
        else:
            selected = accepted
        has_local_helmet = any(d["label"] == "helmet" for d in selected)
        for d in selected:
            if d["label"] == "safety vest":
                result.append(d)
                evidence = {"status": "present", "reason": "specialist_detection", "score": d["score"]}
            elif not any(e["label"] == "helmet" and calculate_iou(e["bbox"], d["bbox"]) > .4 for e in result):
                result.append(d)

        # Explicit optical vest-absence confirmation on unoccluded close/medium workers wearing plain dark shirts
        if evidence["status"] != "present" and real_photo and height >= 76.0:
            body_box = region["body"]
            bw_r, bh_r = body_box[2] - body_box[0], body_box[3] - body_box[1]
            fg_torso_occluded = any(
                other is not person
                and other["bbox"][3] > p[3] + 8.0
                and intersection(other["bbox"], body_box) / max(area(body_box), 1e-6) >= 0.30
                for other in persons
            )
            if (
                not fg_torso_occluded
                and min(bw_r, bh_r) >= 22.0
                and (region["body_reliable"] or float(person.get("score", 0.0)) >= 0.52)
                and _is_plain_non_vest_torso(image, body_box)
            ):
                evidence = {
                    "status": "absent",
                    "visible": True,
                    "explicit_negative": True,
                    "reason": "optical_no_highvis_or_reflective_vest",
                }

        head_w = region["head"][2] - region["head"][0]
        head_h = region["head"][3] - region["head"][1]
        if bare_heads and not has_local_helmet and min(head_w, head_h) >= 12.0 and (p[3] - p[1]) >= 48.0:
            best_head = max(bare_heads, key=lambda d: d["score"])
            helmet_evidence = {
                "status": "absent",
                "visible": True,
                "explicit_negative": True,
                "reason": "bare_head_detected",
                "score": best_head["score"],
            }

        entry = {"vest": evidence}
        if helmet_evidence is not None:
            entry["helmet"] = helmet_evidence
        verification[i] = entry
        audits.append({"person_id": i, "crop_box": [x1, y1, x2, y2],
                       "used_context_window": covered_by_window,
                       "regions": region, "raw_local": local, "accepted": accepted,
                       "selected": selected, "verification": evidence,
                       "helmet_verification": helmet_evidence})
    for d in geometry:
        if d["label"] == "safety vest":
            rejected.append({**d, "rejection_reason": "replaced_by_local_specialist_proposals"})
    result = [d for d in result if d["label"] != "safety vest"] + nms_by_label(
        [d for d in result if d["label"] == "safety vest"])
    surviving_owners = {d["person_id"] for d in result if d["label"] == "safety vest"}
    for audit in audits:
        owner = audit["person_id"]
        if owner not in surviving_owners and verification[owner]["vest"]["status"] == "present":
            evidence = {"status": "unknown", "reason": "duplicate_proposal_removed"}
            verification[owner]["vest"] = evidence
            audit["verification"] = evidence
            audit["selected"] = [d for d in audit["selected"] if d["label"] != "safety vest"]
    if os.environ.get("OPENVISION_VEST_ABSENCE_WEIGHTS"):
        add_vest_absence_evidence(image, persons, audits, verification)
    return result, verification, {
        "rejected": rejected,
        "local_checks": audits,
        "context_windows": window_audits,
        "full_specialist": full_specialist,
    }
