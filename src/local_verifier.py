"""Person-conditioned PPE re-detection with native-resolution context windows and universal zero-shot verification."""
import math
import os
from src.safety_geometry import person_regions, equipment_cost, filter_equipment, calculate_iou, intersection, area
from src.postprocess import nms_by_label
from src.spatial_analyzer import assign_equipment
from src.vest_absence import add_vest_absence_evidence
from src.zeroshot_ppe_verifier import score_ppe_crops_zeroshot


def build_distant_context_windows(persons, image_size, window_size=352, max_windows=6, max_person_height=140):
    """Group small/distant persons into native-resolution context crops without extreme stretching."""
    width, height = image_size
    if width < 640 or height < 480:
        return []
    candidates = []
    for idx, person in enumerate(persons):
        x1, y1, x2, y2 = person["bbox"]
        ph = y2 - y1
        if 12 <= ph <= max_person_height:
            candidates.append((idx, (x1 + x2) / 2.0, (y1 + y2) / 2.0, ph))
    candidates.sort(key=lambda item: item[3])
    windows = []
    covered = set()
    half = window_size / 2.0
    for idx, cx, cy, _ in candidates:
        if idx in covered:
            continue
        left = max(0, min(width - window_size, int(round(cx - half))))
        top = max(0, min(height - window_size, int(round(cy - half))))
        right = min(width, left + window_size)
        bottom = min(height, top + window_size)
        members = []
        for other_idx, ox, oy, _ in candidates:
            b = persons[other_idx]["bbox"]
            if b[0] >= left + 4 and b[1] >= top + 4 and b[2] <= right - 4 and b[3] <= bottom - 4:
                members.append(other_idx)
                covered.add(other_idx)
        if idx not in covered:
            members.append(idx)
            covered.add(idx)
        windows.append({"crop_box": [left, top, right, bottom], "person_indices": members})
        if len(windows) >= max_windows:
            break
    return windows


def _pad_crop_box(box, image_size, pad_ratio=0.16):
    iw, ih = image_size
    x1, y1, x2, y2 = box
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    px, py = bw * pad_ratio, bh * pad_ratio
    cx1 = max(0, int(round(x1 - px)))
    cy1 = max(0, int(round(y1 - py)))
    cx2 = min(iw, int(round(x2 + px)))
    cy2 = min(ih, int(round(y2 + py)))
    return (cx1, cy1, cx2, cy2) if (cx2 > cx1 and cy2 > cy1) else None


def refine_with_local_ppe(image, detections, poses, ppe_detector, threshold=.3, far_range=None,
                          *, vest_detector=None, text_threshold=.25):
    if far_range is None:
        from src.execution_context import SMALL_OBJECTS
        far_range = bool(SMALL_OBJECTS.get())
    persons = [d for d in detections if d["label"] == "person"]
    regions = person_regions(persons, poses)
    geometry, rejected = filter_equipment(detections, poses)
    is_sh17_detector = getattr(ppe_detector, "source_tag", "") == "SH17"
    full_specialist = ppe_detector.predict(image, conf=threshold)
    full_vests = [d for d in full_specialist if d["label"] == "safety vest"]
    full_assignment = assign_equipment(persons, full_vests,
        lambda i, p, e: equipment_cost(p, e, regions[i]["body"], "vest"))
    full_helmets = [d for d in full_specialist if d["label"] == "helmet"
                    and d["score"] >= max(threshold, .45)]
    helmet_assignment = assign_equipment(persons, full_helmets,
        lambda i, p, e: equipment_cost(p, e, regions[i]["head"], "helmet"))
    full_heads = [d for d in full_specialist if d["label"] == "head"
                  and d.get("score", 0.0) >= max(float(threshold), .40)]
    head_assignment = assign_equipment(persons, full_heads,
        lambda i, p, e: equipment_cost(p, e, regions[i]["head"], "helmet"))
    full_spec_persons = [d for d in full_specialist if d["label"] == "person" and d.get("score", 0.0) >= 0.45]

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

    context_windows = build_distant_context_windows(persons, image.size) if far_range else []
    window_proposals_by_person = {i: [] for i in range(len(persons))}
    window_audits = []
    for win in context_windows:
        wx1, wy1, wx2, wy2 = win["crop_box"]
        raw_win = ppe_detector.predict(image.crop((wx1, wy1, wx2, wy2)), conf=max(0.18, float(threshold) * 0.85))
        mapped = []
        for d in raw_win:
            box = [d["bbox"][0] + wx1, d["bbox"][1] + wy1, d["bbox"][2] + wx1, d["bbox"][3] + wy1]
            mapped.append({**d, "bbox": box, "source": f"{d.get('source', 'SH17')} context"})
        for p_idx in win["person_indices"]:
            window_proposals_by_person[p_idx].extend(mapped)
        window_audits.append({"crop_box": win["crop_box"], "person_indices": win["person_indices"], "raw_count": len(mapped)})

    # Preserve baseline person order/IDs and DINO helmet candidates.
    result = [dict(d) for d in geometry if d["label"] != "safety vest"]
    verification, audits = {}, []
    localized_heads: dict[int, dict] = {}
    sh17_helmet_scores: dict[int, float] = {}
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
        if i-1 in head_assignment:
            localized_heads[i] = full_heads[head_assignment[i-1]]

        raw_candidates = list(window_proposals_by_person.get(i-1, []))
        covered_by_window = bool(raw_candidates)
        if not covered_by_window:
            if x2-x1 >= 16 and y2-y1 >= 16:
                local = ppe_detector.predict(image.crop((x1, y1, x2, y2)), conf=threshold)
                for d in local:
                    raw_candidates.append({
                        **d,
                        "bbox": [d["bbox"][0]+x1, d["bbox"][1]+y1, d["bbox"][2]+x1, d["bbox"][3]+y1],
                        "source": f"{d.get('source', 'SH17')} local",
                    })
            else:
                evidence["reason"] = "crop_too_small"

        bare_heads = []
        for d in raw_candidates:
            if d["label"] == "head":
                if equipment_cost(p, d["bbox"], region["head"], "helmet") < 1.75 and d.get("score", 0.0) >= min(float(threshold), 0.30):
                    # Record localized head across ALL modes; note SH17 'head' is generic human head, whereas FarPPE 'head' is explicit no_helmet
                    prev_h = localized_heads.get(i)
                    if prev_h is None or float(d.get("score", 0.0)) > float(prev_h.get("score", 0.0)):
                        localized_heads[i] = d
                    is_sh17_generic_head = is_sh17_detector and str(d.get("source", "")).startswith("SH17")
                    if far_range and not is_sh17_generic_head and d.get("score", 0.0) >= max(float(threshold), 0.45):
                        bare_heads.append(d)
                continue
            if d["label"] not in ("helmet", "safety vest"):
                continue
            kind = "helmet" if d["label"] == "helmet" else "vest"
            if kind == "vest" and intersection(p, d["bbox"])/max(area(d["bbox"]), 1e-9) < .7:
                continue
            roi = region["head"] if kind == "helmet" else region["body"]
            if equipment_cost(p, d["bbox"], roi, kind) >= 2:
                continue
            if kind == "helmet" and str(d.get("source", "")).startswith("SH17"):
                sh17_helmet_scores[i] = max(sh17_helmet_scores.get(i, 0.0), float(d.get("score", 0.0)))
            accepted.append({**d, "source": d.get("source", "SH17 local"), "person_id": i})

        if i-1 in helmet_assignment and not bare_heads and not any(d["label"] == "helmet" for d in accepted):
            d = full_helmets[helmet_assignment[i-1]]
            if str(d.get("source", "")).startswith("SH17"):
                sh17_helmet_scores[i] = max(sh17_helmet_scores.get(i, 0.0), float(d.get("score", 0.0)))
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
        if vest_detector is not None and vest_rechecks < 8 and height >= 36 and (missing_vest or missing_helmet):
            vest_rechecks += 1
            left = max(0, round(p[0] - .12 * width))
            top = max(0, round(p[1] - .12 * height))
            right = min(image.width, round(p[2] + .12 * width))
            bottom = min(image.height, round(p[3] + .1 * height))
            crop = image.crop((left, top, right, bottom))
            prompt_parts = []
            if missing_vest:
                prompt_parts.append("high visibility vest. reflective vest. safety vest.")
            if missing_helmet:
                prompt_parts.append("safety helmet. hard hat. bare head. baseball cap.")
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
                if words & {"bare", "baseball", "cap", "hair", "beanie"}:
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

    # Universal Zero-Shot Contrastive Head & Torso Verification (SigLIP2 affirmative visual scoring)
    head_crops: dict[int, object] = {}
    head_boxes_by_pid: dict[int, list[float]] = {}
    torso_crops: dict[int, object] = {}
    torso_boxes_by_pid: dict[int, list[float]] = {}
    torso_occluded_by_pid: dict[int, bool] = {}

    current_helmets = [d for d in result if d["label"] == "helmet"]
    pre_helmet_assign = assign_equipment(
        persons, current_helmets, lambda idx_p, p_bx, e_bx: equipment_cost(p_bx, e_bx, regions[idx_p]["head"], "helmet")
    )

    for idx_zero, (person, region, audit) in enumerate(zip(persons, regions, audits)):
        pid = idx_zero + 1
        pb = person["bbox"]
        pw, ph = pb[2] - pb[0], pb[3] - pb[1]
        if ph < 44.0:
            continue

        # 1) Localized head crop
        target_hbox = None
        if pid in localized_heads:
            target_hbox = localized_heads[pid]["bbox"]
        elif idx_zero in pre_helmet_assign:
            target_hbox = current_helmets[pre_helmet_assign[idx_zero]]["bbox"]
        elif region["head_reliable"]:
            target_hbox = region["head"]
        else:
            target_hbox = [pb[0] + 0.16 * pw, pb[1] - 0.03 * ph, pb[2] - 0.16 * pw, pb[1] + 0.25 * ph]

        padded_h = _pad_crop_box(target_hbox, image.size, pad_ratio=0.18)
        if padded_h is not None and (padded_h[2] - padded_h[0]) >= 14 and (padded_h[3] - padded_h[1]) >= 14:
            head_crops[pid] = image.crop(padded_h)
            head_boxes_by_pid[pid] = list(target_hbox)

        # 2) Inner torso crop & foreground-neighbor occlusion check
        if ph >= 48.0:
            bx1, by1, bx2, by2 = region["body"]
            bw, bh = max(1.0, bx2 - bx1), max(1.0, by2 - by1)
            inner_t = [
                max(pb[0], bx1 + 0.08 * bw),
                max(pb[1], by1 + 0.04 * bh),
                min(pb[2], bx2 - 0.08 * bw),
                min(pb[3], by2 - 0.04 * bh),
            ]
            ix1, iy1 = max(0, int(round(inner_t[0]))), max(0, int(round(inner_t[1])))
            ix2, iy2 = min(image.width, int(round(inner_t[2]))), min(image.height, int(round(inner_t[3])))
            t_area = max(1e-6, float((ix2 - ix1) * (iy2 - iy1)))
            fg_occluded = any(
                o_idx != idx_zero
                and (other["bbox"][3] > pb[3] + 8.0 or area(other["bbox"]) > 1.35 * area(pb))
                and (intersection(regions[o_idx]["body"], [ix1, iy1, ix2, iy2]) / t_area) >= 0.35
                for o_idx, other in enumerate(persons)
            )
            torso_occluded_by_pid[pid] = fg_occluded
            if not fg_occluded and (ix2 - ix1) >= 18 and (iy2 - iy1) >= 18:
                torso_crops[pid] = image.crop((ix1, iy1, ix2, iy2))
                torso_boxes_by_pid[pid] = [float(ix1), float(iy1), float(ix2), float(iy2)]

    z_heads, z_torsos = score_ppe_crops_zeroshot(head_crops, torso_crops)

    if z_heads or z_torsos:
        vetoed_helmet_ids = set()
        for idx_zero, (person, region, audit) in enumerate(zip(persons, regions, audits)):
            pid = idx_zero + 1
            pb = person["bbox"]

            # --- Apply zero-shot head verification ---
            zh = z_heads.get(pid)
            if zh is not None and verification[pid].get("helmet", {}).get("reason") != "bare_head_detected":
                has_matched_helmet = idx_zero in pre_helmet_assign
                ph_cur = pb[3] - pb[1]
                head_unoccluded = not any(
                    o_idx != idx_zero
                    and other["bbox"][3] > pb[3] + 8.0
                    and intersection(other["bbox"], region["head"]) / max(area(region["head"]), 1e-6) >= 0.25
                    for o_idx, other in enumerate(persons)
                )
                head_visibly_localized = (
                    (pid in localized_heads)
                    or bool(region["head_reliable"])
                    or (bool(region["body_reliable"]) and ph_cur >= 85.0 and head_unoccluded and zh["non_helmet_prob"] >= 0.86)
                )
                sh17_h_sc = sh17_helmet_scores.get(pid, 0.0)

                if has_matched_helmet and zh["non_helmet_prob"] >= 0.72 and sh17_h_sc < 0.72:
                    # Veto false open-vocab helmet match on baseball cap / beanie / bare hair!
                    matched_h_obj = current_helmets[pre_helmet_assign[idx_zero]]
                    vetoed_helmet_ids.add(id(matched_h_obj))
                    h_ev = {
                        "status": "absent",
                        "visible": True,
                        "explicit_negative": True,
                        "reason": "zeroshot_soft_cap_or_bare_head",
                        "score": zh["non_helmet_prob"],
                    }
                    verification[pid]["helmet"] = h_ev
                    audit["helmet_verification"] = h_ev
                elif not has_matched_helmet and head_visibly_localized and zh["non_helmet_prob"] >= 0.68:
                    h_ev = {
                        "status": "absent",
                        "visible": True,
                        "explicit_negative": True,
                        "reason": "zeroshot_bare_or_softcap_head",
                        "score": zh["non_helmet_prob"],
                    }
                    verification[pid]["helmet"] = h_ev
                    audit["helmet_verification"] = h_ev
                elif not has_matched_helmet and head_visibly_localized and zh["helmet_prob"] >= 0.80:
                    rescued_h = {
                        "label": "helmet",
                        "bbox": [round(float(v), 2) for v in head_boxes_by_pid[pid]],
                        "score": zh["helmet_prob"],
                        "source": "SigLIP2 zero-shot",
                        "person_id": pid,
                    }
                    result.append(rescued_h)
                    h_ev = {"status": "present", "reason": "zeroshot_helmet_confirmation", "score": zh["helmet_prob"]}
                    verification[pid]["helmet"] = h_ev
                    audit["helmet_verification"] = h_ev

            # --- Apply zero-shot torso vest verification ---
            zt = z_torsos.get(pid)
            if zt is not None and not torso_occluded_by_pid.get(pid, False):
                cur_vest_ev = verification[pid]["vest"]
                torso_visibly_confirmed = (
                    bool(region["body_reliable"])
                    or float(person.get("score", 0.0)) >= 0.50
                    or any(calculate_iou(pb, sp["bbox"]) >= 0.45 for sp in full_spec_persons)
                )
                if cur_vest_ev["status"] == "present" and float(cur_vest_ev.get("score", 1.0)) < 0.45 and zt["plain_prob"] >= 0.88:
                    result = [
                        d for d in result
                        if not (d.get("label") == "safety vest" and d.get("person_id") == pid)
                    ]
                    v_ev = {
                        "status": "absent",
                        "visible": True,
                        "explicit_negative": True,
                        "reason": "zeroshot_plain_clothes_veto",
                        "score": zt["plain_prob"],
                    }
                    verification[pid]["vest"] = v_ev
                    audit["verification"] = v_ev
                elif cur_vest_ev["status"] != "present" and torso_visibly_confirmed and zt["plain_prob"] >= 0.78:
                    v_ev = {
                        "status": "absent",
                        "visible": True,
                        "explicit_negative": True,
                        "reason": "zeroshot_plain_clothes_torso",
                        "score": zt["plain_prob"],
                    }
                    verification[pid]["vest"] = v_ev
                    audit["verification"] = v_ev
                elif cur_vest_ev["status"] != "present" and zt["vest_prob"] >= 0.86:
                    rescued_v = {
                        "label": "safety vest",
                        "bbox": [round(float(v), 2) for v in torso_boxes_by_pid[pid]],
                        "score": zt["vest_prob"],
                        "source": "SigLIP2 zero-shot",
                        "person_id": pid,
                    }
                    result.append(rescued_v)
                    v_ev = {"status": "present", "reason": "zeroshot_vest_confirmation", "score": zt["vest_prob"]}
                    verification[pid]["vest"] = v_ev
                    audit["verification"] = v_ev

        if vetoed_helmet_ids:
            result = [d for d in result if id(d) not in vetoed_helmet_ids]

    if os.environ.get("OPENVISION_VEST_ABSENCE_WEIGHTS"):
        add_vest_absence_evidence(image, persons, audits, verification)
    return result, verification, {
        "rejected": rejected,
        "local_checks": audits,
        "context_windows": window_audits,
        "full_specialist": full_specialist,
    }
