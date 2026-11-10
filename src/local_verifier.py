"""Person-conditioned PPE re-detection. Disagreement is unknown, not noncompliance."""
import math
from src.safety_geometry import person_regions, equipment_cost, filter_equipment, calculate_iou, intersection, area
from src.postprocess import nms_by_label
from src.spatial_analyzer import assign_equipment


def refine_with_local_ppe(image, detections, poses, ppe_detector, threshold=.3):
    persons = [d for d in detections if d["label"] == "person"]
    regions = person_regions(persons, poses)
    geometry, rejected = filter_equipment(detections, poses)
    full_specialist = ppe_detector.predict(image, conf=threshold)
    full_vests = [d for d in full_specialist if d["label"] == "safety vest"]
    full_assignment = assign_equipment(persons, full_vests,
        lambda i, p, e: equipment_cost(p, e, regions[i]["body"], "vest"))
    # Preserve baseline person order/IDs and DINO helmet candidates.
    result = [dict(d) for d in geometry if d["label"] != "safety vest"]
    verification, audits = {}, []
    for i, (person, region) in enumerate(zip(persons, regions), 1):
        p = person["bbox"]
        # Include head and upper body, with context. Coordinates are not resized manually.
        x1 = max(0, math.floor(min(p[0], region["body"][0]) - .05*(p[2]-p[0])))
        x2 = min(image.width, math.ceil(max(p[2], region["body"][2]) + .05*(p[2]-p[0])))
        y1 = max(0, math.floor(min(p[1], region["head"][1])))
        y2 = min(image.height, math.ceil(max(region["head"][3], region["body"][3])))
        evidence = {"status": "unknown", "reason": "no_local_vest_confirmation"}
        local, accepted = [], []
        if i-1 in full_assignment:
            d = full_vests[full_assignment[i-1]]
            accepted.append({**d, "source": "SH17 full", "person_id": i})
        if x2-x1 >= 16 and y2-y1 >= 16:
            local = ppe_detector.predict(image.crop((x1, y1, x2, y2)), conf=threshold)
            for d in local:
                d["bbox"] = [d["bbox"][0]+x1, d["bbox"][1]+y1, d["bbox"][2]+x1, d["bbox"][3]+y1]
                if d["label"] not in ("helmet", "safety vest"):
                    continue
                kind = "helmet" if d["label"] == "helmet" else "vest"
                if kind == "vest" and intersection(p, d["bbox"])/max(area(d["bbox"]), 1e-9) < .7:
                    continue  # a neighbor at the crop border is not this person's garment
                roi = region["head"] if kind == "helmet" else region["body"]
                if equipment_cost(p, d["bbox"], roi, kind) >= 2:
                    continue
                candidate = {**d, "source": "SH17 local", "person_id": i}
                accepted.append(candidate)
        else:
            evidence["reason"] = "crop_too_small"
        accepted = nms_by_label(accepted)
        vest_candidates = [d for d in accepted if d["label"] == "safety vest"]
        if vest_candidates:
            # Prefer a complete full-frame proposal to crop fragments. One garment per person.
            best_vest = max(vest_candidates, key=lambda d: (d["source"] == "SH17 full", d["score"]))
            selected = [d for d in accepted if d["label"] != "safety vest"] + [best_vest]
        else:
            selected = accepted
        for d in selected:
            if d["label"] == "safety vest":
                result.append(d)
                evidence = {"status": "present", "reason": "specialist_detection", "score": d["score"]}
            elif not any(e["label"] == "helmet" and calculate_iou(e["bbox"], d["bbox"]) > .4 for e in result):
                result.append(d)
        verification[i] = {"vest": evidence}
        audits.append({"person_id": i, "crop_box": [x1, y1, x2, y2],
                       "regions": region, "raw_local": local, "accepted": accepted,
                       "selected": selected, "verification": evidence})
    for d in geometry:
        if d["label"] == "safety vest":
            rejected.append({**d, "rejection_reason": "replaced_by_local_specialist_proposals"})
    # Two overlapping person crops can rediscover the same physical garment.
    # Deduplicate the actual proposals while preserving original person order/IDs.
    result = [d for d in result if d["label"] != "safety vest"] + nms_by_label(
        [d for d in result if d["label"] == "safety vest"])
    # Keep audit/evidence consistent with the final proposals. NMS may remove a
    # duplicate owned by another person; its old positive evidence is now stale.
    surviving_owners = {d["person_id"] for d in result if d["label"] == "safety vest"}
    for audit in audits:
        owner = audit["person_id"]
        if owner not in surviving_owners and verification[owner]["vest"]["status"] == "present":
            evidence = {"status": "unknown", "reason": "duplicate_proposal_removed"}
            verification[owner]["vest"] = evidence
            audit["verification"] = evidence
            audit["selected"] = [d for d in audit["selected"] if d["label"] != "safety vest"]
    return result, verification, {"rejected": rejected, "local_checks": audits, "full_specialist": full_specialist}
