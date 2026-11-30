"""One-to-one matching with explicit present/absent/unknown PPE states and resolution guardrails."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from src.safety_geometry import get_pose_head_region, person_regions, equipment_cost  # get_pose_head_region re-exported

STATUS_TEXT = {"present": "已佩戴", "absent": "明确未佩戴", "unknown": "无法判断"}
MIN_PERSON_HEIGHT_PX = 40.0
MIN_HEAD_SIDE_PX = 10.0
MIN_BODY_SIDE_PX = 14.0


def assign_equipment(persons, equipment, cost_fn):
    if not persons or not equipment:
        return {}
    costs = np.full((len(persons), len(equipment)+len(persons)), 2.)
    for i, person in enumerate(persons):
        for j, item in enumerate(equipment):
            costs[i, j] = (cost_fn(i, person["bbox"], item["bbox"])
                           if item.get("person_id", i+1) == i+1 else 1000.)
    rows, cols = linear_sum_assignment(costs)
    return {int(r): int(c) for r, c in zip(rows, cols) if c < len(equipment) and costs[r, c] < 2.}


def _resolution_insufficient(person_box, region, kind):
    ph = person_box[3] - person_box[1]
    if ph < MIN_PERSON_HEIGHT_PX:
        return True
    roi = region["head"] if kind == "helmet" else region["body"]
    rw, rh = roi[2] - roi[0], roi[3] - roi[1]
    limit = MIN_HEAD_SIDE_PX if kind == "helmet" else MIN_BODY_SIDE_PX
    return min(rw, rh) < limit


def decide_status(matched, evidence=None, resolution_insufficient=False):
    """Absence requires explicit local negative evidence and sufficient pixel resolution."""
    if resolution_insufficient and not matched:
        return "unknown", "distance_or_resolution_insufficient"
    if evidence is None:
        return ("present", "geometric_match") if matched else ("unknown", "no_positive_match")
    state = evidence.get("status", "unknown")
    if state == "absent" and evidence.get("visible") and evidence.get("explicit_negative"):
        return ("unknown", "conflicting_evidence") if matched else ("absent", "local_negative_evidence")
    if state == "present" and matched:
        return "present", "local_and_geometric_agreement"
    return "unknown", evidence.get("reason", "insufficient_or_conflicting_evidence")


def analyze_person_safety_by_spatial_relation(detections, pose_results=None, verification=None):
    persons = [d for d in detections if d["label"] == "person"]
    helmets = [d for d in detections if d["label"] == "helmet"]
    vests = [d for d in detections if d["label"] == "safety vest"]
    regions = person_regions(persons, pose_results)
    assignments = {
        "helmet": assign_equipment(persons, helmets, lambda i, p, e: equipment_cost(p, e, regions[i]["head"], "helmet")),
        "vest": assign_equipment(persons, vests, lambda i, p, e: equipment_cost(p, e, regions[i]["body"], "vest")),
    }
    results = []
    verification = verification or {}
    for i, person in enumerate(persons):
        evidence = verification.get(i+1, verification.get(str(i+1), {}))
        row = {"person_id": i+1, "person_bbox": person["bbox"], "regions": regions[i], "risks": []}
        for kind, key in [("helmet", "has_helmet"), ("vest", "has_safety_vest")]:
            matched = assignments[kind].get(i)
            low_res = _resolution_insufficient(person["bbox"], regions[i], kind)
            status, reason = decide_status(matched is not None, evidence.get(kind), resolution_insufficient=low_res)
            row[kind+"_status"], row[kind+"_reason"] = status, reason
            row[kind+"_match_index"] = matched
            row[key] = {"present": True, "absent": False, "unknown": None}[status]
            if status != "present":
                name = "安全帽" if kind == "helmet" else "反光背心"
                suffix = "（像素过小·待复核）" if reason == "distance_or_resolution_insufficient" else ""
                row["risks"].append(f"{name}：{STATUS_TEXT[status]}{suffix}")
        if not row["risks"]:
            row["risks"].append("两项装备均有穿戴证据")
        results.append(row)
    def count(kind, state):
        return sum(p[kind+"_status"] == state for p in results)
    return {
        "schema_version": 2, "total_persons": len(persons),
        "detected_helmet_count": len(helmets), "detected_vest_count": len(vests),
        "worn_helmet_count": count("helmet", "present"), "worn_vest_count": count("vest", "present"),
        "unmatched_helmet_count": len(helmets)-len(assignments["helmet"]),
        "unmatched_vest_count": len(vests)-len(assignments["vest"]),
        "missing_helmet_person_count": count("helmet", "absent"),
        "missing_vest_person_count": count("vest", "absent"),
        "unknown_helmet_person_count": count("helmet", "unknown"),
        "unknown_vest_person_count": count("vest", "unknown"),
        "person_results": results,
    }
