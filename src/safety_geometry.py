"""Pose-conditioned regions. A failed geometric match never proves absence."""
import math
import numpy as np
from scipy.optimize import linear_sum_assignment


def area(b):
    return max(0., b[2]-b[0]) * max(0., b[3]-b[1])


def intersection(a, b):
    return area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])


def calculate_iou(a, b):
    overlap = intersection(a, b)
    return overlap / max(area(a)+area(b)-overlap, 1e-9)


def box_center(b):
    return (b[0]+b[2])/2, (b[1]+b[3])/2


def is_center_inside_box(p, b):
    return b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3]


def get_head_region(b):
    x1, y1, x2, y2 = b
    w, h = x2-x1, y2-y1
    return [x1-.06*w, y1-.12*h, x2+.06*w, y1+.40*h]


def get_body_region(b):
    x1, y1, x2, y2 = b
    w, h = x2-x1, y2-y1
    return [x1-.06*w, y1+.15*h, x2+.06*w, y1+.80*h]


def valid_points(pose, indices, minimum=.5):
    points = pose.get("keypoints") or []
    scores = pose.get("keypoint_scores")
    if scores is None:
        return []  # legacy x/y-only data cannot certify reliability
    return [points[i] for i in indices if i < len(points) and i < len(scores)
            and scores[i] >= minimum and all(math.isfinite(v) and v > 0 for v in points[i][:2])]


def get_pose_head_region(points, scores=None):
    if points is None:
        return None
    pose = {"keypoints": points, "keypoint_scores": scores}
    face = valid_points(pose, range(5))
    if len(face) < 2:
        return None
    xs, ys = [p[0] for p in face], [p[1] for p in face]
    span = max(max(xs)-min(xs), max(ys)-min(ys))
    shoulders = valid_points(pose, (5, 6))
    diameter = 2.5*span
    if len(shoulders) == 2:
        diameter = max(diameter, math.dist(shoulders[0][:2], shoulders[1][:2])*.65)
        hips = valid_points(pose, (11, 12))
        if len(hips) == 2:
            shoulder_center = [sum(p[k] for p in shoulders)/2 for k in (0, 1)]
            hip_center = [sum(p[k] for p in hips)/2 for k in (0, 1)]
            diameter = max(diameter, math.dist(shoulder_center, hip_center)*.45)
    if diameter <= 0:
        return None
    cx = (min(xs)+max(xs))/2
    return [cx-.65*diameter, min(ys)-.95*diameter, cx+.65*diameter, max(ys)+.22*diameter]


def get_pose_body_region(pose):
    shoulders, hips = valid_points(pose, (5, 6)), valid_points(pose, (11, 12))
    if len(shoulders) != 2 or len(hips) != 2:
        return None
    xs, ys = [p[0] for p in shoulders+hips], [p[1] for p in shoulders+hips]
    w = max(xs)-min(xs)
    h = sum(p[1] for p in hips)/2 - sum(p[1] for p in shoulders)/2
    if w <= 0 or h <= .25*w:
        return None
    # In profile, shoulder width collapses. Torso length supplies a second scale.
    half_width = max(.75*w, .35*h)
    cx = (min(xs)+max(xs))/2
    return [cx-half_width, min(ys)-.12*h, cx+half_width, max(ys)+.15*h]


def person_regions(persons, poses=None):
    poses = poses or []
    assignments = {}
    if persons and poses:
        costs = np.full((len(persons), len(poses)+len(persons)), .71)
        for i, person in enumerate(persons):
            for j, pose in enumerate(poses):
                costs[i, j] = 1-calculate_iou(person["bbox"], pose["bbox"])
        rows, cols = linear_sum_assignment(costs)
        assignments = {int(i): int(j) for i, j in zip(rows, cols) if j < len(poses) and costs[i, j] < .7}
    result = []
    for i, person in enumerate(persons):
        pose = poses[assignments[i]] if i in assignments else {}
        head = get_pose_head_region(pose.get("keypoints"), pose.get("keypoint_scores"))
        body = get_pose_body_region(pose)
        result.append({"head": head or get_head_region(person["bbox"]),
                       "body": body or get_body_region(person["bbox"]),
                       "head_reliable": head is not None, "body_reliable": body is not None,
                       "pose_index": assignments.get(i)})
    return result


def equipment_cost(person_box, equipment_box, region, kind):
    if area(equipment_box) <= 0 or area(region) <= 0:
        return 1000.
    x1, y1, x2, y2 = person_box
    person_height = y2 - y1
    small_person = person_height <= 48.0
    eff_region = (
        [region[0] - 2.5, region[1] - 2.5, region[2] + 2.5, region[3] + 2.5]
        if small_person
        else region
    )
    cx, cy = box_center(equipment_box)
    rx, ry = box_center(eff_region)
    w, h = max(1e-6, eff_region[2] - eff_region[0]), max(1e-6, eff_region[3] - eff_region[1])
    coverage = intersection(equipment_box, eff_region) / area(equipment_box)
    min_cov = (.25 if small_person else .35) if kind == "helmet" else (.32 if small_person else .42)
    if not is_center_inside_box((cx, cy), eff_region) or coverage < min_cov:
        return 1000.
    if kind == "vest":
        max_iou = .84 if small_person else .7
        if calculate_iou(person_box, equipment_box) > max_iou:
            return 1000.
        orig_h = max(1e-6, region[3] - region[1])
        if equipment_box[3] - equipment_box[1] > (1.55 * orig_h if small_person else 1.35 * orig_h):
            # Foreshortened or occluded torsos can make the pose band shorter than the visible vest.
            unique_shape = (x2-x1 >= .72*person_height
                            and area(equipment_box) <= .65*area(person_box)
                            and intersection(person_box, equipment_box) >= .9*area(equipment_box)
                            and cy <= y1 + .55*person_height)
            if not unique_shape:
                return 1000.
    return math.hypot((cx-rx)/w, (cy-ry)/h) + .3*(1-coverage)


def merge_truncated_person_boxes(detections, pose_results=None):
    """Merge upper-body vs full-body split boxes of the EXACT same worker (horiz_iou>=0.80 & same top head)
    without ever merging side-by-side distant/crowded workers."""
    persons = [dict(d) for d in detections if d.get("label") == "person"]
    others = [dict(d) for d in detections if d.get("label") != "person"]
    if len(persons) <= 1:
        return persons + others

    poses = pose_results or []

    def matched_pose(pbox):
        best_idx, best_iou = None, 0.35
        for j, pose in enumerate(poses):
            ov = calculate_iou(pbox, pose.get("bbox", [0, 0, 0, 0]))
            if ov > best_iou:
                best_iou = ov
                best_idx = j
        return best_idx

    ranked = sorted(
        enumerate(persons),
        key=lambda item: (
            1 if "Grounding DINO + YOLO" in str(item[1].get("source", "")) else 0,
            float(item[1].get("score", 0.0)),
            area(item[1]["bbox"]),
        ),
        reverse=True,
    )

    kept = []
    for orig_idx, cand in ranked:
        cb = cand["bbox"]
        cw, ch = max(1.0, cb[2] - cb[0]), max(1.0, cb[3] - cb[1])
        c_pose = matched_pose(cb)
        merged = False

        for prev_idx, prev in kept:
            pb = prev["bbox"]
            pw, ph = max(1.0, pb[2] - pb[0]), max(1.0, pb[3] - pb[1])
            iou = calculate_iou(cb, pb)
            iw = max(0.0, min(cb[2], pb[2]) - max(cb[0], pb[0]))
            horiz_iou = iw / max(1.0, cw + pw - iw)
            ios = intersection(cb, pb) / max(1e-6, min(area(cb), area(pb)))
            same_head_top = abs(cb[1] - pb[1]) <= 0.08 * max(ch, ph)

            p_pose = matched_pose(pb)
            two_distinct_poses = False
            if c_pose is not None and p_pose is not None and c_pose != p_pose:
                hc = get_pose_head_region(poses[c_pose].get("keypoints"), poses[c_pose].get("keypoint_scores"))
                hp = get_pose_head_region(poses[p_pose].get("keypoints"), poses[p_pose].get("keypoint_scores"))
                if hc is not None and hp is not None and calculate_iou(hc, hp) < 0.25:
                    two_distinct_poses = True

            if iou >= 0.55 or (not two_distinct_poses and horiz_iou >= 0.80 and same_head_top and ios >= 0.78):
                # Same worker split by foreground obstacle (e.g. wheelbarrow): keep full standing height when well-scored
                if cb[3] > pb[3] + 0.12 * ph and float(cand.get("score", 0.0)) >= 0.42:
                    prev["bbox"] = [min(pb[0], cb[0]), min(pb[1], cb[1]), max(pb[2], cb[2]), cb[3]]
                merged = True
                break

        if not merged:
            kept.append((orig_idx, cand))

    kept.sort(key=lambda item: item[0])
    return [item[1] for item in kept] + others


def filter_equipment(detections, pose_results=None):
    """Keep rejected raw proposals for audit; never shorten a bad box to fake a detection."""
    persons = [d for d in detections if d["label"] == "person"]
    regions = person_regions(persons, pose_results)
    kept, rejected = [], []
    for d in detections:
        if d["label"] == "safety vest" and persons:
            valid = any(equipment_cost(p["bbox"], d["bbox"], r["body"], "vest") < 2 for p, r in zip(persons, regions))
            if not valid:
                rejected.append({**d, "rejection_reason": "outside_torso_or_body_sized"})
                continue
        elif d["label"] == "helmet" and persons:
            oversized = any(
                calculate_iou(p["bbox"], d["bbox"]) > 0.50
                or (
                    intersection(p["bbox"], d["bbox"]) / max(area(d["bbox"]), 1e-9) >= 0.78
                    and (d["bbox"][3] - d["bbox"][1]) > 0.55 * max(1.0, p["bbox"][3] - p["bbox"][1])
                )
                for p in persons
            )
            if oversized:
                rejected.append({**d, "rejection_reason": "body_sized_helmet_proposal"})
                continue
        kept.append(dict(d))
    return kept, rejected
