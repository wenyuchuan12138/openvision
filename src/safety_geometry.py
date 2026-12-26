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
    # Upper-body / waist-occluded person boxes have higher width/height ratio and no lower legs in the box
    bottom_ratio = .95 if w >= .45 * max(h, 1.) else .80
    return [x1-.06*w, y1+.15*h, x2+.06*w, y1+bottom_ratio*h]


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
    cx, cy = box_center(equipment_box)
    rx, ry = box_center(region)
    w, h = region[2]-region[0], region[3]-region[1]
    coverage = intersection(equipment_box, region)/area(equipment_box)
    min_cov = .35 if kind == "helmet" else .42
    if not is_center_inside_box((cx, cy), region) or coverage < min_cov:
        return 1000.
    if kind == "helmet":
        person_height = max(1., person_box[3] - person_box[1])
        # Reject full-body / torso-sized boxes falsely labeled as helmet
        if calculate_iou(person_box, equipment_box) > .48 or (equipment_box[3] - equipment_box[1]) > .55 * person_height:
            return 1000.
    if kind == "vest":
        x1, y1, x2, y2 = person_box
        if calculate_iou(person_box, equipment_box) > .7:
            return 1000.
        if equipment_box[3] - equipment_box[1] > 1.35*h:
            # Foreshortened, seated, or waist-occluded torsos can make the pose band shorter than the visible vest.
            person_height = y2-y1
            unique_shape = ((x2-x1 >= .55*person_height)
                            and area(equipment_box) <= .65*area(person_box)
                            and intersection(person_box, equipment_box) >= .9*area(equipment_box)
                            and cy <= y1 + .65*person_height)
            if not unique_shape:
                return 1000.
    return math.hypot((cx-rx)/w, (cy-ry)/h) + .3*(1-coverage)


def consolidate_construction_persons(detections, pose_results=None):
    """Guarantee 1-person-1-box: merge same-head upper-body/full-body split person boxes while keeping occluded neighbors."""
    persons = [dict(d) for d in detections if d.get("label") == "person"]
    others = [dict(d) for d in detections if d.get("label") != "person"]
    if len(persons) <= 1:
        return persons + others

    poses = pose_results or []

    def best_pose_idx(pbox):
        best_j, best_ov = None, 0.35
        for j, pose in enumerate(poses):
            ov = calculate_iou(pbox, pose.get("bbox", [0, 0, 0, 0]))
            if ov > best_ov:
                best_ov = ov
                best_j = j
        return best_j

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
        ccx = (cb[0] + cb[2]) * 0.5
        c_pose = best_pose_idx(cb)
        merged = False

        for prev_idx, prev in kept:
            pb = prev["bbox"]
            pw, ph = max(1.0, pb[2] - pb[0]), max(1.0, pb[3] - pb[1])
            pcx = (pb[0] + pb[2]) * 0.5
            iou = calculate_iou(cb, pb)
            inter_a = intersection(cb, pb)
            ios = inter_a / max(1e-6, min(area(cb), area(pb)))
            inter_w = max(0.0, min(cb[2], pb[2]) - max(cb[0], pb[0]))
            horiz_ov = inter_w / max(1.0, min(cw, pw))
            same_top_head = (
                abs(cb[1] - pb[1]) <= 0.14 * max(ch, ph)
                and abs(ccx - pcx) <= 0.24 * max(cw, pw)
            )

            # Check if two distinct YOLO-Pose skeletons prove these are two separate overlapping people
            p_pose = best_pose_idx(pb)
            distinct_poses = False
            if c_pose is not None and p_pose is not None and c_pose != p_pose:
                h_c = get_pose_head_region(poses[c_pose].get("keypoints"), poses[c_pose].get("keypoint_scores"))
                h_p = get_pose_head_region(poses[p_pose].get("keypoints"), poses[p_pose].get("keypoint_scores"))
                if h_c is not None and h_p is not None and calculate_iou(h_c, h_p) < 0.25:
                    distinct_poses = True

            if iou >= 0.48 or (not distinct_poses and ios >= 0.72 and horiz_ov >= 0.68 and same_top_head):
                # Same physical person! Keep the higher-priority detection (expand full legs only if well-supported)
                if (
                    cb[3] > pb[3] + 0.18 * ph
                    and float(cand.get("score", 0.0)) >= 0.48
                    and abs(cb[0] - pb[0]) <= 0.20 * max(cw, pw)
                    and abs(cb[2] - pb[2]) <= 0.20 * max(cw, pw)
                ):
                    prev["bbox"] = [pb[0], min(pb[1], cb[1]), pb[2], cb[3]]
                merged = True
                break

        if not merged:
            kept.append((orig_idx, cand))

    # Restore deterministic original detection order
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
            # Reject full-person / torso-sized boxes falsely predicted by open-vocab helmet prompts
            oversized_on_person = any(
                calculate_iou(p["bbox"], d["bbox"]) > 0.48
                or (
                    intersection(p["bbox"], d["bbox"]) / max(area(d["bbox"]), 1e-9) >= 0.75
                    and (d["bbox"][3] - d["bbox"][1]) > 0.55 * max(1.0, p["bbox"][3] - p["bbox"][1])
                )
                for p in persons
            )
            if oversized_on_person:
                rejected.append({**d, "rejection_reason": "body_sized_helmet_proposal"})
                continue
        kept.append(dict(d))
    return kept, rejected
