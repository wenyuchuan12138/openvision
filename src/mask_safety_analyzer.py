# Legacy notebook helpers below are retained for compatibility. The analysis
# entry point uses shared ownership/regions from spatial_analyzer, not these ROIs.
def box_center(box):
    """
    计算bbox中心点
    bbox格式:[x1, y1, x2, y2]
    """
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2, (y1 + y2) / 2


def calculate_iou(box1, box2):
    """
    计算两个bbox的IoU
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_width = max(0, x2 - x1)
    inter_height = max(0, y2 - y1)
    inter_area = inter_width * inter_height

    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])

    union_area = area1 + area2 - inter_area
    if union_area == 0:
        return 0
    return inter_area / union_area


def normalized_distance(value, center, max_dist):
    """
    计算一个横向距离归一化得分。
    """
    if max_dist <= 0:
        return 0
    return max(0.0, 1.0 - abs(value - center) / max_dist)


def is_center_inside_box(center, box):
    """
    判断一个点是否在bbox内部
    """
    cx, cy = center
    x1, y1, x2, y2 = box
    return x1 <= cx <= x2 and y1 <= cy <= y2


def get_head_region(person_box):
    """
    根据 person bbox估计头部区域

    当前规则:
    人框顶部向上扩展10%
    人框上方35%作为头部区域
    这样可以覆盖安全帽略高于人头的情况
    """

    x1, y1, x2, y2 = person_box
    height = y2 - y1

    head_y1 = y1 - height * 0.10
    head_y2 = y1 + height * 0.35

    return [x1, head_y1, x2, head_y2]

def get_body_region(person_box):
    """
    根据 person bbox估计身体区域

    当前规则:
    人框中上部到中下部作为身体区域
    横向略微扩展，适应背心框偏移
    """

    x1, y1, x2, y2 = person_box
    width = x2 - x1
    height = y2 - y1

    body_x1 = x1 - width * 0.08
    body_x2 = x2 + width * 0.08
    body_y1 = y1 + height * 0.20
    body_y2 = y1 + height * 0.75

    return [body_x1, body_y1, body_x2, body_y2]

def mask_area_in_box(mask, box):
    """
    计算mask有多少像素落在指定bbox区域

    参数:
    mask: bool类型二维数组，True表示目标区域
    box: [x1, y1, x2, y2]

    返回:
    mask在box内的像素数量
    """

    height, width = mask.shape

    x1, y1, x2, y2 = box

    x1 = max(0, int(x1))
    y1 = max(0, int(y1))
    x2 = min(width, int(x2))
    y2 = min(height, int(y2))

    if x2 <= x1 or y2 <= y1:
        return 0
    
    region = mask[y1 : y2, x1 : x2]

    return int(region.sum())

def mask_match_ratio(mask, box):
    """
    计算mask中有多少比例落在指定区域内
    """

    total_area = int(mask.sum())

    if total_area == 0:
        return 0
    
    inside_area = mask_area_in_box(mask, box)

    return inside_area / total_area

def get_pose_head_region(keypoints):
    if keypoints is None:
        return None

    # COCO:
    # 0 nose
    # 1 left eye
    # 2 right eye
    # 3 left ear
    # 4 right ear

    head_points = keypoints[:5]
    xs = []
    ys = []

    for p in head_points:
        if p[0] > 0 and p[1] > 0:
            xs.append(p[0])
            ys.append(p[1])

    if len(xs) < 2:
        return None

    x1 = min(xs)
    x2 = max(xs)
    y1 = min(ys)
    y2 = max(ys)

    height = y2 - y1

    return [
        x1 - 30,
        y1 - height * 2,
        x2 + 30,
        y2 + 20
    ]

def analyze_safety_by_mask(detections, segmentation_results, pose_results=None, spatial_report=None):
    """Reuse ownership and states; SAM may downgrade weak evidence, never invent ownership."""
    import copy
    from src.spatial_analyzer import analyze_person_safety_by_spatial_relation
    report = copy.deepcopy(spatial_report if spatial_report is not None else
                           analyze_person_safety_by_spatial_relation(detections, pose_results))
    validated = {"helmet": set(), "vest": set()}
    for person in report["person_results"]:
        for kind, label, boolean_key, region_key in [
            ("helmet", "helmet", "has_helmet", "head"),
            ("vest", "safety vest", "has_safety_vest", "body")
        ]:
            person[kind+"_match_ratio"] = None
            if person[kind+"_status"] != "present":
                continue
            candidates = [d for d in detections if d["label"] == label]
            index = person[kind+"_match_index"]
            detection = candidates[index]
            masks = [(j, m) for j, m in enumerate(segmentation_results)
                     if m["label"] == label and calculate_iou(m["bbox"], detection["bbox"]) >= .9]
            if masks:
                j, mask = max(masks, key=lambda x: calculate_iou(x[1]["bbox"], detection["bbox"]))
                ratio = mask_match_ratio(mask["mask"], person["regions"][region_key])
                person[kind+"_match_ratio"] = round(ratio, 4)
                if ratio >= .2:
                    validated[kind].add(j)
                    continue
            person[kind+"_status"] = "unknown"
            person[kind+"_reason"] = "mask_missing_or_inconsistent"
            person[boolean_key] = None
        from src.spatial_analyzer import STATUS_TEXT
        person["risks"] = [name+"："+STATUS_TEXT[person[kind+"_status"]]
                           for kind, name in [("helmet", "安全帽"), ("vest", "反光背心")]
                           if person[kind+"_status"] != "present"] or ["两项装备均有穿戴证据"]
    for kind, label in [("helmet", "helmet"), ("vest", "safety vest")]:
        total = sum(m["label"] == label for m in segmentation_results)
        report["detected_"+kind+"_masks"] = total
        report["matched_"+kind+"_masks"] = len(validated[kind])
        report["unmatched_"+kind+"_masks"] = total-len(validated[kind])
        for state, field in [("present", "worn_"+kind+"_count"),
                             ("absent", "missing_"+kind+"_person_count"),
                             ("unknown", "unknown_"+kind+"_person_count")]:
            report[field] = sum(p[kind+"_status"] == state for p in report["person_results"])
    return report
