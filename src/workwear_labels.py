"""Independent workwear experiment contract; no inference labels are fabricated."""
STATES = {"present", "absent", "unknown"}
STYLES = {"vest", "short_sleeve", "long_sleeve", "jacket", "coverall", "unknown"}
REGIONS = {"full", "upper_body", "chest_shoulder", "torso", "sleeve", "other"}


def validate_annotation(row):
    """A visible garment box suffices; a complete person box is not required.

    Boxes use normalized xyxy coordinates. Unknown attributes are not negatives.
    """
    if row.get("workwear") not in STATES:
        raise ValueError("workwear must be present/absent/unknown")
    if row.get("style", "unknown") not in STYLES:
        raise ValueError("unsupported style")
    if row.get("visible_region") not in REGIONS:
        raise ValueError("visible_region is required")
    box = row.get("visible_garment_box")
    if not isinstance(box, list) or len(box) != 4:
        raise ValueError("visible garment box is required")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 1 for v in box):
        raise ValueError("box must be normalized to [0,1]")
    if box[0] >= box[2] or box[1] >= box[3]:
        raise ValueError("box has no area")
    if row.get("reflective_appearance", "unknown") not in STATES:
        raise ValueError("invalid reflective appearance")
    if row["workwear"] == "present" and not row.get("evidence", "").strip():
        raise ValueError("positive labels require visible evidence")
    return row


def judge_workwear(workwear, style="unknown", allowed_styles=None):
    """Site policy is separate from recognition; color never decides compliance."""
    if workwear not in STATES or style not in STYLES:
        raise ValueError("invalid recognition state")
    if allowed_styles is not None and (not allowed_styles or not set(allowed_styles) <= STYLES - {"unknown"}):
        raise ValueError("allowed_styles must contain known styles")
    if workwear == "unknown":
        return "unknown"
    if workwear == "absent":
        return "not_satisfied"
    if allowed_styles is None:
        return "satisfied"
    if style == "unknown":
        return "unknown"
    return "satisfied" if style in allowed_styles else "not_satisfied"


def training_targets(row):
    """Return binary supervision and mask; unknown must not become label zero."""
    validate_annotation(row)
    state = row["workwear"]
    return {"target": int(state == "present"), "mask": int(state != "unknown")}


def validate_splits(samples):
    """Reject original/crop or known scene-group leakage across dataset splits."""
    seen = {}
    for row in samples:
        split = row.get("split")
        if split not in {"train", "validation", "test"}:
            raise ValueError("assign a split before training")
        for field in ("source_image_id", "scene_group"):
            value = row.get(field)
            if not value:
                raise ValueError(f"{field} is required")
            key = (field, value)
            if key in seen and seen[key] != split:
                raise ValueError(f"cross-split leakage: {field}={value}")
            seen[key] = split
