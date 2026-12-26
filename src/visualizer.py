"""Compact box rendering; small targets omit inline text banners so objects stay visible."""
from PIL import ImageDraw, ImageFont

SMALL_BOX_MIN_WIDTH = 68
SMALL_BOX_MIN_HEIGHT = 56


def is_small_box(bbox, min_width=SMALL_BOX_MIN_WIDTH, min_height=SMALL_BOX_MIN_HEIGHT):
    x1, y1, x2, y2 = bbox
    return (x2 - x1) < min_width or (y2 - y1) < min_height


def draw_detections(image, detections, save_path=None, spatial_report=None):
    result = image.copy()
    draw = ImageDraw.Draw(result)
    font = ImageFont.load_default(size=max(11, min(18, image.width // 75)))
    colors = {"person": "#23B5D3", "helmet": "#FFD447", "safety vest": "#64D979"}
    state_colors = {"compliant": "#24E3A4", "violation": "#EF4444", "uncertain": "#F1B543"}
    names = {"person": "Person", "helmet": "Helmet", "safety vest": "Vest"}
    occupied = []

    items_to_draw = []
    if spatial_report and spatial_report.get("person_results"):
        helmets = [d for d in detections if d.get("label") == "helmet"]
        vests = [d for d in detections if d.get("label") == "safety vest"]
        matched_helmets = set()
        matched_vests = set()
        for p in spatial_report["person_results"]:
            if p.get("helmet_match_index") is not None:
                matched_helmets.add(p["helmet_match_index"])
            if p.get("vest_match_index") is not None:
                matched_vests.add(p["vest_match_index"])
            hs, vs = p.get("helmet_status"), p.get("vest_status")
            if hs == "present" and vs == "present":
                state, tag = "compliant", "穿戴齐全"
            elif hs == "absent" or vs == "absent":
                state, tag = "violation", "未佩戴齐全"
            else:
                state, tag = "uncertain", "待复核"
            pid = p.get("person_id", len(items_to_draw) + 1)
            items_to_draw.append({
                "bbox": p["person_bbox"],
                "color": state_colors[state],
                "text": f"#{pid} {tag}",
            })
        # Retain only unmatched standalone helmets/vests so workers are not double-boxed.
        for idx, h in enumerate(helmets):
            if idx not in matched_helmets:
                items_to_draw.append({"bbox": h["bbox"], "color": colors["helmet"], "text": "Helmet"})
        for idx, v in enumerate(vests):
            if idx not in matched_vests:
                items_to_draw.append({"bbox": v["bbox"], "color": colors["safety vest"], "text": "Vest"})
    else:
        for index, det in enumerate(detections, 1):
            label = det.get("label", "object")
            items_to_draw.append({
                "bbox": det["bbox"],
                "color": colors.get(label, "#64D979"),
                "text": f"#{index} {names.get(label, label)}",
            })

    for item in items_to_draw:
        x1, y1, x2, y2 = item["bbox"]
        color = item["color"]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        if is_small_box([x1, y1, x2, y2]):
            continue
        text = item["text"]
        if len(text) > 24:
            text = text[:21] + "..."
        bounds = draw.textbbox((0, 0), text, font=font)
        width, height = bounds[2] - bounds[0] + 8, bounds[3] - bounds[1] + 6
        candidates = [(x1, y1 - height), (x1, y2), (x1, y1), (x2 - width, y1 - height)]

        def rectangle(point):
            x = max(0, min(point[0], image.width - width))
            y = max(0, min(point[1], image.height - height))
            return (x, y, x + width, y + height)

        def overlap(box):
            return sum(max(0, min(box[2], b[2]) - max(box[0], b[0])) *
                       max(0, min(box[3], b[3]) - max(box[1], b[1])) for b in occupied)

        label_box = min(map(rectangle, candidates), key=overlap)
        occupied.append(label_box)
        draw.rectangle(label_box, fill="#17212B", outline=color, width=1)
        draw.text((label_box[0] + 4 - bounds[0], label_box[1] + 3 - bounds[1]), text, font=font, fill="white")

    if save_path is not None:
        result.save(save_path)
    return result
