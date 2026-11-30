"""Compact box labels; detailed scores and sources remain in reports."""
from PIL import ImageDraw, ImageFont


def draw_detections(image, detections, save_path=None):
    result = image.copy()
    draw = ImageDraw.Draw(result)
    font = ImageFont.load_default(size=max(11, min(18, image.width // 75)))
    colors = {"person": "#23B5D3", "helmet": "#FFD447", "safety vest": "#64D979"}
    names = {"person": "Person", "helmet": "Helmet", "safety vest": "Vest"}
    occupied = []
    for index, det in enumerate(detections, 1):
        x1, y1, x2, y2 = det["bbox"]
        color = colors.get(det["label"], "#64D979")
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        text = f"#{index} {names.get(det['label'], det['label'])}"
        # Keep long open-vocabulary labels from covering adjacent objects.
        if len(text) > 24:
            text = text[:21] + "..."
        bounds = draw.textbbox((0, 0), text, font=font)
        width, height = bounds[2]-bounds[0]+8, bounds[3]-bounds[1]+6
        candidates = [(x1, y1-height), (x1, y2), (x1, y1), (x2-width, y1-height)]
        def rectangle(point):
            x = max(0, min(point[0], image.width-width))
            y = max(0, min(point[1], image.height-height))
            return (x, y, x+width, y+height)
        def overlap(box):
            return sum(max(0, min(box[2], b[2])-max(box[0], b[0])) *
                       max(0, min(box[3], b[3])-max(box[1], b[1])) for b in occupied)
        label_box = min(map(rectangle, candidates), key=overlap)
        occupied.append(label_box)
        draw.rectangle(label_box, fill="#17212B", outline=color, width=1)
        draw.text((label_box[0]+4-bounds[0], label_box[1]+3-bounds[1]), text, font=font, fill="white")
    if save_path is not None:
        result.save(save_path)
    return result
