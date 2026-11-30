"""Bounded original-resolution crops for small objects; no generated pixels."""
from math import ceil
import re
from src.postprocess import nms_by_label


def merge_slice_detections(detections, primary=()):
    """Suppress same-label contained fragments without averaging coordinates."""
    kept = list(primary)
    for item in nms_by_label(detections, iou_threshold=.5):
        a = item['bbox']
        duplicate = False
        for other in kept:
            if other['label'] != item['label']:
                continue
            b = other['bbox']
            intersection = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
            smaller = min((a[2]-a[0])*(a[3]-a[1]), (b[2]-b[0])*(b[3]-b[1]))
            if smaller > 0 and intersection/smaller >= .85:
                duplicate = True
                break
        if not duplicate:
            kept.append(item)
    return kept


def resolve_prompt_label(label, prompt):
    """Resolve a whole-word fragment only when exactly one prompt contains it."""
    tokens = re.findall(r'\w+', str(label).lower())
    phrases = [p.strip().lower() for p in prompt.split('.') if p.strip()]
    normalized = ' '.join(tokens)
    exact = [p for p in phrases if re.findall(r'\w+', p) == tokens]
    if exact:
        return exact[0]
    matches = []
    for phrase in phrases:
        words = re.findall(r'\w+', phrase)
        if tokens and any(words[i:i+len(tokens)] == tokens for i in range(len(words)-len(tokens)+1)):
            matches.append(phrase)
    return matches[0] if len(set(matches)) == 1 else label


def tile_regions(width, height, size=960, overlap=.2, max_tiles=25):
    if size < 32 or not 0 <= overlap < .5:
        raise ValueError('Invalid tile size or overlap')
    def starts(length):
        if length <= size:
            return [0]
        count = ceil((length-size)/(size*(1-overlap)))+1
        return [round(i*(length-size)/(count-1)) for i in range(count)]
    xs, ys = starts(width), starts(height)
    if len(xs)*len(ys) > max_tiles:
        raise ValueError('原图需要过多分块，请裁选区域或增大分块尺寸。')
    return [(x, y, min(x+size, width), min(y+size, height)) for y in ys for x in xs]


def sliced_predict(image, predict, size=960):
    """Keep full-scene context and add overlapping crops in original coordinates."""
    regions = tile_regions(*image.size, size=size)
    full = predict(image)
    if len(regions) == 1:
        return full
    found = []
    for left, top, right, bottom in regions:
        for item in predict(image.crop((left, top, right, bottom))):
            x1, y1, x2, y2 = item['bbox']
            # Internal tile-edge fragments are not complete-object evidence.
            if ((left and x1 <= 2) or (top and y1 <= 2) or
                (right < image.width and x2 >= right-left-2) or
                (bottom < image.height and y2 >= bottom-top-2)):
                continue
            box = [max(left, left+x1), max(top, top+y1),
                   min(right, left+x2), min(bottom, top+y2)]
            if box[2] > box[0] and box[3] > box[1]:
                found.append({**item, 'bbox': box})
    return merge_slice_detections(sorted(found, key=lambda d: d['score'], reverse=True), primary=full)
