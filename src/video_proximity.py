"""Match changes in image-space separation without switching reference tracks."""
import math
import re

from src.query_plan import ALIASES, QueryError, TrackSelectionRequired
from src.camera_vocabulary import NOUNS


APPROACH = r"靠近|接近|走近|凑近|走到.{1,10}(?:旁边|附近|跟前)|朝.{1,10}走去"
DEPART = r"远离|走远|走开|离去|离开|拉开距离"
ORDER_PROMPT = """
另加 distance 字段，格式 {"reference":"selected","order":"近"}。
“他附近谁离得最近”表示按离选中对象的距离找人，target=person，track=null，order=近。
“穿蓝衣的师傅里，哪个离她最远，跟上去”则 order=远，visual=穿蓝衣，follow=true。
参照物仅可为 selected，不是框选主体。距离排序不可重复写入 visual。
最近若仅表示时间、参照物不明、要求多个名次或有其他歧义，返回 unsupported。
"""


def requested_order(question):
    if not re.search(r"选中的目标|刚才那个人|(?<!其)[他她它](?!们)", question):
        return None
    orders = re.findall(r"最([近远])", question)
    if not orders or not re.search(r"离|相距|附近|身边|旁边|跟.{1,8}最[近远]|和.{1,8}最[近远]", question):
        return None
    if len(orders) != 1 or re.search(r"不(?:是)?最|第二|倒数|最[近远]的?[两二三四五六七八九十\d]+[个位名辆]", question):
        raise QueryError("请明确要找最近或最远的一个目标。")
    return orders[0]


PROMPT = """
另加字段 proximity={"reference":"excavator","sequence":"近远"}。
target 是要框选的主体，reference 是候选类别中作为参照物的英文名称。
sequence 只用 近、远、近远、远近，表示画面中两者距离的变化顺序。
例如“盯住走近卡车又走开的蓝衣师傅” target=person，reference=truck，sequence=近远，visual=蓝衣。
距离变化不要重复写入 visual。仅静态位置关系或离开画面时 proximity=null，保留原限制。
涉及实际米数、参照物的特定外观、多个参照物或无法判断时返回 unsupported。
"""


def bind_sequence(question):
    """Keep explicit two-leg paths out of the single-image verification request."""
    match = re.search(
        r"(?:先)?(?P<first>靠近|接近|走近|凑近|远离|离开)(?:了)?(?:那台|那辆|一台|一辆)?"
        r"(?P<noun>[^，,。]{1,15}?)(?:之后|然后|后来|后|，|,)?(?:又|再|接着|随后)?"
        r"(?P<second>走远|走开|远离|离开|离去|靠近|走近|接近)(?:了)?(?=的|[，,。]|$)", question)
    if not match or match["noun"] not in NOUNS:
        return question, None
    if re.search(r"没|别|不|未|排除|或者", question[:match.start()][-3:]):
        raise QueryError("无法确定被否定的距离变化，请分开查询。")
    sequence = "".join("近" if re.fullmatch(APPROACH, word) else "远"
                       for word in match.group("first", "second"))
    if sequence[0] == sequence[1]:
        return question, None
    rest = question[:match.start()] + question[match.end():].removeprefix("的")
    return rest, dict(reference=NOUNS[match["noun"]], sequence=sequence)


def validate_proximity(plan, question, labels):
    relation = plan["proximity"]
    steps = ["近" if re.fullmatch(APPROACH, word) else "远"
             for word in re.findall(f"{APPROACH}|{DEPART}", question)]
    if relation is None:
        if len(steps) > 1 or re.search(r"走近|凑近|逐渐|慢慢|越来越|走远|拉开距离", question):
            raise QueryError("未确认距离变化，请明确目标和参照物。")
        return
    if (not isinstance(relation, dict) or set(relation) != {"reference", "sequence"}
            or relation["sequence"] not in ("近", "远", "近远", "远近")
            or relation["sequence"] != "".join(steps)
            or re.search(r"(?:没(?:有)?|不|未)(?:靠近|接近|离开|远离|走近)|不要|排除|或|米以内|米外|[\d一二三四五六七八九十]米", question)):
        raise QueryError("请明确一个参照物和距离变化顺序，仅支持画面相对距离。")
    if not plan["target"] or relation["reference"] not in labels:
        raise QueryError("缺少参照物轨迹，请用通用识别同时检测主体和参照物。")


def distance_request(text, selected):
    text = re.sub(r"\s", "", text)
    prefix = r"(?:请|帮我|给我|找一下|找出|找|只看|只框|只显示|跟住|跟着|盯住|追踪|跟踪|逐帧)*"
    reference = r"(他|她|它|刚才那个人|刚才那个|选中的目标|(?:轨迹|编号)?\d+[:：]\d+)"
    # The second pronoun refers to the chosen winner, not the original anchor.
    initial = re.fullmatch(prefix + r"(?:一开始|起初|最初|刚开始)(?:离|距离)" + reference
                           + r"(最[近远])的(?:那[个位名])?(人|工人|师傅|小哥)?[,、]?"
                           r"(?:后面|之后|后来|接下来)(?:就|请|帮我|一直|继续)*"
                           r"(?:盯着|盯住|跟着|跟住|跟拍|跟踪|追踪)(?:这[个位]人|那[个位]人|他|她|这个目标)", text)
    if initial:
        text = "离" + initial[1] + initial[2] + "的" + (initial[3] or "人")
    # Keep the entire candidate phrase for the language model. The spatial
    # predicate belongs to the track coordinates, not the appearance verifier.
    pool = re.fullmatch(prefix + r"(?:从|在)?(.+?)(?:当中|里面|里|中)[,、]?"
                        r"(?:谁|哪个|哪位)?(?:站)?在" + reference
                        + r"的?([左右])(?:边|侧|手边)(?:的?是?(?:谁|哪个|哪位))?", text)
    if pool:
        noun, ref, side = pool.groups()
        text = ref + side + "边的" + noun
    relative = re.fullmatch(prefix + r"(?:在|站在)?" + reference
                            + r"的?([左右])(?:边|侧|手边)(?:离[他她它])?(最近|最远)?的?(?:那[个位名])?(.+)", text)
    if relative:
        ref, side, order, noun = relative.groups()
        number = re.search(r"\d+[:：]\d+", ref)
        anchor = number[0].replace("：", ":") if number else selected
        if not anchor:
            raise TrackSelectionRequired("请先选择左右位置的参照轨迹。")
        return anchor, side + (order or ""), noun
    step = r"(靠近|接近|走近|凑近|远离|离开|走远|走开|拉开距离)"
    match = re.fullmatch(prefix + r"(?:离|距离)" + reference + r"(最[近远])的?(?:那[个位名])?(.+)", text)
    # A complete "who" question already supplies both roles. Bind the reference
    # independently of whether playback ranks each frame or follows the winner.
    who = re.fullmatch(prefix + r"(?:每一?帧|逐帧)?(?:看看|看一下|看下|查一下)?谁(?:跟|和|离|距离)"
                       + reference + r"(?:挨得|离得|相距|靠得)?(最[近远])(?:就(?:一直)?(?:跟着|跟住|盯住|追踪)谁)?", text)
    if who:
        ref, order = who.groups()
        noun = "人"
    elif match:
        ref, order, noun = match.groups()
    else:
        match = re.fullmatch(prefix + r"(?:先)?" + step + "了?" + reference
                             + r"(?:(?:之后|然后|后来|后)?(?:又|再|接着|随后)?" + step
                             + r"了?)?的(?:那[个位名])?(.+)", text)
        if not match:
            return None
        first, ref, second, noun = match.groups()
        order = "".join("近" if re.fullmatch(APPROACH, word) else "远" for word in (first, second) if word)
        if order in ("近近", "远远"):
            raise QueryError("请明确两次距离变化的顺序。")
    number = re.search(r"\d+[:：]\d+", ref)
    anchor = number[0].replace("：", ":") if number else selected
    if not anchor:
        raise TrackSelectionRequired("请先选择具体轨迹作为距离参照。")
    return anchor, order, noun


def center(obj):
    x, y, right, bottom = obj["bbox"]
    return (x + right) / 2, (y + bottom) / 2


def reference_box(frame, anchor):
    return next((obj for obj in frame.get("objects", frame.get("persons", []))
                      if str(obj["track_id"]) == anchor and obj.get("bbox")
                      and not obj.get("pending_confirmation")), None)


def on_side(obj, reference, side):
    sign = -1 if side == "左" else 1
    return reference and obj.get("bbox") and sign * (center(obj)[0] - center(reference)[0]) >= 1


def by_distance(frame, candidates, anchor, order):
    reference = reference_box(frame, anchor)
    if not reference:
        return []
    origin = center(reference)
    if order[0] in "左右":
        candidates = [obj for obj in candidates if on_side(obj, reference, order[0])]
        if len(order) == 1:
            return candidates if len(candidates) == 1 else []
        order = order[-1]
    ranked = sorted(((math.dist(origin, center(obj)), obj) for obj in candidates
                     if str(obj["track_id"]) != anchor and obj.get("bbox")),
                    key=lambda pair: pair[0], reverse=order == "远")
    if not ranked or (len(ranked) > 1 and abs(ranked[0][0] - ranked[1][0]) < 1):
        return []
    return [ranked[0][1]]


def _gap(box, reference):
    x, y, right, bottom = box
    a, b, c, d = reference
    # Normalize by subject size so uniform camera zoom alone cannot create an event.
    return math.hypot(max(a-right, x-c, 0), max(b-bottom, y-d, 0)) / max(1, right-x, bottom-y)


def _subject_step(previous, reference, current, transform):
    """Hold the old reference fixed in the new camera view to isolate subject motion."""
    a, b, dx, dy = transform
    def project(point):
        x, y = point
        return a*x + b*y + dx, -b*x + a*y + dy
    anchor = project(reference)
    return math.dist(current, anchor) - math.dist(project(previous), anchor)


def proximity_hits(frames, plan, offsets=None):
    relation = plan["proximity"]
    sequence = relation["sequence"]
    previous, hits = {}, set()
    for index, frame in enumerate(frames):
        now = frame["time"]
        if now < plan["start"] or (plan["end"] is not None and now > plan["end"]):
            continue
        groups = {}
        for obj in frame.get("objects", frame.get("persons", [])):
            if obj.get("pending_confirmation") or not obj.get("bbox"):
                continue
            label = obj.get("label", "person").lower()
            groups.setdefault(ALIASES.get(label, label), {})[str(obj["track_id"])] = obj["bbox"]
        current = {}
        transform = (1, 0, 0, 0) if offsets is None else offsets.get(index)
        if "anchor" in relation:
            refs = {key: box for group in groups.values() for key, box in group.items()
                    if key == relation["anchor"]}
        else:
            refs = groups.get(relation["reference"], {})
        for track, box in groups.get(plan["target"], {}).items():
            if plan["track"] and track != plan["track"]:
                continue
            for ref, other in refs.items():
                if track == ref:
                    continue
                gap = _gap(box, other)
                center = ((box[0]+box[2])/2, (box[1]+box[3])/2)
                anchor = ((other[0]+other[2])/2, (other[1]+other[3])/2)
                last = previous.get((track, ref))
                direction, origin, initial_gap, first = None, index, gap, None
                if last and transform is not None and 0 < now - last[0] <= 2:
                    _, old_gap, previous_direction, origin, initial_gap, first, old_center, old_anchor = last
                    delta = gap - old_gap
                    step = _subject_step(old_center, old_anchor, center, transform)
                    minimum = max(1, .02 * max(box[2]-box[0], box[3]-box[1]))
                    if delta <= -.04 and step <= -minimum:
                        direction = "近"
                    elif delta >= .04 and step >= minimum:
                        direction = "远"
                    if direction != previous_direction:
                        origin, initial_gap = index-1, old_gap
                        if first == -1:
                            first = None
                    # Include the full leg once two steps and the near endpoint are observed.
                    if direction and index-origin >= 2 and min(initial_gap, gap) <= .6:
                        if first == -1:
                            hits.add((index, track))
                        elif direction == sequence:
                            hits.update((i, track) for i in range(origin, index+1))
                            first = -1
                        elif direction == sequence[0]:
                            first = origin
                        elif first is not None and len(sequence) == 2:
                            hits.update((i, track) for i in range(first, index+1))
                            first = -1
                current[track, ref] = now, gap, direction, origin, initial_gap, first, center, anchor
        previous = current
    return hits
