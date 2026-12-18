"""Bounded query plans. The basic parser never silently drops unknown conditions."""
import re
from dataclasses import dataclass, field, asdict

HOLDING = (r"(?:[左右双]?手[里中上]?)?(?:没(?:有)?|未|不)?(?:拿|握|举|提|抱|捧|拎|持)(?:着|了)?"
           r"[^的，。？！、,或和]{1,16}")


class QueryError(ValueError):
    pass


class FollowCancelled(QueryError):
    """A negative playback command is not a new detection target."""


class TrackSelectionRequired(QueryError):
    """A follow-up needs an explicit subject or reference from the current video."""


@dataclass
class QueryPlan:
    action: str = "detect"
    targets: list = field(default_factory=list)
    attributes: list = field(default_factory=list)
    relation: dict | None = None
    relations: list = field(default_factory=list)
    position: str | None = None
    object_id: int | None = None

    def to_dict(self):
        return asdict(self)


def validate_plan(data):
    if not isinstance(data, dict) or set(data)-set(QueryPlan.__dataclass_fields__):
        raise QueryError("无法可靠解析请求，请把目标和条件写得更具体。")
    plan = QueryPlan(**data)
    if plan.action not in ("detect", "refine", "count", "inspect"):
        raise QueryError("当前支持查找、筛选、计数和查看对象编号。")
    for values, limit in ((plan.targets, 8), (plan.attributes, 6)):
        if not isinstance(values, list) or len(values) > limit or any(not isinstance(v, str) or not v.strip() or len(v) > 80 for v in values):
            raise QueryError("目标或条件格式无效。")
    if any(not re.fullmatch(r"[a-zA-Z][a-zA-Z -]{0,79}", t) for t in plan.targets):
        raise QueryError("检测类别应由解析器转换为英文名词。")
    plan.targets = list(dict.fromkeys(t.strip().lower() for t in plan.targets))
    if plan.position not in (None, "left", "right", "top", "bottom"):
        raise QueryError("位置筛选目前支持画面的左、右、上、下半部。")
    if plan.object_id is not None and (type(plan.object_id) is not int or plan.object_id < 1):
        raise QueryError("对象编号无效。")
    if plan.action == "inspect" and plan.object_id is None:
        raise QueryError("请指定图片中显示的对象编号。")
    if plan.action == "inspect" and (plan.targets or plan.attributes or plan.relation or plan.relations or plan.position):
        raise QueryError("查看编号与条件筛选请分开提问。")
    if plan.action != "inspect" and plan.object_id is not None:
        raise QueryError("对象编号只用于查看该对象，请明确请求。")
    if not isinstance(plan.relations, list) or len(plan.relations) > 4:
        raise QueryError("最多支持四个同时成立的关系条件。")
    for relation in ([plan.relation] if plan.relation is not None else []) + plan.relations:
        if not isinstance(relation, dict) or set(relation) != {"predicate", "reference"}:
            raise QueryError("关系条件格式无效。")
        if relation["predicate"] not in ("left_of", "right_of", "above", "below", "near", "on", "inside", "behind"):
            raise QueryError("这个关系暂不支持可靠核对。")
        if not isinstance(relation["reference"], str) or not re.fullmatch(r"[a-zA-Z][a-zA-Z -]{0,79}", relation["reference"]):
            raise QueryError("参照物应是英文物体类别。")
    return plan


ALIASES = {"安全帽": "helmet", "反光背心": "safety vest", "人员": "person", "工人": "person",
           "行人": "person", "人": "person", "杯子": "cup", "水杯": "cup", "汽车": "car",
           "车辆": "car", "卡车": "truck", "货车": "truck", "自行车": "bicycle", "摩托车": "motorcycle", "桌子": "table",
           "椅子": "chair", "瓶子": "bottle", "手机": "cell phone", "电脑": "laptop",
           "背包": "backpack", "书包": "backpack", "箱子": "box", "苹果": "apple",
           "香蕉": "banana", "猫": "cat", "狗": "dog", "鸟": "bird", "书": "book",
           "遥控器": "remote control", "沙发": "couch", "盘子": "plate"}
COLORS = {"红色": "red", "蓝色": "blue", "绿色": "green", "黄色": "yellow", "黑色": "black", "白色": "white"}


def basic_plan(query):
    text = query.strip().lower().rstrip("？?。！!")
    match = re.fullmatch(r"(?:第|编号\s*|#)?([0-9]+|[一二三四五六七八九十])(?:个|号)?(?:是什么|的详情|详情)?", text)
    if match:
        value = match[1]
        number = int(value) if value.isdigit() else "一二三四五六七八九十".index(value)+1
        return QueryPlan(action="inspect", object_id=number)
    if re.search(r"没有|未穿|不穿|不是|除了|不要|最左|最右|\b(not|without|except|leftmost|rightmost)\b", text):
        raise QueryError("当前基础模式不能可靠理解这个条件；请启用视觉理解模型或简化请求。")
    plan = QueryPlan(action="count" if re.search(r"几个|多少|\bcount\b|how many", text) else "detect")
    if re.search(r"只|保留|这些|它们|\bonly\b", text) and plan.action != "count":
        plan.action = "refine"
    for word, position in (("左边", "left"), ("右边", "right"), ("上半部", "top"), ("下半部", "bottom")):
        if word in text:
            if plan.position:
                raise QueryError("请每次指定一个画面位置条件。")
            plan.position = position
            text = text.replace(word, "")
    for word, color in COLORS.items():
        if word in text:
            plan.attributes.append(color)
            text = text.replace(word, "")
    for color in COLORS.values():
        if re.search(r"\b"+color+r"\b", text):
            plan.attributes.append(color)
            text = re.sub(r"\b"+color+r"\b", "", text).strip()
    pattern = "|".join(re.escape(k) for k in sorted(ALIASES, key=len, reverse=True))
    plan.targets = list(dict.fromkeys(ALIASES[m[0]] for m in re.finditer(pattern, text)))
    text = re.sub(pattern, "", text)
    text = re.sub(r"请|帮我|找出|找到|查找|框出|框选|检测|识别|图片中|图片里|画面中|所有|全部|只|保留|这些|它们|有几个|有多少|多少|几个|的|和|以及|还有|有", "", text)
    text = re.sub(r"\b(find|show|detect|count|all|only)\b|how many", "", text).strip(" .,;，、")
    if text:
        if plan.targets or re.search(r"[\u4e00-\u9fff]|\b(on|under|near|behind|wearing|with|left|right)\b", text):
            raise QueryError("此条件超出基础模式；需要启用视觉理解模型，不能忽略条件直接框选。")
        targets = re.split(r"\s+and\s+|[.,;，、]", text)
        if plan.attributes and len(targets) > 1 and re.search(r"\band\b", text):
            raise QueryError("多个类别的颜色条件请分别查询，或启用视觉理解模型。")
        plan.targets = [s.strip() for s in targets if s.strip()]
        compounds = {"cell phone", "safety vest", "hard hat", "fire truck", "traffic light", "water bottle", "remote control"}
        if any(" " in target and target not in compounds for target in plan.targets):
            raise QueryError("复合英文描述需要视觉理解模型；基础模式请使用物体类别。")
    return validate_plan(plan.to_dict())
