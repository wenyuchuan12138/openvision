"""Camera nouns and detector prompts, separate from conditional inspection queries."""
import re
from src.query_plan import ALIASES, COLORS, basic_plan, QueryPlan

# Common scene categories supplement user-supplied open-vocabulary nouns.
COMMON_CLASSES = (
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
    'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'stop sign',
    'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse',
    'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe',
    'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
    'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove',
    'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup',
    'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza',
    'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed',
    'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote',
    'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
    'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear',
    'hair drier', 'toothbrush',
)

# High-value indoor, architectural, electrical, office, and site micro-objects
# included in all-object ("所有物体") scans without bloating batch count.
ALL_OBJECT_EXTRAS = (
    'electric meter', 'electrical box', 'door handle', 'door', 'window',
    'light switch', 'power socket', 'power plug', 'air conditioner',
    'ceiling fan', 'ceiling light', 'picture frame', 'security camera',
    'fire extinguisher', 'pen', 'eyeglasses', 'headphones', 'thermos',
    'water bottle', 'key', 'watch', 'wallet', 'helmet', 'safety vest',
    'gloves', 'box', 'monitor', 'trash can', 'sign',
)

# Visual synonym families searched together and normalized back to the canonical key.
FAMILIES = {
    'cup': ('cup', 'mug', 'thermos', 'insulated bottle', 'tumbler'),
    'thermos': ('thermos', 'insulated bottle', 'tumbler'),
    'headphones': ('headphones', 'headset', 'earphones'),
    'mouse': ('computer mouse',),
    'pen': ('pen', 'ballpoint pen', 'fountain pen', 'marker pen'),
    'helmet': ('hard hat', 'safety helmet', 'helmet'),
    'safety vest': ('safety vest', 'reflective vest', 'high visibility vest'),
    'remote control': ('remote control', 'remote'),
    'door handle': ('door handle', 'doorknob', 'lever handle', 'door lever', 'handle'),
    'door lock': ('door lock', 'keyhole', 'deadbolt', 'lock'),
    'electric meter': ('electric meter', 'utility meter', 'meter box', 'electrical box', 'distribution box'),
    'electrical box': ('electrical box', 'distribution box', 'breaker box', 'electrical cabinet', 'electric meter'),
    'light switch': ('light switch', 'wall switch', 'rocker switch'),
    'power socket': ('power socket', 'wall outlet', 'electrical outlet'),
    'power strip': ('power strip', 'extension socket'),
    'picture frame': ('picture frame', 'framed certificate', 'wall frame'),
    'certificate frame': ('certificate frame', 'framed certificate', 'picture frame'),
    'air conditioner': ('air conditioner', 'wall air conditioner', 'ac unit'),
    'ceiling light': ('ceiling light', 'fluorescent lamp', 'light fixture'),
    'security camera': ('security camera', 'surveillance camera', 'cctv camera'),
    'fire extinguisher': ('fire extinguisher',),
    'id badge': ('id badge', 'name badge', 'lanyard badge'),
}

NOUNS = {
    **ALIASES,
    # Door, window, wall & building hardware
    '门把手': 'door handle', '把手': 'door handle', '拉手': 'door handle', '门拉手': 'door handle',
    '门球': 'door handle', '门锁': 'door lock', '锁': 'door lock', '锁孔': 'door lock',
    '合页': 'hinge', '门': 'door', '木门': 'door', '铁门': 'door', '大门': 'door',
    '窗户': 'window', '窗': 'window', '窗帘': 'curtain', '栏杆': 'handrail', '护栏': 'guardrail',
    '楼梯': 'stairs',
    # Electrical, meters, HVAC & safety fixtures
    '电表': 'electric meter', '电能表': 'electric meter', '电度表': 'electric meter', '电表箱': 'electric meter',
    '水表': 'water meter', '燃气表': 'gas meter', '气表': 'gas meter', '仪表': 'meter', '压力表': 'gauge',
    '配电箱': 'electrical box', '电箱': 'electrical box', '电控箱': 'electrical box', '配电柜': 'electrical box',
    '开关箱': 'electrical box', '弱电箱': 'electrical box',
    '开关': 'light switch', '电灯开关': 'light switch', '墙壁开关': 'light switch', '按钮': 'button',
    '插头': 'power plug', '插座': 'power socket', '插排': 'power strip', '排插': 'power strip',
    '接线板': 'power strip', '电缆': 'cable', '电线': 'wire', '数据线': 'cable', '充电器': 'charger',
    '充电宝': 'power bank', '路由器': 'router', '机顶盒': 'router',
    '空调': 'air conditioner', '风扇': 'fan', '吊扇': 'ceiling fan', '电风扇': 'fan',
    '灯': 'ceiling light', '日光灯': 'ceiling light', '灯管': 'ceiling light', '吸顶灯': 'ceiling light',
    '台灯': 'desk lamp', '路灯': 'street light',
    '摄像头': 'security camera', '监控': 'security camera', '监控探头': 'security camera',
    '烟感': 'smoke detector', '烟雾报警器': 'smoke detector', '报警器': 'alarm',
    '灭火器': 'fire extinguisher', '消火栓': 'fire hydrant', '消防栓': 'fire hydrant',
    '指示牌': 'sign', '安全出口': 'exit sign', '标牌': 'sign', '阀门': 'valve',
    # Wall items, office, desk & personal objects
    '奖状': 'certificate frame', '证书': 'certificate frame', '相框': 'picture frame', '画框': 'picture frame',
    '挂画': 'picture frame', '海报': 'poster', '白板': 'whiteboard', '黑板': 'blackboard',
    '笔': 'pen', '钢笔': 'fountain pen', '圆珠笔': 'ballpoint pen', '签字笔': 'pen', '马克笔': 'pen',
    '铅笔': 'pencil', '订书机': 'stapler', '计算器': 'calculator', '文件夹': 'folder',
    '笔记本': 'notebook', '本子': 'notebook', '纸巾': 'tissue', '抽纸': 'tissue',
    '尺子': 'ruler', '胶带': 'adhesive tape', '剪刀': 'scissors',
    '保温杯': 'thermos', '保温瓶': 'thermos', '马克杯': 'mug', '纸杯': 'cup',
    '水壶': 'water bottle', '水瓶': 'water bottle', '易拉罐': 'can', '饮料': 'bottle',
    '键盘': 'keyboard', '鼠标': 'mouse', '显示器': 'monitor', '屏幕': 'monitor', '投影仪': 'projector',
    '耳机': 'headphones', '耳机盒': 'earphone case', 'U盘': 'usb drive', 'u盘': 'usb drive',
    '工牌': 'id badge', '胸牌': 'id badge', '眼镜': 'eyeglasses', '墨镜': 'sunglasses',
    '钥匙': 'key', '钱包': 'wallet', '口罩': 'face mask', '手表': 'watch', '时钟': 'clock',
    '挂钟': 'clock', '帽子': 'hat', '衣服': 'jacket', '外套': 'jacket', '鞋子': 'shoe',
    '雨伞': 'umbrella', '盒子': 'box', '纸箱': 'cardboard box', '包裹': 'package', '垃圾桶': 'trash can',
    # Construction & tools
    '锤子': 'hammer', '扳手': 'wrench', '螺丝刀': 'screwdriver', '钳子': 'pliers', '电钻': 'drill',
    '梯子': 'ladder', '手套': 'gloves', '护目镜': 'safety goggles', '挖掘机': 'excavator',
    '起重机': 'crane', '吊车': 'crane', '脚手架': 'scaffolding', '交通锥': 'traffic cone',
    '路锥': 'traffic cone', '砖块': 'brick', '钢筋': 'rebar', '桶': 'bucket', '螺丝': 'screw', '螺母': 'nut',
    # Sports, home & food
    '篮球': 'basketball', '足球': 'soccer ball', '花盆': 'flower pot', '盆栽': 'potted plant',
    '电视': 'television', '微波炉': 'microwave', '冰箱': 'refrigerator', '洗手池': 'sink',
    '公交车': 'bus', '公共汽车': 'bus', '卡车': 'truck', '火车': 'train', '飞机': 'airplane',
    '船': 'boat', '领带': 'tie', '行李箱': 'suitcase', '牙刷': 'toothbrush',
    '碗': 'bowl', '叉子': 'fork', '勺子': 'spoon', '刀': 'knife', '橙子': 'orange',
    '蛋糕': 'cake', '披萨': 'pizza', '西兰花': 'broccoli', '胡萝卜': 'carrot',
}

_CONDITION_TOKENS = tuple(COLORS.keys()) + (
    '左边', '右边', '上半部', '下半部', '没有', '未穿', '不穿', '不是', '除了', '不要', '最左', '最右',
    '上的', '里的', '旁边', '后面', '前面', '下面', '上面',
)


def _match_compound_head_noun(token):
    """Resolve unconditioned compound nouns like '智能电表' -> 'electric meter' or '防盗门把手' -> 'door handle'."""
    if not token or any(cond in token for cond in _CONDITION_TOKENS):
        return None
    if not re.fullmatch(r'[\u4e00-\u9fffA-Za-z0-9_-]{2,16}', token):
        return None
    for zh in sorted(NOUNS, key=len, reverse=True):
        if len(zh) >= 2 and token.endswith(zh):
            return NOUNS[zh]
    # Generic head-character fallback for common hardware suffixes when no condition word is present
    suffix_fallback = (
        ('把手', 'door handle'),
        ('电表', 'electric meter'),
        ('电箱', 'electrical box'),
        ('开关', 'light switch'),
        ('插座', 'power socket'),
        ('仪表', 'meter'),
    )
    for suf, eng in suffix_fallback:
        if token.endswith(suf):
            return eng
    return None


def camera_plan(query):
    text = (query or '').strip().lower().rstrip('。！!？?')
    text = re.sub(r'^(?:请|帮我|实时|持续|自动|追踪|跟踪|寻找|识别|检测|框出|摄像头中|画面中)+', '', text).strip()
    if text in {'所有物体', '全部物体', '所有', '全部', 'all'}:
        return QueryPlan(targets=['__all__'])
    parts = [p.strip() for p in re.split(r'[,，、;；]|以及|和', text) if p.strip()]
    known_english = set(COMMON_CLASSES) | set(ALL_OBJECT_EXTRAS) | set(NOUNS.values()) | {
        p for family in FAMILIES.values() for p in family
    }
    if parts and len(parts) <= 8:
        plans = []
        for p in parts:
            if p in NOUNS or p in known_english:
                plans.append(QueryPlan(targets=[NOUNS.get(p, p)]))
            else:
                compound = _match_compound_head_noun(p)
                plans.append(QueryPlan(targets=[compound]) if compound else basic_plan(p))
        if all(p.action == 'detect' and not (p.attributes or p.position or p.relation or p.relations)
               for p in plans):
            return QueryPlan(targets=list(dict.fromkeys(t for p in plans for t in p.targets)))
    return basic_plan(text)


def prompts_for(targets, default_classes=()):
    if targets == ['__all__']:
        targets = list(dict.fromkeys([*default_classes, *ALL_OBJECT_EXTRAS]))
    return list(dict.fromkeys(p for target in targets for p in FAMILIES.get(target, (target,))))


def canonical_label(label, targets):
    if targets == ['__all__']:
        targets = list(dict.fromkeys([*ALL_OBJECT_EXTRAS, *FAMILIES]))
    if label in targets:
        return label
    for target in targets:
        if label in FAMILIES.get(target, (target,)):
            return target
    return label
