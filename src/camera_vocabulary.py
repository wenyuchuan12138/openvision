"""Camera nouns and detector prompts, separate from conditional inspection queries."""
import re
from src.query_plan import ALIASES, basic_plan, QueryPlan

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

# A cup may be a mug or an insulated tumbler. Do not substitute unrelated
# fixed-class predictions (for example vase) just because their boxes look right.
FAMILIES = {
    'cup': ('cup', 'mug', 'thermos', 'insulated bottle', 'tumbler'),
    'thermos': ('thermos', 'insulated bottle', 'tumbler'),
    'headphones': ('headphones', 'headset'),
    'mouse': ('computer mouse',),
    'pen': ('pen', 'ballpoint pen', 'fountain pen'),
    'helmet': ('hard hat', 'safety helmet'),
    'safety vest': ('safety vest', 'reflective vest', 'high visibility vest'),
    'remote control': ('remote control', 'remote'),
}
NOUNS = {
    **ALIASES, '笔': 'pen', '钢笔': 'fountain pen', '圆珠笔': 'ballpoint pen',
    '铅笔': 'pencil', '保温杯': 'thermos', '保温瓶': 'thermos', '马克杯': 'mug',
    '水壶': 'water bottle', '键盘': 'keyboard', '鼠标': 'mouse', '显示器': 'monitor',
    '耳机': 'headphones', '剪刀': 'scissors', '锤子': 'hammer', '扳手': 'wrench',
    '螺丝刀': 'screwdriver', '钳子': 'pliers', '电钻': 'drill', '梯子': 'ladder',
    '手套': 'gloves', '护目镜': 'safety goggles', '灭火器': 'fire extinguisher',
    '挖掘机': 'excavator', '起重机': 'crane', '吊车': 'crane', '脚手架': 'scaffolding',
    '交通锥': 'traffic cone', '砖块': 'brick', '钢筋': 'rebar', '桶': 'bucket',
    '眼镜': 'eyeglasses', '钥匙': 'key', '钱包': 'wallet', '纸巾': 'tissue',
    '尺子': 'ruler', '胶带': 'adhesive tape', '螺丝': 'screw', '螺母': 'nut',
    '插头': 'power plug', '插座': 'power socket', '电缆': 'cable', '口罩': 'face mask',
    '雨伞': 'umbrella', '手表': 'watch', '时钟': 'clock', '水瓶': 'water bottle',
    '篮球': 'basketball', '足球': 'soccer ball', '花盆': 'flower pot', '台灯': 'desk lamp',
    '电视': 'television', '微波炉': 'microwave', '冰箱': 'refrigerator', '洗手池': 'sink',
    '公交车': 'bus', '公共汽车': 'bus', '卡车': 'truck', '火车': 'train', '飞机': 'airplane',
    '船': 'boat', '领带': 'tie', '行李箱': 'suitcase', '牙刷': 'toothbrush',
    '碗': 'bowl', '叉子': 'fork', '勺子': 'spoon', '刀': 'knife', '橙子': 'orange',
    '蛋糕': 'cake', '披萨': 'pizza', '西兰花': 'broccoli', '胡萝卜': 'carrot',
}


def camera_plan(query):
    text = (query or '').strip().lower().rstrip('。！!？?')
    text = re.sub(r'^(?:请|帮我|实时|持续|自动|追踪|跟踪|寻找|识别|检测|框出|摄像头中|画面中)+', '', text)
    if text in {'所有物体', '全部物体', '所有', '全部', 'all'}:
        return QueryPlan(targets=['__all__'])
    parts = [p.strip() for p in re.split(r'[,，、;；]|以及|和', text) if p.strip()]
    # Resolve each noun separately so Chinese/English mixtures use the same
    # detection path. Unknown modifiers still go through the strict parser.
    known_english = set(COMMON_CLASSES) | set(NOUNS.values()) | {p for family in FAMILIES.values() for p in family}
    if parts and len(parts) <= 8:
        plans = [QueryPlan(targets=[NOUNS.get(p,p)]) if p in NOUNS or p in known_english
                 else basic_plan(p) for p in parts]
        if all(p.action=='detect' and not (p.attributes or p.position or p.relation or p.relations)
               for p in plans):
            return QueryPlan(targets=list(dict.fromkeys(t for p in plans for t in p.targets)))
    return basic_plan(text)


def prompts_for(targets, default_classes=()):
    if targets == ['__all__']:
        targets = list(dict.fromkeys([*default_classes, *NOUNS.values()]))
    return list(dict.fromkeys(p for target in targets for p in FAMILIES.get(target, (target,))))


def canonical_label(label, targets):
    if targets == ['__all__']:
        targets = list(FAMILIES)
    if label in targets:
        return label
    for target in targets:
        if label in FAMILIES.get(target, (target,)):
            return target
    return label
