"""Versioned site policies, independent of model evidence."""
import copy
import math
from src.scene_rules import parse_rules
from src.workwear_labels import STYLES

DEFAULT_PROFILE = {"version": 2, "name": "默认工地", "checks": ["helmet", "vest"],
                   "allowed_styles": ["vest", "long_sleeve", "jacket"],
                   "threshold": .3, "text_threshold": .25, "use_ppe": True}


def validate_profile(value):
    if not isinstance(value, dict) or set(value) != set(DEFAULT_PROFILE):
        raise ValueError("工地配置字段不完整或包含不支持的字段。")
    if type(value['version']) is not int or value['version'] != 2:
        raise ValueError("不支持的工地配置版本。")
    if not isinstance(value['name'], str) or not 1 <= len(value['name'].strip()) <= 80:
        raise ValueError("配置名称需为 1～80 个字符。")
    checks = value['checks']
    if not isinstance(checks, list) or not checks or any(x not in ('helmet', 'vest', 'workwear') for x in checks) or len(set(checks)) != len(checks):
        raise ValueError("请选择不重复的安全帽、背心或工作服检查。")
    styles = value['allowed_styles']
    if not isinstance(styles, list) or not styles or any(x not in STYLES - {'unknown'} for x in styles) or len(set(styles)) != len(styles):
        raise ValueError("至少选择一个有效的工作服款式。")
    for key in ('threshold', 'text_threshold'):
        if type(value[key]) not in (int, float) or not math.isfinite(value[key]) or not .1 <= value[key] <= .9:
            raise ValueError("检测阈值应在 0.1～0.9。")
    if type(value['use_ppe']) is not bool:
        raise ValueError("专用复核开关应为布尔值。")
    return copy.deepcopy(value)


def load_profile(text):
    import json
    if len(text) > 20000:
        raise ValueError("配置文件过大。")
    value = json.loads(text)
    if isinstance(value, dict) and value.get('version') == 1:
        legacy = parse_rules(text)
        if any(r.get('kind', 'count') == 'count' for r in legacy['rules']):
            raise ValueError("旧配置含数量规则，请在原场景规则入口使用，不能无损转为工地穿戴配置。")
        value = {**copy.deepcopy(DEFAULT_PROFILE), 'name': legacy['name'],
                 'checks': list(dict.fromkeys(r['kind'] for r in legacy['rules']))}
    return validate_profile(value)


def apply_profile(profile, persons, workwear_supported=False):
    profile = validate_profile(profile)
    rows = []
    for kind in profile['checks']:
        if kind == 'workwear' and not workwear_supported:
            rows.append({'kind': kind, 'status': 'unknown', 'reason': '当前模型暂不支持完整工作服款式判断，需人工复核。'})
            continue
        if kind == 'workwear':
            from src.workwear_labels import judge_workwear
            decisions = [judge_workwear(p.get('workwear_status', 'unknown'), p.get('workwear_style', 'unknown'), profile['allowed_styles']) for p in persons]
            status = 'not_satisfied' if 'not_satisfied' in decisions else 'satisfied' if decisions and all(s == 'satisfied' for s in decisions) else 'unknown'
            rows.append({'kind': kind, 'status': status, 'reason': '按工作服存在性和允许款式判断；款式不明保留待复核。'})
            continue
        states = [p.get(kind + '_status', 'unknown') for p in persons]
        status = ('not_satisfied' if 'absent' in states else
                  'satisfied' if states and all(s == 'present' for s in states) else 'unknown')
        rows.append({'kind': kind, 'status': status, 'reason': '仅覆盖已检测人员；未检出不证明未穿戴。'})
    status = 'not_satisfied' if any(r['status'] == 'not_satisfied' for r in rows) else 'satisfied' if all(r['status'] == 'satisfied' for r in rows) else 'unknown'
    return {'status': status, 'checks': rows}
