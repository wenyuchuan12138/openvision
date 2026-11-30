"""Evidence-based, declarative count rules. Missing detections are not absence."""
import json


def parse_rules(text):
    if not isinstance(text, str) or len(text) > 20000:
        raise ValueError("规则文件应小于 20000 字符。")
    data = json.loads(text)
    if not isinstance(data, dict) or set(data) != {"version", "name", "rules"} or type(data["version"]) is not int or data["version"] != 1:
        raise ValueError("规则需要 version=1、name、rules。")
    if not isinstance(data["name"], str) or not 1 <= len(data["name"].strip()) <= 80:
        raise ValueError("填写规则组名称。")
    if not isinstance(data["rules"], list) or not 1 <= len(data["rules"]) <= 8:
        raise ValueError("支持 1～8 条规则。")
    names = set()
    for rule in data["rules"]:
        if not isinstance(rule, dict) or not {"name", "query", "min", "max"} <= set(rule) or set(rule) - {"name", "query", "min", "max", "kind"}:
            raise ValueError("每条规则需要 name、query、min、max。")
        if rule.get("kind", "count") not in ("count", "helmet", "vest"):
            raise ValueError("规则类型支持 count、helmet、vest。")
        for key in ("name", "query"):
            if not isinstance(rule[key], str) or not rule[key].strip() or len(rule[key]) > (80 if key == "name" else 1000):
                raise ValueError("规则名称和完整查找指令不能为空或过长。")
        if rule["name"] in names:
            raise ValueError("规则名称不能重复。")
        names.add(rule["name"])
        low, high = rule["min"], rule["max"]
        if type(low) is not int or not 0 <= low <= 10000 or (high is not None and (type(high) is not int or not low <= high <= 10000)) or (low == 0 and high is None):
            raise ValueError("数量下限为非负整数；上限为不小于下限的整数或 null；至少限制一端。")
        if rule.get("kind", "count") != "count" and (low != 1 or high is not None or rule["query"] != {"helmet": "检查安全帽", "vest": "检查反光背心"}[rule["kind"]]):
            raise ValueError("穿戴规则使用固定检查指令、min=1、max=null；含义为所有已检测人员均有对应穿戴证据。")
    return data


def judge_count(matched, unknown, low, high):
    # Counts are observed evidence, not a complete inventory of the scene.
    if high is not None and matched > high:
        return {"status": "not_satisfied", "reason": "已匹配数量超过上限。"}
    if high is None and matched >= low:
        return {"status": "satisfied", "reason": "已匹配数量达到下限。"}
    return {"status": "unknown", "reason": "存在待确认或可能漏检的目标，无法证明数量下限不足或上限已满足。"}


def run_rules(api, image, text):
    data = parse_rules(text)
    rows, pictures = [], {}
    ppe_result = None
    for index, rule in enumerate(data["rules"], 1):
        try:
            kind = rule.get("kind", "count")
            if kind != "count":
                if ppe_result is None:
                    ppe_result = api.run("construction", image, "", state={})
                result = ppe_result
                persons = (result.details.get("spatial_report") or {}).get("person_results", [])
                states = [p.get(kind + "_status", "unknown") for p in persons]
                status = "not_satisfied" if "absent" in states else "satisfied" if states and all(s == "present" for s in states) else "unknown"
                name = f"rule_{index}.png"
                pictures[name] = result.picture
                rows.append({**rule, "status": status, "reason": "逐人检查已检测人员的穿戴证据；未知或未检出人员不判满足。", "image": name, "evidence": result.report()})
                continue
            result = api.run("general", image, rule["query"], state={})
            details = result.details
            if "matched_count" not in details:
                raise ValueError("规则必须查找目标，不能使用查看编号等追问。")
            decision = judge_count(details["matched_count"], details["unknown_count"], rule["min"], rule["max"])
            name = f"rule_{index}.png"
            pictures[name] = result.picture
            rows.append({**rule, **decision, "image": name, "evidence": result.report()})
        except Exception as error:
            rows.append({**rule, "status": "unknown", "reason": str(error), "execution": "error"})
    statuses = [r["status"] for r in rows]
    overall = "not_satisfied" if "not_satisfied" in statuses else "satisfied" if all(s == "satisfied" for s in statuses) else "unknown"
    return {"schema_version": 1, "ruleset": data, "status": overall, "rules": rows,
            "note": "按检测证据判断，不是人工验收或安全认证。未检出不证明不存在。"}, pictures


EXAMPLE_RULES = {"version": 1, "name": "现场目标检查", "rules": [
    {"name": "至少一名人员", "query": "框出所有人", "min": 1, "max": None},
    {"name": "车辆不超过两辆", "query": "框出汽车", "min": 0, "max": 2}]}
