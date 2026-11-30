"""Declarative multi-check templates, never executable rules or compliance claims."""
import json
import zipfile
import io

EXAMPLE = {"version": 1, "name": "图片目标检查", "checks": [
    {"name": "人员", "scene": "general", "query": "框出所有人"},
    {"name": "车辆", "scene": "general", "query": "框出汽车"}]}


def parse_template(text):
    if not isinstance(text, str) or len(text) > 20000:
        raise ValueError("模板必须是小于 20000 字符的 JSON。")
    data = json.loads(text)
    if not isinstance(data, dict) or set(data) != {"version", "name", "checks"} or type(data["version"]) is not int or data["version"] != 1:
        raise ValueError("模板需要 version=1、name、checks 三个字段。")
    if not isinstance(data["name"], str) or not 1 <= len(data["name"].strip()) <= 80:
        raise ValueError("模板名称应为 1～80 字。")
    if not isinstance(data["checks"], list) or not 1 <= len(data["checks"]) <= 8:
        raise ValueError("每个模板支持 1～8 条检查。")
    names = set()
    for item in data["checks"]:
        if not isinstance(item, dict) or set(item) != {"name", "scene", "query"}:
            raise ValueError("每条检查需要 name、scene、query。")
        if not isinstance(item["name"], str) or not 1 <= len(item["name"].strip()) <= 80 or item["name"] in names:
            raise ValueError("检查名称必须非空、唯一且不超过 80 字。")
        names.add(item["name"])
        if item["scene"] not in ("general", "construction"):
            raise ValueError("目前支持 general 和 construction 场景。")
        if not isinstance(item["query"], str) or len(item["query"]) > 1000 or (item["scene"] == "general" and not item["query"].strip()):
            raise ValueError("通用检查需要完整查找指令；每条不超过 1000 字。")
        if item["scene"] == "construction" and item["query"].strip():
            raise ValueError("工地检查使用内置穿戴规则，query 请留空，避免忽略自定义条件。")
    return data


def run_template(api, image, text):
    template = parse_template(text)  # validate everything before any inference
    rows, pictures = [], {}
    for index, check in enumerate(template["checks"], 1):
        try:
            result = api.run(check["scene"], image, check["query"], state={})
            name = f"check_{index}.png"
            pictures[name] = result.picture
            rows.append({"name": check["name"], "execution": "completed", "image": name, **result.report()})
        except Exception as error:
            rows.append({"name": check["name"], "scene": check["scene"], "execution": "error", "message": str(error)})
    return {"schema_version": 1, "template": template, "checks": rows,
            "note": "completed 仅表示检查执行完成，不表示合格；每条检查独立执行，不继承其他检查的对象。"}, pictures


def export_results(path, report, pictures):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("report.json", json.dumps(report, ensure_ascii=False, indent=2))
        bundle.writestr("template.json", json.dumps(report["template"], ensure_ascii=False, indent=2))
        for name, picture in pictures.items():
            buffer = io.BytesIO()
            picture.save(buffer, format="PNG")
            bundle.writestr(name, buffer.getvalue())
    return path
