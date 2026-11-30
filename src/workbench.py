"""Shared operations for rules, review, benchmark and video frontends."""
import io
import json
import zipfile
from pathlib import Path

from src.evaluation import predicted_objects, save_review, benchmark
from src.scene_rules import run_rules, parse_rules
from src.template_web import output_directory
from src.video_analysis import analyze_video
from src.run_manifest import run_manifest


def archive(path, report, pictures=None):
    report = {**report, "manifest": run_manifest()}
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("report.json", json.dumps(report, ensure_ascii=False, indent=2))
        if "ruleset" in report:
            bundle.writestr("rules.json", json.dumps(report["ruleset"], ensure_ascii=False, indent=2))
        for name, picture in (pictures or {}).items():
            buffer = io.BytesIO()
            picture.save(buffer, format="PNG")
            bundle.writestr(name, buffer.getvalue())
    return str(path)


def rules_from_rows(rows, helmet=False, vest=False):
    if not isinstance(rows, (list, tuple)):
        raise ValueError("请填写规则表。")
    rules = []
    for row in rows:
        if len(row) != 4:
            raise ValueError("规则表需要名称、指令、下限、上限。")
        name, query, low, high = row
        if not name and not query:
            continue
        def integer(value):
            number = float(value)
            if not number.is_integer():
                raise ValueError("数量必须是整数。")
            return int(number)
        rules.append({"name": name, "query": query, "min": integer(low),
                      "max": None if high in (None, "", -1, "-1") else integer(high)})
    for enabled, kind, label in ((helmet, "helmet", "安全帽"), (vest, "vest", "反光背心")):
        if enabled:
            rules.append({"name": "人员穿戴" + label, "query": "检查" + label, "min": 1, "max": None, "kind": kind})
    text = json.dumps({"version": 1, "name": "自定义规则", "rules": rules}, ensure_ascii=False)
    parse_rules(text)
    return text


def api_or_default(api):
    if api is None:
        from src.recognition_api import RecognitionAPI
        api = RecognitionAPI()
    return api


def check_rules(image, text, api=None):
    if not image:
        raise ValueError("请先上传图片。")
    report, pictures = run_rules(api_or_default(api), image, text)
    path = archive(output_directory() / "rules.zip", report, pictures)
    return [(p, n) for n, p in pictures.items()], report, path


def import_rules(path):
    if not path or Path(path).stat().st_size > 80000:
        raise ValueError("规则文件应小于 80 KB。")
    data = parse_rules(Path(path).read_text(encoding="utf-8-sig"))
    rows = [[r["name"], r["query"], r["min"], r["max"] if r["max"] is not None else -1]
            for r in data["rules"] if r.get("kind", "count") == "count"]
    kinds = [r.get("kind", "count") for r in data["rules"]]
    return rows, "helmet" in kinds, "vest" in kinds


def export_rules(rows, helmet=False, vest=False):
    text = rules_from_rows(rows, helmet, vest)
    path = output_directory() / "rules.json"
    path.write_text(text, encoding="utf-8")
    return str(path)


def review_detect(image, query, scene, api=None):
    if not image:
        raise ValueError("请先上传图片。")
    result = api_or_default(api).run(scene, image, query, state={})
    # Snapshot input so a later upload cannot change which image gets reviewed.
    from src.visual_assistant import load_image
    snapshot = output_directory() / "review_input.png"
    load_image(image).save(snapshot)
    context = {"image": str(snapshot), "query": query, "scene": scene, "details": result.details}
    return result.picture, json.dumps(predicted_objects(result.details), ensure_ascii=False, indent=2), result.report(), context


def review_save(context, expected, note, confirmed):
    if not context or not confirmed:
        raise ValueError("先识别图片，并确认已逐框复核、补齐漏检和删除误报。")
    path = output_directory() / "review_sample.zip"
    save_review(path, context["image"], context["query"], context["scene"], context["details"], expected, note)
    return str(path)


def evaluate_samples(paths, api=None):
    directory = output_directory()
    report = benchmark(api_or_default(api), paths, directory)
    path = directory / "benchmark.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report, str(path)


def video_run(path, query, scene, interval, limit, api=None):
    directory = output_directory()
    report, pictures = analyze_video(api_or_default(api), path, scene, query, directory, interval, limit)
    bundle = archive(directory / "video_results.zip", report, pictures)
    return [(image, name) for name, image in pictures.items()], report, bundle
