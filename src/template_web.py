"""Local web adapter for the shared check-template engine."""
import json
from pathlib import Path
from uuid import uuid4

from src.check_templates import EXAMPLE, parse_template, run_template, export_results


def form_text(name, values):
    checks = []
    for offset in range(0, len(values), 4):
        enabled, title, scene, query = values[offset:offset + 4]
        if enabled:
            checks.append({"name": title, "scene": scene,
                           "query": "" if scene == "construction" else query})
    text = json.dumps({"version": 1, "name": name, "checks": checks}, ensure_ascii=False, indent=2)
    parse_template(text)
    return text


def form_values(template):
    values = [template["name"]]
    for index in range(8):
        item = template["checks"][index] if index < len(template["checks"]) else None
        values.extend([bool(item), item["name"] if item else "",
                       item["scene"] if item else "general", item["query"] if item else ""])
    return values


def output_directory():
    path = Path(__file__).resolve().parents[1] / "outputs" / "runs" / uuid4().hex
    path.mkdir(parents=True)
    return path


def execute(image, name, values, api=None):
    if not image:
        raise ValueError("请先上传图片。")
    text = form_text(name, values)
    if api is None:
        from src.recognition_api import RecognitionAPI
        api = RecognitionAPI()
    report, pictures = run_template(api, image, text)
    bundle = export_results(output_directory() / "checks.zip", report, pictures)
    gallery = [(pictures[row["image"]], row["name"]) for row in report["checks"] if row.get("image") in pictures]
    summary = "\n\n".join(f"{row['name']}：{'执行完成' if row['execution'] == 'completed' else '执行失败'}\n{row['message']}" for row in report["checks"])
    return gallery, summary, report, str(bundle)


def build_template_tab(studio=None):
    import gradio as gr
    from src.scenes import GENERAL, CONSTRUCTION
    defaults = form_values(EXAMPLE)
    with gr.Tab("检查模板"):
        gr.Markdown("对一张图片执行多条独立检查。勾选需要的条目，最多 8 条；执行完成不代表合格。")
        if studio is None:
            picture = gr.Image(type="filepath", label="上传检查图片")
        else:
            picture = studio
            gr.Markdown("使用识别结果中当前选中的图片。")
        name = gr.Textbox(value=defaults[0], label="模板名称")
        fields = []
        for i in range(8):
            enabled, title, scene, query = defaults[1 + i * 4:5 + i * 4]
            with gr.Accordion(f"检查 {i + 1}", open=enabled):
                active = gr.Checkbox(value=enabled, label="启用此检查")
                title_input = gr.Textbox(value=title, label="检查名称")
                scene_input = gr.Dropdown(choices=[(s.title, s.key) for s in (GENERAL, CONSTRUCTION)], value=scene, label="场景")
                query_input = gr.Textbox(value=query, label="完整查找指令", placeholder="例如：框出所有人")
                gr.Markdown("工地场景使用内置穿戴检查，查找指令不参与执行。")
                scene_input.change(lambda value: gr.update(visible=value == "general"), scene_input, query_input, queue=False)
                fields.extend([active, title_input, scene_input, query_input])
        importer = gr.File(file_types=[".json"], type="filepath", label="导入已保存的模板")
        save = gr.Button("生成模板下载文件")
        template_file = gr.File(label="下载模板", interactive=False)
        run = gr.Button("执行所有已启用检查", variant="primary")
        gallery = gr.Gallery(label="各条检查结果", columns=2, type="pil")
        summary = gr.Textbox(label="检查报告", lines=10)
        with gr.Accordion("详细结果", open=False):
            details = gr.JSON()
        bundle = gr.File(label="下载图片及汇总报告", interactive=False)

        def imported(path):
            try:
                if not path or Path(path).stat().st_size > 80000:
                    raise ValueError("请选择有效模板文件（最大 80 KB）。")
                return form_values(parse_template(Path(path).read_text(encoding="utf-8-sig")))
            except (ValueError, OSError) as error:
                raise gr.Error(str(error)) from None

        def saved(title, *values):
            try:
                text = form_text(title, values)
                path = output_directory() / "template.json"
                path.write_text(text, encoding="utf-8")
                return str(path)
            except ValueError as error:
                raise gr.Error(str(error)) from None

        def submitted(image, title, *values):
            try:
                if studio is not None:
                    ctrl = image
                    if ctrl.kind != 'image' or not ctrl.selected or ctrl.active:
                        raise ValueError("请先选中一张图片，并等待当前任务完成。")
                    image = ctrl.images.workspace.directory / ctrl.selected / 'original.png'
                    if not image.is_file():
                        raise ValueError("当前图片无法读取，请重新上传。")
                    image = str(image)
                return execute(image, title, values)
            except ValueError as error:
                raise gr.Error(str(error)) from None

        importer.upload(imported, importer, [name, *fields])
        save.click(saved, [name, *fields], template_file)
        run.click(submitted, [picture, name, *fields], [gallery, summary, details, bundle], concurrency_id="models", concurrency_limit=1)
        if studio is None:
            picture.change(lambda: ([], "", None, None), outputs=[gallery, summary, details, bundle], queue=False)
