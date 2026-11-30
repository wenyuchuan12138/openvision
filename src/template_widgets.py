"""Notebook-native template editor, import/export and batch results."""
import json
from src.check_templates import parse_template, run_template, export_results
from src.template_editor import TemplateEditor


def template_widgets(session, upload_image, single_button):
    import ipywidgets as w
    from IPython.display import display, clear_output
    editor = TemplateEditor()
    importer = w.FileUpload(accept=".json", multiple=False, description="导入模板")
    save = w.Button(description="下载模板")
    run = w.Button(description="执行所有检查", button_style="primary")
    output = w.Output()
    def imported(_):
        with output:
            clear_output()
            try:
                values = importer.value
                item = next(iter(values.values())) if isinstance(values, dict) else values[0]
                text = bytes(item["content"]).decode("utf-8-sig")
                editor.load(text)
                print("模板已导入。")
            except Exception as error:
                print(f"导入失败：{error}")
    def saved(_):
        with output:
            try:
                data = parse_template(editor.text())
                path = session.directory / "template.json"
                path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
                from google.colab import files
                files.download(str(path))
            except Exception as error:
                print(f"保存失败：{error}")
    def executed(_):
        run.disabled = single_button.disabled = upload_image.disabled = True
        importer.disabled = save.disabled = True
        editor.set_busy(True)
        with output:
            clear_output(wait=True)
            try:
                if not session.image_path:
                    raise ValueError("请先在上方上传图片。")
                print("逐条检查中；每条指令独立执行，可能需要较长时间。")
                report, pictures = run_template(session.api, session.image_path, editor.text())
                for row in report["checks"]:
                    print(f"{row['name']}：{row['execution']}\n{row['message']}")
                    if row.get("image") in pictures:
                        display(pictures[row["image"]])
                path = export_results(session.directory / "checks.zip", report, pictures)
                from google.colab import files
                files.download(str(path))
            except Exception as error:
                print(f"模板未完成：{error}")
            finally:
                run.disabled = single_button.disabled = upload_image.disabled = False
                importer.disabled = save.disabled = False
                editor.set_busy(False)
    importer.observe(imported, names="value")
    save.on_click(saved)
    run.on_click(executed)
    panel = w.Accordion(children=[w.VBox([w.HTML("添加检查并选择场景。执行完成不表示合格。模板可下载保存，下次导入复用。"), editor.widget, w.HBox([importer, save, run]), output])])
    panel.set_title(0, "自定义检查模板")
    return panel
