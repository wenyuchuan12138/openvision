"""Notebook-native rule, review, benchmark and video controls."""
import json
from pathlib import Path

from src import workbench as ops


def workbench_widgets(session, upload_image, single_button):
    import ipywidgets as w
    from IPython.display import display, clear_output
    from src.scenes import GENERAL, CONSTRUCTION
    scenes = [(s.title, s.key) for s in (GENERAL, CONSTRUCTION)]
    output = w.Output()
    controls = [upload_image, single_button]

    def download(path):
        from google.colab import files
        files.download(str(path))

    def action(button, operation):
        controls.append(button)
        def clicked(_):
            previous = [(c, c.disabled) for c in controls]
            for c, _ in previous:
                c.disabled = True
            with output:
                clear_output(wait=True)
                print("处理中；任务逐项执行，视频和验收样本较多时需要等待。")
                try:
                    operation()
                except Exception as error:
                    print(f"未完成：{error}")
                finally:
                    for c, disabled in previous:
                        c.disabled = disabled
        button.on_click(clicked)

    rule_rows, rule_boxes = [], []
    for i in range(8):
        enabled = w.Checkbox(value=i == 0, description="启用此规则")
        name = w.Text(value="人员在场" if i == 0 else "", description="规则名称")
        query = w.Text(value="框出所有人" if i == 0 else "", description="完整指令", layout=w.Layout(width="95%"))
        low = w.BoundedIntText(value=1, min=0, max=10000, description="数量下限")
        high = w.IntText(value=-1, description="数量上限")
        rule_rows.append((enabled, name, query, low, high))
        controls.extend([enabled, name, query, low, high])
        rule_boxes.append(w.VBox([enabled, name, query, low, high]))
    accordion = w.Accordion(children=rule_boxes)
    for i in range(8):
        accordion.set_title(i, f"规则 {i + 1}")
    rule_run = w.Button(description="检查全部规则", button_style="primary")
    helmet = w.Checkbox(description="要求已检测人员均戴安全帽")
    vest = w.Checkbox(description="要求已检测人员均穿反光背心")
    controls.extend([helmet, vest])
    rule_import = w.FileUpload(accept=".json", multiple=False, description="导入规则")
    rule_save = w.Button(description="下载规则配置")
    controls.append(rule_import)
    def collect_rules():
        return [[n.value, q.value, low.value, high.value] for enabled, n, q, low, high in rule_rows if enabled.value]
    def import_rules(_):
        with output:
            try:
                items = list(rule_import.value.values()) if isinstance(rule_import.value, dict) else list(rule_import.value)
                if not items or len(items[0]["content"]) > 80000:
                    raise ValueError("请选择小于 80 KB 的规则文件。")
                path = session.directory / "import_rules.json"
                path.write_bytes(bytes(items[0]["content"]))
                rows, required_helmet, required_vest = ops.import_rules(path)
                for i, (enabled, name, query, low, high) in enumerate(rule_rows):
                    enabled.value = i < len(rows)
                    if i < len(rows):
                        name.value, query.value, low.value, high.value = rows[i]
                helmet.value, vest.value = required_helmet, required_vest
                print("规则已导入。")
            except Exception as error:
                print(f"导入失败：{error}")
    rule_import.observe(import_rules, names="value")
    action(rule_save, lambda: download(ops.export_rules(collect_rules(), helmet.value, vest.value)))
    def rules():
        rows = collect_rules()
        gallery, report, path = ops.check_rules(session.image_path, ops.rules_from_rows(rows, helmet.value, vest.value), session.api)
        print("整体判断：", report["status"])
        for row in report["rules"]:
            print(row["name"], row["status"], row["reason"])
        for picture, name in gallery:
            print(name)
            display(picture)
        download(path)
    action(rule_run, rules)
    rule_panel = w.VBox([w.HTML("使用上方图片。上限 -1 表示不限；含穿戴要求总计最多 8 条规则，未检出不证明不存在。"), accordion, helmet, vest, rule_import, rule_save, rule_run])

    review_context = {}
    review_query = w.Text(value="框出所有人", description="复核指令", layout=w.Layout(width="95%"))
    review_scene = w.Dropdown(options=scenes, value="general", description="场景")
    detect = w.Button(description="生成待复核结果")
    expected = w.Textarea(description="正确标注", layout=w.Layout(width="100%", height="250px"))
    note = w.Text(description="纠错备注", layout=w.Layout(width="95%"))
    confirmed = w.Checkbox(description="已逐框复核，补齐漏检并删除误报", value=False, indent=False)
    save = w.Button(description="保存复核样本")
    controls.extend([review_query, review_scene, expected, note, confirmed])
    def invalidate(_):
        review_context.clear()
        confirmed.value = False
    for control in (upload_image, review_query, review_scene):
        control.observe(invalidate, names="value")
    expected.observe(lambda _: setattr(confirmed, "value", False), names="value")
    def detect_review():
        review_context.clear()
        confirmed.value = False
        picture, text, report, context = ops.review_detect(session.image_path, review_query.value, review_scene.value, session.api)
        expected.value = text
        review_context.update(context)
        display(picture)
        print(report["message"])
        print("请修改正确标注，确认后保存。样本包包含原图。")
    action(detect, detect_review)
    action(save, lambda: download(ops.review_save(review_context, expected.value, note.value, confirmed.value)))
    samples = w.FileUpload(accept=".zip", multiple=True, description="上传复核样本")
    evaluate = w.Button(description="运行版本对比验收")
    controls.append(samples)

    def uploaded_items(uploader):
        return list(uploader.value.values()) if isinstance(uploader.value, dict) else list(uploader.value)

    def evaluate_now():
        items = uploaded_items(samples)
        if not 1 <= len(items) <= 30:
            raise ValueError("请选择 1～30 个样本包。")
        directory = ops.output_directory()
        paths = []
        for i, item in enumerate(items):
            if len(item["content"]) > 42 * 1024**2:
                raise ValueError("单个样本包过大。")
            path = directory / f"sample_{i}.zip"
            path.write_bytes(bytes(item["content"]))
            paths.append(str(path))
        report, path = ops.evaluate_samples(paths, session.api)
        print(json.dumps({"aggregate": report["aggregate"], "failed_samples": report["failed_samples"]}, ensure_ascii=False, indent=2))
        download(path)
    action(evaluate, evaluate_now)
    review_panel = w.VBox([w.HTML("使用上方图片。标注 JSON 中每个目标包含 label 和 bbox：[左,上,右,下] 像素坐标。只标注本次指令要求的目标；保留英文类别。"),
                           review_query, review_scene, detect, expected, note, confirmed, save, samples, evaluate])

    video = w.FileUpload(accept=".mp4,.avi,.mov,.mkv", multiple=False, description="上传视频")
    video_query = w.Text(value="框出所有人", description="视频指令", layout=w.Layout(width="95%"))
    video_scene = w.Dropdown(options=scenes, value="general", description="场景")
    interval = w.BoundedIntText(value=2, min=1, max=60, description="间隔秒数")
    limit = w.BoundedIntText(value=30, min=1, max=60, description="最多帧数")
    video_button = w.Button(description="分析视频", button_style="primary")
    controls.extend([video, video_query, video_scene, interval, limit])
    def process_video():
        items = uploaded_items(video)
        if not items or len(items[0]["content"]) > 200 * 1024**2:
            raise ValueError("请选择不超过 200 MB 的视频。")
        directory = ops.output_directory()
        suffix = Path(items[0].get("name", "video.mp4")).suffix.lower()
        if suffix not in (".mp4", ".avi", ".mov", ".mkv"):
            raise ValueError("视频格式不支持。")
        path = directory / ("input" + suffix)
        path.write_bytes(bytes(items[0]["content"]))
        gallery, report, bundle = ops.video_run(str(path), video_query.value, video_scene.value, interval.value, limit.value, session.api)
        print(f"分析 {len(report['frames'])} 个采样点；合并为 {len(report['events'])} 条轨迹。因上限截断：{report['truncated']}")
        print(report["note"])
        for picture, name in gallery[:12]:
            print(name)
            display(picture)
        print("页面最多预览 12 帧；下载包包含全部结果帧和时间线。")
        download(bundle)
    action(video_button, process_video)
    video_panel = w.VBox([w.HTML("视频最大 200 MB。抽帧分析与跟踪不会覆盖未采样时段；轨迹编号不代表人员身份。"), video, video_query, video_scene, interval, limit, video_button])
    tabs = w.Tab(children=[rule_panel, review_panel, video_panel])
    for i, title in enumerate(("场景规则", "人工纠错与验收", "视频分析")):
        tabs.set_title(i, title)
    return w.VBox([tabs, output])
