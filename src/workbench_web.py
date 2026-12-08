"""Local web controls for the full analysis and validation workflow."""
from src import workbench as ops


def build_workbench_tabs(*, include_video=True, studio=None):
    import gradio as gr
    from src.scenes import GENERAL, CONSTRUCTION
    scenes = [(s.title, s.key) for s in (GENERAL, CONSTRUCTION)]
    def friendly(function):
        def call(*args):
            try:
                return function(*args)
            except (ValueError, OSError) as error:
                raise gr.Error(str(error)) from None
        return call

    with gr.Tab("场景规则"):
        gr.Markdown("填写要查找的目标及允许数量。上限 -1 表示不限。缺少目标或无法证明不存在时会返回无法判断；多条规则需同时满足。")
        image = gr.Image(type="filepath", label="检查图片") if studio is None else studio
        if studio is not None:
            gr.Markdown("检查工作台选中的图片。只上传了一张时可直接运行。")
        rows = gr.Dataframe(headers=["规则名称", "完整查找指令", "数量下限", "数量上限 (-1 不限)"],
                            datatype=["str", "str", "number", "number"], type="array", column_count=4,
                            value=[["人员在场", "框出所有人", 1, -1]], label="规则配置（最多 8 条）")
        helmet = gr.Checkbox(label="要求所有已检测人员佩戴安全帽")
        vest = gr.Checkbox(label="要求所有已检测人员穿反光背心")
        imported_rules = gr.File(file_types=[".json"], type="filepath", label="导入 rules.json")
        save_rules = gr.Button("保存规则配置")
        rule_file = gr.File(label="下载规则配置", interactive=False)
        imported_rules.upload(friendly(ops.import_rules), imported_rules, [rows, helmet, vest])
        save_rules.click(friendly(ops.export_rules), [rows, helmet, vest], rule_file)
        run = gr.Button("检查全部规则", variant="primary")
        gallery, report, bundle = gr.Gallery(label="证据图片", columns=2), gr.JSON(label="三态判断及证据"), gr.File(label="下载规则及结果", interactive=False)
        def check(source, rows, helmet, vest):
            path = source if studio is None else source.selected_image_path()
            return ops.check_rules(path, ops.rules_from_rows(rows, helmet, vest))

        run.click(friendly(check), [image, rows, helmet, vest], [gallery, report, bundle],
                  concurrency_id="models", concurrency_limit=1)
        if studio is None:
            image.change(lambda: ([], None, None), outputs=[gallery, report, bundle], queue=False)

    with gr.Tab("人工纠错与验收"):
        gr.Markdown("先识别，再修改标注 JSON：删除误报、补充漏检、修正类别与坐标。bbox 为 [左, 上, 右, 下] 像素坐标；保留目标英文类别。只标注本次指令要求的目标。样本包包含原图，供你本地保存和复测。")
        context = gr.State({})
        image = gr.Image(type="filepath", label="待复核图片") if studio is None else studio
        if studio is not None:
            gr.Markdown("为工作台选中的图片生成标注。只上传了一张时可直接运行。")
        query = gr.Textbox(value="框出所有人", label="完整检测指令")
        scene = gr.Dropdown(choices=scenes, value="general", label="场景")
        detect = gr.Button("生成待复核结果")
        annotated = gr.Image(label="模型结果")
        expected = gr.Textbox(label="人工正确标注 JSON", lines=12)
        details = gr.JSON(label="原始检测及待确认信息")
        note = gr.Textbox(label="纠错备注（遮挡、误报原因等）")
        confirmed = gr.Checkbox(label="我已逐框复核，并补齐本指令范围的漏检、删除误报")
        save = gr.Button("保存人工复核样本")
        sample = gr.File(label="下载复核样本", interactive=False)
        def detect_review(source, query, scene):
            path = source if studio is None else source.selected_image_path()
            return ops.review_detect(path, query, scene)

        detect.click(friendly(detect_review), [image, query, scene], [annotated, expected, details, context], concurrency_id="models", concurrency_limit=1).then(lambda: (False, None), outputs=[confirmed, sample])
        save.click(friendly(ops.review_save), [context, expected, note, confirmed], sample)
        for component in ((image, query, scene) if studio is None else (query, scene)):
            component.change(lambda: ({}, None, "", None, False, None), outputs=[context, annotated, expected, details, confirmed, sample], queue=False)
        expected.input(lambda: (False, None), outputs=[confirmed, sample], queue=False)
        samples = gr.File(file_count="multiple", file_types=[".zip"], type="filepath", label="上传固定验收样本集（1～30 个复核包）")
        evaluate = gr.Button("对比保存版本与当前版本")
        metrics, metrics_file = gr.JSON(label="误报、漏报、Precision / Recall / F1"), gr.File(label="下载验收报告", interactive=False)
        evaluate.click(friendly(ops.evaluate_samples), samples, [metrics, metrics_file], concurrency_id="models", concurrency_limit=1)

    if not include_video:
        return

    with gr.Tab("视频分析"):
        gr.Markdown("上传短视频进行有界抽帧、目标跟踪和事件合并。连续三次采样匹配才标记持续出现；不会检查未采样时段。轨迹编号可能因遮挡、快速移动或镜头切换改变。")
        video = gr.File(file_types=[".mp4", ".avi", ".mov", ".mkv"], type="filepath", label="视频（最大 200 MB）")
        query = gr.Textbox(value="框出所有人", label="完整目标指令（工地模式使用内置流程）")
        scene = gr.Dropdown(choices=scenes, value="general", label="场景")
        interval = gr.Slider(1, 60, value=2, step=1, label="采样间隔（秒）")
        limit = gr.Slider(1, 60, value=30, step=1, label="最多分析帧数")
        run = gr.Button("开始视频分析", variant="primary")
        frames, report, bundle = gr.Gallery(label="跟踪结果帧", columns=3), gr.JSON(label="时间线与合并事件"), gr.File(label="下载结果帧及时间线", interactive=False)
        run.click(friendly(ops.video_run), [video, query, scene, interval, limit], [frames, report, bundle], concurrency_id="models", concurrency_limit=1)
        video.change(lambda: ([], None, None), outputs=[frames, report, bundle], queue=False)
