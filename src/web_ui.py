"""Independent general-assistant and construction sessions in one Gradio app."""
import os
import gradio as gr
from src.runtime import runtime_description
from src.scenes import GENERAL, CONSTRUCTION
from src.ppe_detector import DEFAULT_PPE_WEIGHTS
from src.studio_web import StudioBlocks, build_studio


def build_ui(general_submit, construction_submit, construction_click):
    with StudioBlocks(title="OpenVision 识别工作台", fill_width=True, analytics_enabled=False, delete_cache=(3600, 3600)) as demo:
        gr.HTML('<header id="studio-brand"><span class="mark">OV</span><div><h1>OpenVision</h1><p>视觉识别与复核工作台</p></div><span class="badge">图片 / 视频 / 工地检查</span></header>')
        build_studio()
        from src.camera_workbench import build_camera_workbench
        build_camera_workbench()
        with gr.Tab('专业工具'):
            from src.image_workbench_web import build_image_workbench
            build_image_workbench()
            from src.video_workbench import build_video_workbench
            build_video_workbench()
            with gr.Tab(GENERAL.title):
                gr.Markdown(runtime_description())
                state = gr.State({}, time_to_live=3600)
                with gr.Row():
                    with gr.Column():
                        picture = gr.Image(type="filepath", label="上传图片")
                        question = gr.Textbox(label="查找条件或追问", placeholder="框出所有人 / 只保留左边的 / 有几个 / 第2个是什么")
                        gr.Examples(examples=[["框出所有人"], ["只保留左边的"], ["有几个"], ["第2个是什么"], ["框出桌上的红色杯子"]], inputs=question)
                        with gr.Accordion("检测参数", open=False):
                            threshold = gr.Slider(.1, .9, value=.3, step=.01, label="候选检测阈值")
                            text_threshold = gr.Slider(.1, .9, value=.25, step=.01, label="文本匹配阈值")
                        submit = gr.Button("识别 / 继续追问", variant="primary")
                        clear = gr.Button("清空本图对话")
                    with gr.Column():
                        annotated = gr.Image(type="pil", label="结果：绿色匹配，橙色待确认；编号可用于追问")
                        chat = gr.Chatbot(label="图片对话", render_markdown=False, height=300)
                        with gr.Accordion("对象和判断依据", open=False):
                            details = gr.JSON(label="结构化结果")
                inputs = [picture, question, threshold, text_threshold, state]
                outputs = [annotated, chat, details, state]
                submit.click(general_submit, inputs, outputs, concurrency_id="models", concurrency_limit=1)
                question.submit(general_submit, inputs, outputs, concurrency_id="models", concurrency_limit=1)
                picture.change(lambda: (None, [], None, {}), outputs=outputs, queue=False)
                clear.click(lambda: (None, [], None, {}), outputs=outputs, queue=False)
            with gr.Tab(CONSTRUCTION.title + " · 特色功能"):
                gr.Markdown("保留人员、安全帽、反光背心检测及穿戴关系分析。未检出不等于未佩戴；无法判断需要人工复核。")
                objects = gr.State([], time_to_live=3600)
                with gr.Row():
                    with gr.Column():
                        picture_ppe = gr.Image(type="filepath", label="工地图片")
                        confidence = gr.Slider(.1, .9, value=.3, step=.01, label="检测阈值")
                        text_confidence = gr.Slider(.1, .9, value=.25, step=.01, label="文本阈值")
                        modes = ["仅目标检测", "检测 + SAM分割"]
                        output_mode = gr.Radio(modes, value="仅目标检测", label="输出模式")
                        specialist = gr.Checkbox(value=DEFAULT_PPE_WEIGHTS.is_file(), label="装备专用模型复核（需先准备 SH17 权重）")
                        run = gr.Button("检查工地穿戴", variant="primary")
                    with gr.Column():
                        result = gr.Image(type="pil", label="工地检测结果")
                        segmentation = gr.Image(type="pil", label="分割结果（启用时）")
                        report = gr.Textbox(label="逐人检测报告", lines=15)
                        clicked = gr.Textbox(label="点击目标查看信息")
                run.click(construction_submit, [picture_ppe, confidence, text_confidence, output_mode, specialist],
                          [result, segmentation, report, objects], concurrency_id="models", concurrency_limit=1)
                result.select(construction_click, inputs=[objects], outputs=[clicked])
                picture_ppe.change(lambda: (None, None, "", [], ""), outputs=[result, segmentation, report, objects, clicked], queue=False)
            from src.template_web import build_template_tab
            build_template_tab()
            from src.workbench_web import build_workbench_tabs
            build_workbench_tabs()
    return demo.queue(default_concurrency_limit=1)
