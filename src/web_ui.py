"""Independent general-assistant and construction sessions in one Gradio app."""
import gradio as gr
from src.studio_web import StudioBlocks, build_studio


def build_ui(general_submit, construction_submit, construction_click):
    with StudioBlocks(title="OpenVision 识别工作台", fill_width=True, analytics_enabled=False, delete_cache=(3600, 3600)) as demo:
        gr.HTML('<header id="studio-brand"><span class="mark">OV</span><div><h1>OpenVision</h1><p>识别、跟踪与工地检查</p></div><span class="badge">图片 · 视频 · 实时摄像头</span></header>')
        build_studio()
        from src.camera_workbench import build_camera_workbench
        build_camera_workbench()
    return demo.queue(default_concurrency_limit=1)
