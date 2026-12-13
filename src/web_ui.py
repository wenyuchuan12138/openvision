"""Build the two workspaces served by the Gradio entry point."""
import gradio as gr

from src.camera_workbench import build_camera_workbench
from src.studio_web import StudioBlocks, build_studio


def build_ui():
    with StudioBlocks(
        title="OpenVision 识别工作台",
        fill_width=True,
        analytics_enabled=False,
        delete_cache=(3600, 3600),
    ) as demo:
        gr.HTML(
            '<header id="studio-brand"><span class="mark" aria-hidden="true">OV</span>'
            '<div><h1>OpenVision</h1><p>识别、跟踪与工地检查</p></div></header>'
        )
        with gr.Tabs(selected="studio", elem_id="ov-workspaces"):
            build_studio()
            build_camera_workbench()
    return demo.queue(default_concurrency_limit=1)
