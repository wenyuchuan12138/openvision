"""Local Gradio entry point. Recognition logic lives in the shared service."""
import gradio as gr
from src import recognition_service as service
from src.recognition_service import get_detector, get_vlm, openvision_predict
from src.query_plan import QueryError
from src.web_ui import build_ui


def general_submit(*args):
    try:
        return service.general_submit(*args)
    except QueryError as error:
        raise gr.Error(str(error)) from None


def construction_submit(*args):
    try:
        return service.construction_submit(*args)
    except QueryError as error:
        raise gr.Error(str(error)) from None


demo = build_ui()

if __name__ == "__main__":
    demo.launch(share=False)
