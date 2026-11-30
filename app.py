"""Local Gradio entry point. Recognition logic lives in the shared service."""
import gradio as gr
from src import recognition_service as service
from src.recognition_service import get_detector, get_vlm, openvision_predict
from src.click_analyzer import find_clicked_object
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


def click_detection(detections, evt: gr.SelectData):
    """
    点击图片后显示目标信息
    """

    x = evt.index[0]

    y = evt.index[1]

    result = find_clicked_object(x, y, detections or [])

    text = ""

    for k, v in result.items():

        text +=(
            f"{k}: {v}\n\n"
        )

    return text

    
demo = build_ui(general_submit, construction_submit, click_detection)

if __name__ == "__main__":
    demo.launch(share=False)
