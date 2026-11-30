"""Optional loopback-only camera demo; does not use a public relay."""
import os
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    os.chdir(root)
    os.environ.setdefault('YOLO_CONFIG_DIR', str(root / '.runtime/yolo'))
    import gradio as gr
    from PIL import Image
    from src.camera_workbench import CameraSession, build_camera_workbench
    print('正在准备本机检测模型…', flush=True)
    session = CameraSession()
    session.configure('人')
    _, message = session.process(Image.new('RGB', (640, 480)))
    session.close()
    if message.startswith(('识别未完成', '模型忙')):
        raise RuntimeError(message)
    with gr.Blocks(title='OpenVision 本机摄像头', analytics_enabled=False) as page:
        gr.Markdown('# 本机摄像头识别\n画面在本电脑处理，不经过 Colab 或公网代理。关闭镜头使用下方按钮；退出服务可关闭启动窗口。')
        build_camera_workbench()
    page.launch(server_name='127.0.0.1', share=False, inbrowser=True)


if __name__ == '__main__':
    main()
