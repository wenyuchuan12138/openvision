"""Explicit, password-protected Colab camera page outside notebook iframes."""
import secrets


def launch_camera_page():
    import gradio as gr
    from src.camera_workbench import build_camera_workbench, CameraSession
    from PIL import Image

    print('正在准备 Grounding DINO 与 YOLO-World 联合检测；首次需要下载权重，完成后再显示网页链接。', flush=True)
    warmup = CameraSession()
    warmup.configure('所有物体')
    _, message = warmup.process(Image.new('RGB', (640, 480)))
    warmup.close()
    if message.startswith('识别未完成') or message.startswith('模型忙'):
        raise RuntimeError('摄像头模型尚未就绪：' + message)

    password = secrets.token_urlsafe(18)
    with gr.Blocks(title='OpenVision 摄像头', analytics_enabled=False,
                   delete_cache=(300, 300)) as page:
        gr.Markdown('# OpenVision 摄像头\n请在独立浏览器标签页使用。画面经 Gradio 临时代理发送到当前 Colab 运行时。')
        build_camera_workbench()
    print('登录用户名：openvision')
    print('本次临时密码：', password)
    print('请打开下方 https://…gradio.live 链接；不要使用 Notebook 内嵌页面。')
    try:
        page.queue().launch(share=True, inline=False, auth=('openvision', password),
                            show_error=False)
    except Exception:
        page.close()
        raise
    return page
