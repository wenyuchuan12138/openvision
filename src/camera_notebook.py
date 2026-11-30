"""Notebook entry point for the shared standalone camera page."""


def open_camera_notebook():
    # Preserve the existing notebook command without the restricted iframe.
    from src.camera_standalone import launch_camera_page
    return launch_camera_page()


def camera_notebook():
    import ipywidgets as w
    output = w.Output()
    launch = w.Button(description='准备摄像头独立网页', button_style='success')

    def prepare(_):
        launch.disabled = True
        with output:
            output.clear_output()
            try:
                open_camera_notebook()
            except Exception as error:
                print('摄像头页面未启动：', error)
                launch.disabled = False

    launch.on_click(prepare)
    return w.VBox([w.HTML('点击后打开输出中的 HTTPS 链接，在独立网页开启或关闭摄像头。'
                         '切换 Notebook 标签不会关闭独立网页中的摄像头。'), launch, output])
