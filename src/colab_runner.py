"""Notebook-native interaction: no public web server or paid endpoint required."""
import io
import json
import tempfile
import zipfile
from pathlib import Path
from PIL import Image, ImageOps


class NotebookSession:
    def __init__(self, backend=None):
        if backend is None:
            import app as backend
        self.backend = backend
        self._temporary = tempfile.TemporaryDirectory(prefix="openvision-notebook-")
        self.directory = Path(self._temporary.name)
        self.image_path = None
        self.state = {}
        self.last_result = None
        self.mode = None

    def load_image(self, content):
        self.image_path, self.state, self.last_result = None, {}, None
        if len(content) > 40*1024*1024:
            raise ValueError("图片文件请小于 40 MB。")
        with Image.open(io.BytesIO(bytes(content))) as source:
            if source.width*source.height > 25_000_000:
                raise ValueError("图片请小于 2500 万像素。")
            image = ImageOps.exif_transpose(source).convert("RGB")
        path = self.directory / "input.png"
        image.save(path)
        self.image_path, self.state, self.last_result = str(path), {}, None
        return image

    def ask(self, query, mode="通用图片理解", threshold=.3, text_threshold=.25, use_ppe=True):
        self.last_result = None
        if self.image_path is None:
            raise ValueError("先上传图片。")
        if mode != self.mode:
            self.state = {}
            self.mode = mode
        if mode == "通用图片理解":
            picture, messages, details, self.state = self.backend.general_submit(
                self.image_path, query, threshold, text_threshold, self.state)
            message = messages[-1]["content"]
        elif mode == "工地安全检测":
            picture, _, message, detections = self.backend.construction_submit(
                self.image_path, threshold, text_threshold, "仅目标检测", use_ppe)
            details = {"detections": detections}
        else:
            raise ValueError("未知模式。")
        self.last_result = {"picture": picture, "message": message, "details": details,
                            "query": query, "mode": mode}
        return self.last_result

    def export(self):
        if self.last_result is None:
            raise ValueError("先完成一次识别。")
        result = self.last_result
        result["picture"].save(self.directory / "result.png")
        data = {key: value for key, value in result.items() if key != "picture"}
        (self.directory / "report.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        path = self.directory / "openvision_result.zip"
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as bundle:
            bundle.write(self.directory / "result.png", "result.png")
            bundle.write(self.directory / "report.json", "report.json")
        return path

    def close(self):
        self._temporary.cleanup()


def show_notebook_ui():
    import ipywidgets as widgets
    from IPython.display import display, clear_output
    session = NotebookSession()
    upload = widgets.FileUpload(accept="image/*", multiple=False, description="上传图片")
    mode = widgets.Dropdown(options=["通用图片理解", "工地安全检测"], description="功能")
    query = widgets.Textarea(value="框出所有人", description="指令", placeholder="框出红色杯子 / 只保留左边的 / 有几个")
    button = widgets.Button(description="识别 / 追问", button_style="primary")
    download = widgets.Button(description="下载本次结果")
    output = widgets.Output()

    def uploaded(change):
        with output:
            clear_output(wait=True)
            try:
                values = upload.value
                item = next(iter(values.values())) if isinstance(values, dict) else values[0]
                image = session.load_image(item["content"])
                thumbnail = image.copy()
                thumbnail.thumbnail((800, 600))
                display(thumbnail)
                print("图片已载入，上一张图片的对话已清空。")
            except Exception as error:
                print(f"图片载入失败：{error}")

    def submitted(_):
        button.disabled = upload.disabled = mode.disabled = True
        with output:
            clear_output(wait=True)
            print("处理中，首次使用会下载开源模型……")
            try:
                result = session.ask(query.value, mode.value)
                clear_output(wait=True)
                display(result["picture"])
                print(result["message"])
            except Exception as error:
                print(f"本次未完成：{error}\n不会自动切换到付费资源。")
            finally:
                button.disabled = upload.disabled = mode.disabled = False

    def exported(_):
        with output:
            try:
                path = session.export()
                from google.colab import files
                files.download(str(path))
            except Exception as error:
                print(f"导出未完成：{error}")

    upload.observe(uploaded, names="value")
    button.on_click(submitted)
    download.on_click(exported)
    display(widgets.VBox([widgets.HTML("<b>OpenVision：通用图片理解 / 工地特色检测</b>"),
                          upload, mode, query, widgets.HBox([button, download]), output]))
    return session
