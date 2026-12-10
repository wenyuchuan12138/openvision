"""Notebook session API and compatibility entry for the unified workbench."""
import io
import json
import tempfile
import zipfile
from pathlib import Path
from PIL import Image, ImageOps


class NotebookSession:
    def __init__(self, backend=None):
        if backend is None:
            from src import recognition_service as backend
        self.backend = backend
        from src.recognition_api import RecognitionAPI
        self.api = RecognitionAPI(backend)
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
        scene = self.api.resolve_scene(mode)
        result = self.api.run(scene, self.image_path, query, self.state, threshold, text_threshold, use_ppe)
        self.state = result.state
        picture, message, details = result.picture, result.message, result.details
        self.last_result = {"picture": picture, "message": message, "details": details,
                            "query": query, "mode": mode, "schema_version": result.schema_version, "scene": result.scene}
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
        if hasattr(self, 'studio'):
            self.studio.close()
        if hasattr(self, 'video_workbench'):
            self.video_workbench.close()
        if hasattr(self, 'image_workbench'):
            self.image_workbench.close()
        self._temporary.cleanup()


def show_notebook_ui():
    """Open the unified workbench from an older Notebook cell."""
    from src.web_launch import launch_web

    return launch_web()
