"""Shared, versioned result contract for UI, notebooks and future scene adapters."""
from dataclasses import dataclass, field
from typing import Any
from src.scenes import BUILTIN_SCENES, Scene
from src.execution_context import serialized, SMALL_OBJECTS


@dataclass
class RecognitionResult:
    picture: Any
    message: str
    details: dict
    state: dict = field(default_factory=dict)
    scene: str = "general"
    schema_version: int = 1

    def report(self):
        return {"schema_version": self.schema_version, "scene": self.scene,
                "message": self.message, "details": self.details}


class RecognitionAPI:
    """Explicit scene registry; adding a scene does not require editing the UI service."""
    def __init__(self, backend=None):
        self.accepts_image_frames = backend is None
        if backend is None:
            from src import recognition_service as backend
        self.backend = backend
        self.handlers = {
            "general": self._general,
            "construction": self._construction,
            "traffic": self._traffic,
        }
        self.scenes = {scene.key: scene for scene in BUILTIN_SCENES}

    def register(self, name, handler, title=None, supports_followup=False):
        if not name or name in self.handlers or not callable(handler):
            raise ValueError("场景名称必须唯一，处理器必须可调用。")
        self.handlers[name] = handler
        self.scenes[name] = Scene(name, title or name, supports_followup)

    def available_scenes(self):
        return tuple(self.scenes.values())

    def resolve_scene(self, title_or_key):
        if title_or_key in self.scenes:
            return title_or_key
        matches = [s.key for s in self.scenes.values() if s.title == title_or_key]
        if len(matches) != 1:
            raise ValueError("未知或不唯一的场景名称。")
        return matches[0]

    @serialized
    def run(self, scene, image, query="", state=None, threshold=.3, text_threshold=.25, use_ppe=True, small_objects=False):
        if scene not in self.handlers:
            raise ValueError(f"未注册场景：{scene}")
        token = SMALL_OBJECTS.set(bool(small_objects))
        try:
            result = self.handlers[scene](image, query, state or {}, threshold, text_threshold, use_ppe)
        finally:
            SMALL_OBJECTS.reset(token)
        if not isinstance(result, RecognitionResult) or result.scene != scene:
            raise TypeError("场景处理器必须返回场景名称一致的 RecognitionResult。")
        return result

    def _general(self, image, query, state, threshold, text_threshold, use_ppe):
        picture, messages, details, state = self.backend.general_submit(image, query, threshold, text_threshold, state)
        return RecognitionResult(picture, messages[-1]["content"], details, state)

    def _construction(self, image, query, state, threshold, text_threshold, use_ppe):
        if hasattr(self.backend, "construction_result"):
            picture, _, message, details = self.backend.construction_result(image, threshold, text_threshold, use_ppe)
            return RecognitionResult(picture, message, details, scene="construction")
        picture, _, message, detections = self.backend.construction_submit(image, threshold, text_threshold, "仅目标检测", use_ppe)
        return RecognitionResult(picture, message, {"detections": detections}, scene="construction")

    def _traffic(self, image, query, state, threshold, text_threshold, use_ppe):
        if hasattr(self.backend, "traffic_result"):
            picture, _, message, details = self.backend.traffic_result(image, threshold, text_threshold)
            return RecognitionResult(picture, message, details, scene="traffic")
        picture, _, message, detections = self.backend.traffic_submit(image, threshold, text_threshold)
        return RecognitionResult(picture, message, {"detections": detections}, scene="traffic")
