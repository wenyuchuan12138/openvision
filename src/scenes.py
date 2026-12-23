"""Scene metadata shared by presentation layers; no model imports."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Scene:
    key: str
    title: str
    supports_followup: bool


GENERAL = Scene("general", "通用图片理解", True)
CONSTRUCTION = Scene("construction", "工地安全检测", False)
TRAFFIC = Scene("traffic", "违规车辆识别", False)
BUILTIN_SCENES = (GENERAL, CONSTRUCTION, TRAFFIC)
