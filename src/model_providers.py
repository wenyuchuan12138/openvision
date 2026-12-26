"""Lazy model providers shared by all recognition scenes."""
import os
from pathlib import Path
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).resolve().parents[1] / ".runtime/yolo"))
Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)
from functools import lru_cache
from src.runtime import vlm_enabled
from src.detector import GroundingDINODetector
from src.yolo_detector import YOLODetector
from src.pose_detector import YOLOPoseDetector
from src.ppe_detector import PPEDetector, resolve_ppe_weights
from src.segmenter import SAMSegmenter

# 初始化YOLO模型
@lru_cache(maxsize=1)
def get_yolo_detector():
    return YOLODetector()

#初始化
@lru_cache(maxsize=1)
def get_pose_detector():
    return YOLOPoseDetector()

# 全局加载Grounding DINO
@lru_cache(maxsize=1)
def get_detector():
    return GroundingDINODetector()


@lru_cache(maxsize=1)
def get_vlm():
    if not vlm_enabled():
        return None
    from src.vision_language import QwenVisionLanguage
    return QwenVisionLanguage()


# SAM延迟加载变量
# 先设置未None，表示程序启动时暂时不加载SAM
# 用户第一次选择“检测+SAM分割”后，再加载模型

segmenter = None
ppe_detector = None


def get_ppe_detector():
    global ppe_detector
    expected = resolve_ppe_weights()
    if ppe_detector is None or getattr(ppe_detector, "model_path", None) != expected:
        ppe_detector = PPEDetector(expected)
    return ppe_detector


def release_gpu_models():
    """Free cached heavy GPU models in the notebook process before training."""
    import gc
    global segmenter, ppe_detector
    segmenter = None
    ppe_detector = None
    for cached in (get_vlm, get_detector, get_yolo_detector, get_pose_detector):
        cached.cache_clear()
    try:
        from src.focus_enhancer import release_focus_enhancer
        release_focus_enhancer()
    except Exception:
        pass
    try:
        from src.zeroshot_ppe_verifier import release_zeroshot_ppe_verifier
        release_zeroshot_ppe_verifier()
    except Exception:
        pass
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

def get_segmenter():
    """
    获取SAM分割器

    功能：
    1.第一次调用时加载SAM模型
    2.后续调用时直接复用已加载过的模型
    3.避免每次检测都重新加载SAM

    返回：
        SAMSegmenter对象
    """

    global segmenter

    # 延迟加载SAM模型
    if segmenter is None:
        print("第一次使用SAM,正在加载分割模型......")

        segmenter = SAMSegmenter(
            model_id = "facebook/sam-vit-base",
            device = None
        )

    return segmenter

