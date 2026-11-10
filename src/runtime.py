"""Explicit execution profiles; no paid service clients or billing fallback."""
import os

COLAB = os.getenv("OPENVISION_COLAB") == "1"


def vlm_enabled():
    return bool(os.getenv("OPENVISION_VLM_MODEL"))


def runtime_description():
    if COLAB:
        return "Colab 免费 GPU 模式：在 Notebook 内交互；视觉理解为实验能力，资源不足时停止，不切换到付费服务。"
    if vlm_enabled():
        return "本地视觉模型模式：使用指定开源权重，无付费 API。"
    return "本地基础模式：支持常见中文物体、英文类别、画面半区筛选、计数和对象编号追问。属性/关系复核需配置本地模型或 Colab 免费 GPU。"
