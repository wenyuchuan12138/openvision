# OpenVision 智能图片识别

通用图片理解为默认入口，工地穿戴检测作为独立特色功能。

## 使用

- 本地：安装 requirements.txt，运行 `python app.py`。
- Colab 免费 GPU：按 [Colab 使用说明](COLAB_GUIDE.md) 打开 [Notebook](notebooks/openvision_colab.ipynb)。
- 生成 Colab 代码包：`python build_colab_bundle.py`，输出到 outputs/assistant_upgrade。
- 本地准备检测模型：`python download_evaluation_models.py`；工地专用模型：`python download_ppe_evaluation.py`。

## 能力与边界

支持常见中文物体、英文类别、画面半区筛选、计数和对象编号追问。复杂属性与关系通过可选 Qwen3-VL 开源模型复核；未配置模型时明确提示能力限制。工地功能保留人员、安全帽、背心、空间归属和可选 SAM 分割。

各会话独立，换图重置上下文。未检出不等于不存在或未佩戴。真实 Colab GPU 上的 Qwen 效果仍待验收；本地功能测试不代表复杂场景准确率。

## 验证

- `python -m unittest discover -s tests -q`
- `python smoke_visual_assistant.py`：本地真实模型与工地回归。
- `python smoke_general_scene.py`：非工地图片及追问测试。

模型、虚拟环境和 outputs 不应上传 GitHub。SH17 按研究用途使用，商业许可需另行确认。主要升级见 [修改记录](CHANGELOG.md)。
