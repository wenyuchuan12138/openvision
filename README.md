# OpenVision 智能图片识别

默认进入统一识别工作台，支持图片、视频、工地检查、复核与项目备份。视频事件可直接定位人员关键帧，并下载运行报告；见 [工作台使用说明](STUDIO_GUIDE.md)。

## 结构

- `app.py` / `src/web_ui.py`：本地网页及事件适配。
- `src/recognition_service.py`：共享识别服务与模型复用，不依赖网页入口。
- `src/recognition_api.py`：统一结果格式和可扩展场景注册。
- `src/scenes.py`：统一场景名称和能力定义；`src/model_providers.py`：集中管理模型创建与复用。
- `src/colab_runner.py`：Notebook 会话 API 与旧启动单元兼容入口，旧单元直接打开统一工作台。
- `src/studio.py`：统一素材、任务、事件定位和报告导出；两个前端只做交互适配。
- `src/video_presenter.py` / `src/video_reports.py`：共享展示数据、事件导航和运行指标，不依赖 Gradio 或 Notebook 控件。

Colab 导出的报告增加 `schema_version` 和 `scene`，保留原有图片、文字、details、query 和 mode 字段。

## 使用

- 本地：安装 requirements.txt，运行 `python app.py`。
- Colab 免费 GPU：按 [Colab 使用说明](COLAB_GUIDE.md) 打开 [Notebook](notebooks/openvision_colab.ipynb)。
- Colab 从 GitHub 拉取代码，随后打开统一 HTTPS 网页；不再需要上传代码包。
- 本地准备检测模型：`python download_evaluation_models.py`；工地专用模型：`python download_ppe_evaluation.py`。

## 能力与边界

支持常见中文物体、英文类别、画面半区筛选、计数和对象编号追问。复杂属性与关系通过可选 Qwen3-VL 开源模型复核；未配置模型时明确提示能力限制。工地功能保留人员、安全帽、背心、空间归属和可选 SAM 分割。

各会话独立，换图重置上下文。未检出不等于不存在或未佩戴。真实 Colab GPU 上的 Qwen 效果仍待验收；本地功能测试不代表复杂场景准确率。

## 验证

- `python -m unittest discover -s tests -q`
- `python smoke_visual_assistant.py`：本地真实模型与工地回归。
- `python smoke_general_scene.py`：非工地图片及追问测试。
- `python smoke_full_upgrade.py`：规则、固定参考样本和合成视频的真实模型集成测试。

## 本次整体升级

工作台提供「图片与视频识别」和「摄像头识别」两个板块。场景规则、复核和验收集中在图片与视频板块。视频输出连续标注成片，并保留用于复核的关键帧和事件。历史验收记录见 [整体升级验收说明](UPGRADE_ACCEPTANCE.md)。

模型、虚拟环境和 outputs 不应上传 GitHub。SH17 按研究用途使用，商业许可需另行确认。主要升级见 [修改记录](CHANGELOG.md)。
## 自定义检查模板

本地与 Colab 网页均可在「规则与验收 → 检查模板」为当前图片配置多条检查，依次执行并下载结果。使用方法见 [Colab 使用说明](COLAB_GUIDE.md)。

## 图片工作台升级（2026-11-14）

支持单图或最多 20 张批量处理、工地配置、人工复核、历史和项目恢复。操作流程见 [工作台使用说明](STUDIO_GUIDE.md)。

## 视频工作台

视频支持通用目标和工地人员的连续跟踪。工地任务可查看穿戴事件、复核关键帧，并保存标注 MP4 和项目备份。使用方法见 [视频工作台说明](VIDEO_WORKBENCH_GUIDE.md)。
