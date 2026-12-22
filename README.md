# OpenVision 智能视觉识别工作台

统一网页工作台包含 **「图片与视频识别」** 与 **「摄像头识别」** 两个核心板块，支持通用开放词汇识别、工地安全穿戴检查、视频连续追踪与检索回放、摄像头实时框选超分增强、人工复核及项目导出。

## 快速开始

- **本地启动**：安装 `requirements.txt`，运行 `python app.py`（默认仅监听本机，不生成公网链接）。
- **Colab 免费 GPU**：打开 [notebooks/openvision_colab.ipynb](notebooks/openvision_colab.ipynb)，按步骤从 GitHub 拉取代码并启动统一 HTTPS 网页，无需上传代码包。详见 [Colab 使用说明](COLAB_GUIDE.md)。
- **模型准备**：
  - 通用检测模型：`python download_evaluation_models.py`
  - 工地 PPE 模型：`python download_ppe_evaluation.py`

## 核心功能

- **图片与视频识别**：
  - 支持单图/批量图片（最多 20 张）及单个视频（≤200 MB）识别，支持通用识别与工地检查两种模式。
  - **图片**：支持中文/英文开放词汇目标定位、画面半区筛选、计数、对象编号追问（可选 Qwen3-VL 复核）、人工复核与纠错样本导出。
  - **视频**：基于连续跟踪输出带检测框与轨迹的完整标注 MP4，支持视频自然语言检索与轨迹回放、工地穿戴事件定位、关键帧复核及运行报告导出。
- **摄像头识别**：
  - 浏览器端实时取景与目标跟踪（支持框选区域超分 + SAHI 分块增强、小目标放大视窗、工地逐人穿戴状态合并展示）。

## 项目结构

- `app.py` / `src/web_ui.py` / `src/web_launch.py`：本地与 Colab 统一网页入口与启动器。
- `src/studio_web.py` / `src/studio.py`：图片与视频识别工作台前端及任务会话管理。
- `src/camera_workbench.py` / `src/camera_detector.py` / `src/camera_construction.py` / `src/focus_enhancer.py`：摄像头实时检测、框选超分增强与工地状态聚合；前端交互位于 `src/camera_browser.js` 与 `src/camera_tracking.js`。
- `src/recognition_service.py` / `src/recognition_api.py` / `src/scenes.py` / `src/model_providers.py`：共享识别服务、统一结果协议、场景注册与模型复用。
- `src/video_workspace.py` / `src/supervision_video.py` / `src/video_tracking.py` / `src/video_search.py` / `src/video_presenter.py` / `src/video_reports.py`：视频连续检测、Supervision 追踪渲染、检索回放与运行报告。
- `src/image_workspace.py` / `src/image_workbench.py` / `src/spatial_analyzer.py`：图片任务生命周期与工地空间穿戴判定。

## 验证与测试

- 单元测试：`python -m unittest discover -s tests -q`
- 前端跟踪逻辑测试：`node tests/test_camera_tracking.cjs`
- 本地真实模型回归：
  - `python smoke_visual_assistant.py`（工地回归）
  - `python smoke_general_scene.py`（通用场景及追问）
  - `python smoke_full_upgrade.py`（规则、参考样本与合成视频集成测试）

## 文档导航与边界说明

- 详细说明：[工作台使用说明](STUDIO_GUIDE.md) · [Colab 使用说明](COLAB_GUIDE.md) · [视频工作台说明](VIDEO_WORKBENCH_GUIDE.md) · [图片工作台说明](IMAGE_WORKBENCH_GUIDE.md) · [整体升级验收说明](UPGRADE_ACCEPTANCE.md) · [修改记录](CHANGELOG.md)。
- 各会话独立，换图重置上下文；未检出不等于不存在或未佩戴；未配置 Qwen3-VL 时复杂属性与关系会明确提示能力限制。
- 模型权重、虚拟环境与 `outputs/` 不应提交至 GitHub；SH17 权重按研究用途使用，商业许可需另行确认。
