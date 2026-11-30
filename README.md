# OpenVision 智能图片识别

默认进入统一识别工作台，支持图片、视频、工地检查、复核与项目备份。视频事件可直接定位人员关键帧，并下载运行报告；见 [工作台使用说明](STUDIO_GUIDE.md)。

## 结构

- `app.py` / `src/web_ui.py`：本地网页及事件适配。
- `src/recognition_service.py`：共享识别服务与模型复用，不依赖网页入口。
- `src/recognition_api.py`：统一结果格式和可扩展场景注册。
- `src/scenes.py`：统一场景名称和能力定义；`src/model_providers.py`：集中管理模型创建与复用。
- `src/colab_runner.py`：Notebook 交互，通过共享 API 调用通用和工地场景。
- `src/studio.py`：统一素材、任务、事件定位和报告导出；两个前端只做交互适配。
- `src/video_presenter.py` / `src/video_reports.py`：共享展示数据、事件导航和运行指标，不依赖 Gradio 或 Notebook 控件。

Colab 导出的报告增加 `schema_version` 和 `scene`，保留原有图片、文字、details、query 和 mode 字段。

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
- `python smoke_full_upgrade.py`：规则、固定参考样本和合成视频的真实模型集成测试。

## 本次整体升级

新增“场景规则”“人工纠错与验收”“视频分析”入口，两端均可使用。支持三态规则判断、复核样本保存与版本效果对比、视频抽帧跟踪和连续事件合并；复杂条件支持多关系和全图加局部图复核。详细范围、验收步骤与未验证的精度问题见 [整体升级验收说明](UPGRADE_ACCEPTANCE.md)。

模型、虚拟环境和 outputs 不应上传 GitHub。SH17 按研究用途使用，商业许可需另行确认。主要升级见 [修改记录](CHANGELOG.md)。
## 自定义检查模板

本地网页的“检查模板”标签页和 Colab 表单均支持配置多条检查，选择通用识别或工地场景，填写指令后一次串行执行并下载各条结果图片与报告。模板以 JSON 导入、导出，两端互通，无需手写 JSON；执行完成不代表合格。使用方法见 [COLAB_GUIDE.md](COLAB_GUIDE.md) 的“自定义检查模板”部分。

## 图片工作台升级（2026-11-14）

默认使用新的图片工作台：单图/最多 20 张批量、工地配置、人工复核、主动保存历史和项目恢复。使用流程、数据保存位置和验收范围见 [IMAGE_WORKBENCH_GUIDE.md](IMAGE_WORKBENCH_GUIDE.md)。原入口、模板、数量规则和视频位于高级兼容区域。本次不替换权重、不训练新模型。

## 视频工作台

新增 ByteTrack 人员跟踪、按时间融合的工地穿戴证据、事件时间线、独立复核和项目保存恢复。原有通用视频入口保留。使用方法与限制见 [视频工作台说明](VIDEO_WORKBENCH_GUIDE.md)。本轮不更换检测模型，不承诺实时监控性能。
