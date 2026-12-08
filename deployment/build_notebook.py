"""Build the checked-in Colab entry notebook without notebook execution side effects."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def markdown(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip().splitlines(keepends=True)}


cells = [markdown("""
# OpenVision：Colab 免费 GPU 版

沿用 **VS Code 修改 → 上传 GitHub → Colab 拉取代码** 的流程。

- 通用功能：目标查找、属性/关系复核、画面位置筛选、计数、编号追问。
- 独立特色功能：工地人员、安全帽、背心与穿戴关系分析。
- 统一识别工作台：上传最多 20 张图片或 1 个视频，自动区分素材；结果、复核、参数、历史及视频事件集中在页签中，专业工具保留完整入口。
- 仅使用你手动选择的免费运行时。没有付费 API、购买 GPU 或扣费回退逻辑。
- Notebook 只负责启动 GPU 服务。所有识别功能在同一个独立 HTTPS 网页操作，无需上传代码包。

先在“运行时 → 更改运行时类型”选择免费的 GPU（例如可用的 T4）。没有免费 GPU 时停止，等待资源恢复，不需要升级付费方案。
免费 GPU 的可用性、时长与断开由 Colab 决定。此 Notebook 尚须在真实 Colab GPU 上完成验收；本地规则测试不代表视觉模型准确率。
"""), code('''
# 1. 检查免费 GPU，并准备代码。不会创建/购买任何计算资源。
import os, sys, subprocess, tempfile, re
from pathlib import Path
import torch

if not torch.cuda.is_available():
    raise RuntimeError("当前没有可用 GPU。请选择 Colab 免费 GPU；如果配额不可用，请停止并稍后再试。")
print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)
print("请确认你使用的是免费运行时；脚本不会购买资源。")

REPO_URL = "https://github.com/wenyuchuan12138/openvision.git" #@param {type:"string"}
BRANCH = "codex/unified-web" #@param {type:"string"}
if not re.fullmatch(r"https://github\\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", REPO_URL):
    raise ValueError("请输入不含令牌的 GitHub HTTPS 仓库地址。")
PROJECT_ROOT = Path(tempfile.mkdtemp(prefix="openvision-colab-"))
subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, REPO_URL, str(PROJECT_ROOT)], check=True)
if not (PROJECT_ROOT / "src/web_launch.py").is_file():
    raise RuntimeError("所选仓库分支尚未发布独立网页版本，请使用已更新的分支。")
import runpy
runpy.run_path(str(PROJECT_ROOT / "notebook_bootstrap.py"), run_name="__main__")
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))
print("代码目录:", PROJECT_ROOT)
'''), code('''
# 2. 安装项目依赖，保留 Colab 原有的 CUDA PyTorch。
from src.dependency_setup import ensure_dependencies
ensure_dependencies(PROJECT_ROOT / "requirements-colab.txt")
'''), code('''
# 3. 配置开源模型。没有外部付费推理接口。
ENABLE_VISION_MODEL = True #@param {type:"boolean"}
os.environ["OPENVISION_COLAB"] = "1"
os.environ["YOLO_CONFIG_DIR"] = str(PROJECT_ROOT / ".runtime/yolo")
os.environ.pop("HF_HUB_OFFLINE", None)
if ENABLE_VISION_MODEL:
    os.environ["OPENVISION_VLM_MODEL"] = "Qwen/Qwen3-VL-4B-Instruct"
else:
    os.environ.pop("OPENVISION_VLM_MODEL", None)

# 工地特色功能使用作者发布的 SH17 研究权重；首次下载约 22 MB。
# SH17 数据集采用 CC BY-NC-SA 4.0；此入口按研究用途准备。
from download_ppe_evaluation import main as prepare_ppe
prepare_ppe()
from src import recognition_service as app
if ENABLE_VISION_MODEL:
    print("准备 Qwen3-VL 开源权重，首次下载可能较慢；T4 自动使用 FP16。")
    app.get_vlm()
print("模型配置完成。下一步启动独立网页。")
'''), code('''
# 4. 启动统一网页；打开输出中的 HTTPS 链接。
from src.web_launch import launch_web
CONNECTION = "gradio" #@param ["gradio", "ngrok"]
if CONNECTION == "ngrok":
    from getpass import getpass
    web_page = launch_web(provider="ngrok", ngrok_token=getpass("ngrok 令牌（输入不显示）："))
else:
    web_page = launch_web()
'''), markdown('''
## （可选）远距离工地 PPE 小目标模型训练与 5–20 米测评

需要针对 **10–20 米远距离工地人员/安全帽/背心** 增强时运行下方单元格：自动拉取公开 `construction-ppe` 数据集，微调带 `P2/4` 超小目标检测头的 `yolov8s-p2` 模型，并在 5m / 10m / 15m / 20m 距离仿真测评通过准入门槛（远距召回提升、近距不退化、误报不超标）后自动安装到 `.runtime/models/far-ppe-yolov8s-p2.pt` 供下方摄像头直接调用。若无需重新训练，可跳过此步直接使用默认权重。
'''), code('''
# 可选：在 Colab 免费 GPU 上训练并验证远距工地 PPE 专精模型
RUN_FAR_PPE_TRAINING = False #@param {type:"boolean"}
EPOCHS = 45 #@param {type:"integer"}
if RUN_FAR_PPE_TRAINING:
    from src.model_providers import release_gpu_models
    release_gpu_models()  # 先释放第 3 步预载的 Qwen 显存，避免 T4 显存不足或降速
    proc = subprocess.Popen(
        [sys.executable, "-u", "train_far_ppe.py", "--epochs", str(EPOCHS)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    tail = []
    for line in proc.stdout:
        tail.append(line)
        tail = tail[-40:]
        print(line, end="", flush=True)
    if proc.wait() != 0:
        raise RuntimeError("远距 PPE 训练异常退出，末尾日志：\\n" + "".join(tail))
else:
    print("已跳过远距 PPE 微调；如需训练请勾选 RUN_FAR_PPE_TRAINING 后运行。")
'''), markdown('''
## 实时摄像头

摄像头入口已合并到第 4 步打开的网页。在“摄像头识别”中开启本机摄像头，选择工地或通用模式。无需启动第二个网页。
## 建议试用顺序

1. 在“图片与视频识别”上传 1～20 张图片，输入“框出所有人”或“框出猫”。
2. 追问“只保留左边的”“有几个”“第1个是什么”。对象编号是框上的编号，不是从左到右排序。
3. 开启视觉模型后，测试“框出桌上的红色杯子”“汽车旁边的人”，逐个核对绿色匹配和橙色待确认候选。
4. 切换“工地检查”，选择工地配置。广义工作服款式目前需人工复核；修改配置后使用“重新识别所选”。
5. 在人工复核区修改目标与穿戴状态，主动保存后刷新历史；导出项目 ZIP 备份，可在新运行时恢复。关闭 Colab 不会自动备份历史。
6. 视频工作台可上传最大 200 MB 视频，选择工地配置，执行 ByteTrack 人员跟踪和按时间融合的穿戴检查。默认分析前 120 秒，支持停止、关键帧、独立复核和项目保存恢复。统一工作台自动刷新后台进度与结果；“视频事件与运行报告”支持事件定位人员关键帧和下载运行统计。项目含关键帧但不含原视频，请自行保留原视频；工作服款式不支持时待复核。
7. 在“依据与复核”继续追问，在“参数与配置”调整阈值。视频完成后从“识别结果”播放带框与轨迹的 MP4。

当前复杂条件最多复核 32 个候选，每批 4 个，额外候选保持“无法确认”；没有检出不代表不存在，模型分数不是准确率。
若显存不足或运行时断开，本次停止，不自动改用收费资源。关闭其他占用 GPU 的 Notebook 后重新连接免费运行时。
''')]

notebook = {"nbformat": 4, "nbformat_minor": 5, "metadata": {
    "colab": {"name": "openvision_colab.ipynb", "provenance": []}, "accelerator": "GPU",
    "kernelspec": {"name": "python3", "display_name": "Python 3"},
    "language_info": {"name": "python"}}, "cells": cells}
for index, cell in enumerate(cells):
    cell["id"] = f"openvision-{index}"
target = ROOT / "notebooks/openvision_colab.ipynb"
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text(json.dumps(notebook, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
print(target)
