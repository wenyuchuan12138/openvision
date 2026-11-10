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
- 仅使用你手动选择的免费运行时。没有付费 API、购买 GPU 或扣费回退逻辑。
- 使用 Notebook 原生控件；**不要执行 `app.py` 启动网页服务器，不使用 Gradio share 隧道**。

先在“运行时 → 更改运行时类型”选择免费的 GPU（例如可用的 T4）。没有免费 GPU 时停止，等待资源恢复，不需要升级付费方案。
免费 GPU 的可用性、时长与断开由 Colab 决定。此 Notebook 尚须在真实 Colab GPU 上完成验收；本地规则测试不代表视觉模型准确率。
"""), code('''
# 1. 检查免费 GPU，并准备代码。不会创建/购买任何计算资源。
import os, sys, subprocess, tempfile, re, stat, zipfile
from pathlib import Path
import torch

if not torch.cuda.is_available():
    raise RuntimeError("当前没有可用 GPU。请选择 Colab 免费 GPU；如果配额不可用，请停止并稍后再试。")
print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)
print("请确认你使用的是免费运行时；脚本不会购买资源。")

SOURCE_MODE = "GitHub" #@param ["GitHub", "上传代码包"]
REPO_URL = "https://github.com/wenyuchuan12138/openvision.git" #@param {type:"string"}
BRANCH = "main" #@param {type:"string"}
PROJECT_ROOT = Path(tempfile.mkdtemp(prefix="openvision-colab-"))
if SOURCE_MODE == "GitHub":
    if not re.fullmatch(r"https://github\\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", REPO_URL):
        raise ValueError("请输入不含令牌的 GitHub HTTPS 仓库地址。")
    subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, REPO_URL, str(PROJECT_ROOT)], check=True)
else:
    from google.colab import files
    uploaded = files.upload()
    if len(uploaded) != 1:
        raise ValueError("只上传 openvision_colab_code.zip 一个代码包。")
    import io
    with zipfile.ZipFile(io.BytesIO(next(iter(uploaded.values())))) as bundle:
        if sum(item.file_size for item in bundle.infolist()) > 100*1024*1024:
            raise ValueError("代码包不应包含权重、图片或大型文件。")
        for item in bundle.infolist():
            target = (PROJECT_ROOT / item.filename).resolve()
            if not target.is_relative_to(PROJECT_ROOT.resolve()) or stat.S_ISLNK(item.external_attr >> 16):
                raise ValueError("代码包含非法路径或链接。")
        bundle.extractall(PROJECT_ROOT)
if not (PROJECT_ROOT / "src/colab_runner.py").is_file():
    raise RuntimeError("这个 GitHub 分支尚未包含升级代码。请先上传本次修改，或切换到‘上传代码包’。")
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))
print("代码目录:", PROJECT_ROOT)
'''), code('''
# 2. 安装项目依赖，保留 Colab 原有的 CUDA PyTorch。
if "transformers" in sys.modules or "app" in sys.modules:
    raise RuntimeError("检测到旧版本已加载。请重启运行时，然后从第 1 步重新执行。")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-colab.txt"], check=True)
print("依赖安装完成。")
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
import app
if ENABLE_VISION_MODEL:
    print("准备 Qwen3-VL 开源权重，首次下载可能较慢；T4 自动使用 FP16。")
    app.get_vlm()
print("模型配置完成。没有启动公网网页服务。")
'''), code('''
# 4. 在 Notebook 内上传图片、选择功能并输入指令。
from src.colab_runner import show_notebook_ui
notebook_session = show_notebook_ui()
'''), markdown("""
## 建议试用顺序

1. 上传图片，输入“框出所有人”或“框出猫”。
2. 追问“只保留左边的”“有几个”“第1个是什么”。对象编号是框上的编号，不是从左到右排序。
3. 开启视觉模型后，测试“框出桌上的红色杯子”“汽车旁边的人”，逐个核对绿色匹配和橙色待确认候选。
4. 切换“工地安全检测”，检查人员、安全帽和背心。切换功能或更换图片会重置追问上下文。
5. 点击“下载本次结果”保存标注图与 JSON 报告。运行时断开会丢失临时文件，GitHub 代码不会被自动修改。

当前复杂条件最多复核 8 个候选，额外候选保持“无法确认”；没有检出不代表不存在，模型分数不是准确率。
若显存不足或运行时断开，本次停止，不自动改用收费资源。关闭其他占用 GPU 的 Notebook 后重新连接免费运行时。
""")]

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
