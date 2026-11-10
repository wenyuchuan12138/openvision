# VS Code → GitHub → Colab 免费 GPU

当前仓库远程地址为 `https://github.com/wenyuchuan12138/openvision.git`，本地分支为 `main`。本轮没有推送或修改远程仓库。

## 在 VS Code 继续开发

本地运行 `.venv\Scripts\python.exe app.py`。默认启动本地网页，不生成公网分享链接。首页是通用图片理解，工地穿戴检测在独立标签页。

本地未配置视觉模型时，支持常见中文物体和英文类别、画面半区筛选、计数及编号追问。复杂属性/关系不会被默默忽略，会提示进入 GPU 模式。基本检测不等于任意自然语言都能被理解。

## 在 Colab 运行

1. 把升级代码和 `notebooks/openvision_colab.ipynb` 上传到自己的 GitHub 分支。不要上传 `.venv`、模型权重、访问令牌或测试输出；新 Notebook、src 文件和 requirements-colab.txt 必须包含在分支内。
2. 在 Colab 选择“打开笔记本 → GitHub”，填写仓库地址，打开上述 Notebook。检查第 1 步的 `BRANCH` 与实际上传分支一致。
3. 在“运行时 → 更改运行时类型”选择可用的免费 GPU。脚本不购买 GPU，不使用付费 API；资源不可用时停止。
4. 按顺序运行单元格。首次安装依赖和下载权重需要时间；Qwen3-VL-4B 使用本进程内的开源权重，T4 使用 FP16，支持 BF16 的卡使用 BF16。
5. 在 Notebook 原生控件内上传图片、输入指令、切换工地特色功能、下载结果。不要在 Colab 执行 `python app.py` 或搭建 Gradio 分享隧道。

免费 Colab 优先支持交互式 Notebook，资源并不保证持续可用，也限制绕开 Notebook 主要通过网页界面交互的用法：[官方 FAQ](https://research.google.com/colaboratory/faq.html)。因此此版本为 Colab 提供原生控件，本地仍保留 Gradio 网页。

## GitHub 尚未更新时

可以直接把本地 `notebooks/openvision_colab.ipynb` 上传到 Colab，再把第 1 步的 `SOURCE_MODE` 设成“上传代码包”，选择 `outputs/assistant_upgrade/openvision_colab_code.zip`。代码包只含运行代码和说明，不含用户图片、模型、输出或 Git 凭据。

代码包可重新生成：`.venv\Scripts\python.exe build_colab_bundle.py`。Notebook 来源脚本为 `deployment/build_notebook.py`，正常使用不必重新生成。

## 验证边界

本地已经运行真实 Grounding DINO 和工地模型，验证两猫/两遥控器场景、人员筛选及追问。Qwen 条件解析/复核接口和 Notebook 会话逻辑有自动化测试；**尚未在真实 Colab GPU 上运行 Qwen，不代表复杂条件识别准确率已验收**。下一步应在 Colab 对跨场景样本做独立实测，记录误报、漏报及无法确认比例。

工地功能的 SH17 权重沿用之前研究方案；SH17 数据集为 CC BY-NC-SA 4.0，不应把研究可用直接理解为商业授权。
