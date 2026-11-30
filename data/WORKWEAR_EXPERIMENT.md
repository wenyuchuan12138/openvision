# 工地工作服独立实验

目标覆盖多种颜色、反光与非反光工作服以及局部可见服装。主流程原有 safety-vest 检测器尚未因此获得广义工作服识别能力。

`prepare_workwear_review.py` 导入用户审核，核对图片 SHA256，保留排除决定，并纠正 S02/S04/S06 的目标说明。示例确认不等于训练标注，导入后全部禁止直接用于训练。

逐人或逐件衣物标注 `workwear`（present/absent/unknown）、`style`（vest/short_sleeve/long_sleeve/jacket/coverall/unknown）、`visible_region`（full/upper_body/chest_shoulder/torso/sleeve/other）、归一化 xyxy `visible_garment_box`、`evidence`（可见判断依据）、`reflective_appearance`。同时记录颜色、材质外观、遮挡和场景。叠穿衣物分别标注，关联同一人员；不强制有完整人体框。不把工地背景或安全帽当成工作服证据。

`src/workwear_labels.py` 校验标注、生成存在性监督 mask、执行独立工地款式规则及检查来源/场景分组泄漏。unknown 的 mask 为 0。工地允许任意已确认工作服时，款式未知不会否定工作服；要求特定款式时则进入复核。

采样覆盖：黄绿/橙/红/蓝/灰/深色/拼色，网眼/实布，有无反光条，背心/短袖/长袖/外套/连体，完整/胸肩/躯干/袖子，遮挡/暗光/小目标。覆盖表是采集目标，不是已拥有的训练数据。需补充近似普通服装难负样本和真实监控样本。

先核对来源许可、逐人标注及场景分组，再划分训练/验证/测试，最后仅对训练集生成裁剪增强。裁剪后重新确认可见证据，不机械继承正标签。分别评估款式/颜色/可见区域召回与误报；不以同图裁剪测试冒充泛化。

目前未训练新权重，未接入主检测流程。后续在免费 Colab 比较人体分类和服装区域检测；真实精度与延迟需实测。

## 局部服装标注页（新增）

运行 `python build_workwear_annotator.py outputs/clothing_review/workwear_review_v2.json --root outputs/clothing_review --output outputs/clothing_review/annotate_workwear.html`。用浏览器打开生成的 HTML，无需 Colab、GPU、服务器或上传图片。仅包含已接受样本；拖框、填写属性、保存当前框，最后导出 JSON。每件叠穿衣物单独画框，用相同人员编号关联。导出仍为草稿，不能直接训练。

`src/workwear_evaluation.py` 提供已标注服装裁剪级评估，按款式、颜色、可见部位分别统计 precision、recall、误报率和未知比例。缺失预测按 unknown 计入正类漏识别；真值 unknown 不参与正确率分母。该评估不是整图检测 mAP，也不是实时系统精度。

验证：7 项工作服专项单元测试通过，生成页含 6 张确认样本，JavaScript 通过语法检查。尚未完成浏览器交互验收和真实模型训练评估。
