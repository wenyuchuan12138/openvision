# 工作服公开数据抽查（2026-11-13）

## 本轮实际结果

新增下载 9 张候选图片：3 张现成 YOLO 数据样例及其标签，6 张定向工地照片。均未批准训练。图片路径、下载地址、SHA256、原标签和审核状态保存在 outputs/workwear_batch2/manifest.json。未改变主流程或训练权重。

## 数据源核查

- SFCHD 原作者仓库：https://github.com/lijfrank/SFCHD-SCALE 。README 描述 12,373 张图、化工厂场景，区分 safety clothing / other clothing / blurred clothing。实际 classes.txt 包含 person、helmet、self_clothes、safety_clothes、head、blur_head、blur_clothes；类别顺序必须以具体标注格式为准，不能按论文表格顺序推断。images 目录本次查询只有 images_files.txt，不等于图像已下载。不能声称已获得完整数据或覆盖工地常见款式。
- 衍生数据：https://github.com/Panly23/Labeling-data-for-safety-helmets-and-work-uniforms 。data.yaml 是 helmet/no_helmet/no_wear/wear。原作者称有 2,028 原图、增强后 6,084；增强图不能当作新增独立场景。抽查 3 张：G1 只有安全帽标签；G2/G3 含 no_wear。G2 中蓝色、土色服装需按用户新定义重新审查；不能自动映射为“非工作服”。GitHub 元数据 license=null，本次未找到明确授权说明，暂不进入训练。
- WICWD：https://github.com/DaErwen1/WICWD 。README 提供百度网盘地址，未提供细分类定义及明确许可；本轮未下载。新论文方法不自动接入，仍保持已批准的独立实验路线。
- Pexels 六张新增图片：4693431、16368412、7788227、36840576、35390341、9322228。原始页面地址在清单中。视觉初筛覆盖蓝色工作服、橙黑拼色反光长袖、黄绿深色拼色上衣、条带式反光衣候选、橙色背心局部；均为待用户确认提案，不是训练真值。

## 尚未解决

仍缺足量红/灰/深色非反光款式、不同厂家与不同工地的独立样本、真实监控序列。公开可见不等于已完成使用许可核验。需逐来源核对并保留许可信息，补标与去重分组后才能训练。图库候选也不能替代真实监控测试。

下一步使用第二批审核结果选择样本；助手可准备框选草稿，再交用户修正，避免要求用户从零承担全部标注。已有排除的第一批样本不自动重新加入。
