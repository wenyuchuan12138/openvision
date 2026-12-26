
import os
from src.execution_context import serialized, OUTPUT_ROOT, SMALL_OBJECTS
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
import json
from pathlib import Path
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).resolve().parents[1] / ".runtime/yolo"))
Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)
from uuid import uuid4
from src.query_plan import QueryError


from src.visualizer import draw_detections
from src.mask_visualizer import draw_segmentation_masks

from src.report import generate_report
from src.mask_report import generate_mask_report
from src.summary_report import build_summary_report

from src.robust_detector import run_prompt_ensemble
from src.spatial_analyzer import analyze_person_safety_by_spatial_relation

from src.mask_safety_analyzer import analyze_safety_by_mask

from src.fusion import fuse_detections

from src.local_verifier import refine_with_local_ppe
from src.pose_detector import refine_distant_poses
from src.safety_geometry import consolidate_construction_persons, filter_equipment
from src.spatial_analyzer import STATUS_TEXT



from src.model_providers import get_detector, get_vlm, get_yolo_detector, get_pose_detector, get_ppe_detector, get_segmenter

# 统一管理Grounding DINO检测
def run_detection(
        image_path,
        text_prompt,
        threshold,
        text_threshold,
        detection_mode
):
    """
    统一执行Grounding DINO检测

    参数:
        image_path:
        检测图片路径
        text_prompt:
        用户输入的文本提示词
        threshold:
        检测框置信度阈值
        text_threshold:
        图像区域与文本之间的匹配阈值
        detection_mode:
        "通用检测"或"工地安全检测"

    返回：
        detections:
        检测结果列表
        pil_image:
        PIL格式原始图片
    """

    detector = get_detector()
    # 通用检测模式
    # 直接使用用户输入的prompt
    # 不进行工地类别过滤，适合其他物体的识别

    if detection_mode == "通用检测":
        detections, pil_image  = detector.predict(
            image_path = image_path,
            text_prompt = text_prompt,
            threshold = threshold,
            text_threshold = text_threshold
        )
    
    # 工地安全检测模式
    # 使用多组prompt分别检测人员、安全帽、反光背心
    # 合并结果,去重,类别统一,在robust_detector内完成工地后处理

    elif detection_mode == "工地安全检测":
        prompt_list = [
            "person. worker. construction worker.",
            "helmet. safety helmet. hard hat. bare head. baseball cap.",
            "safety vest. reflective vest. high visibility vest."
        ]

        detections, pil_image = run_prompt_ensemble(
            detector = detector,
            image_path = image_path,
            prompt_list = prompt_list,
            threshold = threshold,
            text_threshold = text_threshold,
            use_construction_postprocess = True
        )

        yolo_results = get_yolo_detector().predict_construction_people(pil_image, conf=threshold)
        detections = fuse_detections(
            grounding_results = detections,
            yolo_results = yolo_results
        )

    else:
        raise ValueError(f"未知检测模式: {detection_mode}")
    
    return detections, pil_image

def build_mask_summary(mask_report):
    """
    将SAM分割报告转换为适合前端显示的文字摘要

    参数:
        mask_report:
            generate_mask_report() 返回的字典
    
    返回:
        字符串形式的分割摘要
    """

    lines = []

    lines.append("========SAM 分割摘要==========")
    lines.append(
        f"完成分割目标数:"
        f"{mask_report['segmented_object_count']}"
    )
    lines.append("")

    for index, obj in enumerate(
        mask_report["objects"],
        start = 1
    ):
        lines.append(f"目标: {index}")
        lines.append(f"类别: {obj['label']}")
        lines.append(
            f"检测置信度:"
            f"{obj['detection_score']}"
        )
        lines.append(
            f"分割质量分数:"
            f"{obj['segmentation_score']}"
        )
        lines.append(
            f"mask像素面积:"
            f"{obj['mask_area']}"
        )
        lines.append(
            f"mask面积占比:"
            f"{obj['mask_area_ratio']}"
        )
        lines.append("")
    
    return "\n".join(lines)

def build_mask_safety_summary(mask_safety_report):
    """
    基于SAM mask的安全分析结果转换为文字摘要
    """

    if mask_safety_report is None:
        return ""
    
    lines = []

    lines.append("===========基于SAM mask的安全分析")
    lines.append(
        f"检测到人员: {mask_safety_report['total_persons']}人"
    )

    lines.append(
        f"检测到安全帽mask: {mask_safety_report['detected_helmet_masks']}个"
    )

    lines.append(
        f"成功匹配为佩戴安全帽: {mask_safety_report['matched_helmet_masks']}个"
    )

    lines.append(
        f"未匹配到人员头部的安全帽: {mask_safety_report['unmatched_helmet_masks']}个"
    )

    lines.append(
        f"检测到反光背心mask: {mask_safety_report['detected_vest_masks']}个"
    )

    lines.append(
        f"成功匹配为已穿反光背心: {mask_safety_report['matched_vest_masks']} 个"
    )

    lines.append(
        f"未匹配到人员身体区域的反光背心: {mask_safety_report['unmatched_vest_masks']} 个"
    )

    lines.append("")
    lines.append("逐人判断：")

    for person in mask_safety_report["person_results"]:
        lines.append(f"人员 {person['person_id']}:")
        lines.append(
            f"- 安全帽状态：{STATUS_TEXT[person['helmet_status']]}"
        )
        lines.append(
            f"- 反光背心状态：{STATUS_TEXT[person['vest_status']]}"
        )
        lines.append(
            f"- 安全帽匹配比例：{person['helmet_match_ratio']}"
        )
        lines.append(
            f"- 反光背心匹配比例：{person['vest_match_ratio']}"
        )
        lines.append(
            f"- 风险提示：{', '.join(person['risks'])}"
        )
        lines.append("")

    return "\n".join(lines)

@serialized
def openvision_predict(
        image,
        text_prompt,
        threshold,
        text_threshold,
        detection_mode,
        output_mode,
        use_ppe_verification=True,
        return_state=False,
        return_details=False
):
    """
    Gradio页面提交后调用的主函数

    整体流程:
    1.保存用户上传的图片
    2.调用Grounding DINO检测目标
    3.生成检测报告
    4.根据output_mode决定是否调用SAM
    5.返回检测图、分割图和文字摘要

    参数:
        image:
        Gradio上传后得到PIL图片
        text_prompt:
        用户输入的检测词
        threshold:
        检测框阈值
        text_threshold:
        文本匹配阈值
        detection_mode:
        通用检测或工地安全检测
        output_mode:
        仅目标检测或检测+SAM分割

    返回:
        detection_image:
        带检测框的图片
        segmentation_image:
        叠加SAM mask的图片
        若没有启用SAM,则返回原检测结果图
        summary_text:
        人类可读的检测和分割摘要
    """

    if image is None:
        raise QueryError("请先上传图片。")
    
                                        # 去掉字符串两段的空白字符
    if not text_prompt or not text_prompt.strip():
        raise QueryError("请输入检测提示词。")
    
    # Each request owns its output files; nothing is shared across browser sessions.
    run_dir = Path(OUTPUT_ROOT.get() or "outputs/runs") / uuid4().hex
    run_dir.mkdir(parents=True, exist_ok=False)
    spatial_report = None
    def output(name):
        return str(run_dir / name)
    def finish(first, second, summary, detections):
        result = (first, second, summary)
        if return_details:
            return result + ({"detections": detections, "spatial_report": spatial_report},)
        return result + (detections,) if return_state else result

    image_path = image
    # 保存上传图片，因为Grounding DINO需要路径

    try:
        # 第一步 Grounding DINO检测，得到检测结果，原始图片
        detections, pil_image = run_detection(
            image_path = image_path,
            text_prompt = text_prompt,
            threshold = threshold,
            text_threshold = text_threshold,
            detection_mode = detection_mode
        ) 

        # YOLO Pose人体关键点检测
        pose_results = []
        verification = None

        if detection_mode == "工地安全检测":

            pose_detector = get_pose_detector()
            pose_results = pose_detector.predict(image_path=image_path)
            detections = consolidate_construction_persons(detections, pose_results)
            if SMALL_OBJECTS.get():
                persons = [d for d in detections if d["label"] == "person"]
                pose_results = refine_distant_poses(
                    pil_image, persons, pose_results,
                    lambda crop: pose_detector.predict(crop, imgsz=960),
                )
            raw_detections = detections
            if use_ppe_verification:
                detections, verification, audit = refine_with_local_ppe(
                    pil_image, detections, pose_results, get_ppe_detector(), threshold=threshold,
                    vest_detector=get_detector, text_threshold=text_threshold
                )
            else:
                detections, rejected = filter_equipment(detections, pose_results)
                audit = {"rejected": rejected, "specialist_verification": False}
            with open(output("refinement_audit.json"), "w", encoding="utf-8") as file:
                json.dump({"raw_detections": raw_detections, "verification": verification,
                           "audit": audit}, file, ensure_ascii=False, indent=2)

        # 第二步 生成基础检测报告，作用统计
        report = generate_report(
            detections = detections,
            image_size = pil_image.size,
            save_path = None
        )

        report["detection_mode"] = detection_mode
        report["output_mode"] = output_mode
        report["prompt"] = text_prompt
        with open(output("report.json"), "w", encoding="utf-8") as file:
            json.dump(report, file, ensure_ascii=False, indent=2)

        # 第三步 工地场景逐人空间分析，作用逐人判断分析
        spatial_report = None

        if detection_mode == "工地安全检测":
            spatial_report = (
                analyze_person_safety_by_spatial_relation(detections, pose_results, verification)
            )
        
        # 打开文件用于写入，文件不存在则创建，文件已存在则清空原内容，覆盖写入新内容
        with open(
            output("spatial_report.json"),
            # 把spatial report写进outputs/spatial_report.json    r只读   a追加，不清空文件
            "w",
            encoding = "utf-8"
            # 把打开的文件对象绑定到变量file中，with结束时会自动关闭这个文件
        )as file:
            # 把spatial_report这个python对象以json格式写入到file这个文件，False保留中文不转义，4输出json美观缩进
            json.dump(
                spatial_report,
                file,
                ensure_ascii = False,
                indent = 4
            )

        # 第四步 绘制Grounding DINO检测框
        detection_image = draw_detections(
            image = pil_image,
            detections = detections,
            save_path = output("detection_result.jpg"),
            spatial_report = spatial_report,
        )

        # 第五步 生成检测报告
        summary_text = build_summary_report(
            report = report,
            spatial_report = spatial_report,
            mode = detection_mode,
            prompt = text_prompt
        )

        # 第六步 根据输出模式决定是否调用SAM
        if output_mode.replace(" ", "") == "检测+SAM分割":
            if len(detections) == 0:
                summary_text += (
                    "\n\n===========SAM 分割摘要============\n"
                    "Grounding DINO未检测到目标,"
                    "因为没有可提供给SAM的检测框"
                )

                return finish(
                    detection_image,
                    detection_image,
                    summary_text,
                    detections
                )
            
            # 获取SAM
            # 第一次使用时加载
            sam_segmenter = get_segmenter()

            # 使用Grounding DINO检测框作为SAM提示
            sam_detections = [
                d for d in detections
                # 这里的if时列表推导式里的过滤条件，只有符合条件，才把d放入sam_detections
                if detection_mode != "工地安全检测" or d["label"] in [
                    "person",
                    "helmet",
                    "safety vest"
                ]
            ]
            
            segmentation_results = sam_segmenter.segment(
                image = pil_image,
                detections = sam_detections
            )

            mask_safety_report = None

            if detection_mode == "工地安全检测":
                mask_safety_report = analyze_safety_by_mask(
                    detections = detections,
                    segmentation_results = segmentation_results,
                    pose_results = pose_results,
                    spatial_report = spatial_report
                )

                with open(
                    output("mask_safety_report.json"),
                    "w",
                    encoding = "utf-8"
                )as file:
                    json.dump(
                        mask_safety_report,
                        file,
                        ensure_ascii = False,
                        indent = 4
                    )

            # 将mask叠加到原始图片
            segmentation_image = draw_segmentation_masks(
                image = pil_image,
                segmentation_results = segmentation_results,
                alpha = 0.45,
                save_path = output("segmentation_result.jpg")
            )

            # 根据mask计算像素面积和面积占比
            mask_report = generate_mask_report(
                segmentation_results = segmentation_results,
                image_size = pil_image.size
            )

            # 保存完整mask报告
            with open(
                output("mask_report.json"),
                "w",
                encoding = "utf-8"
            ) as file:
                json.dump(
                    mask_report,
                    file,
                    ensure_ascii = False,
                    indent = 4
                )

            # 把SAM摘要追加在检测摘要之后
            mask_summary = build_mask_summary(mask_report)

            mask_safety_summary = build_mask_safety_summary(mask_safety_report)

            summary_text = (
                summary_text
                + "\n\n"
                + mask_summary
                + "\n\n"
                + mask_safety_summary
            )

        else:
            # 仅检测模式下没有SAM msak图
            # 为了保证Gradio三个输出都有内容
            # 第二张结果图暂时返回检测框图片
            segmentation_image = detection_image

            summary_text += (
                "\n\n当前输出方式: 仅目标检测,"
                "未运行SAM分割"
            )

        return finish(
            detection_image,
            segmentation_image,
            summary_text,
            detections
        )
    
    except Exception as error:

        import traceback

        traceback.print_exc()

        raise error

from src.visual_assistant import VisualAssistant
from src.query_plan import QueryError, basic_plan

assistant = VisualAssistant(get_detector, get_vlm)


def general_inference(image, query, threshold, text_threshold, state):
    return assistant.run(image, query, state, threshold, text_threshold)


@serialized
def general_submit(image, query, threshold, text_threshold, state):
    try:
        try:
            plan = basic_plan(query or "")
            reuse_only = not plan.targets and not plan.attributes and not plan.relation and not plan.relations and plan.action in ("count", "refine", "inspect")
        except QueryError:
            reuse_only = False
        # Counting/position filtering/ID lookup reuse evidence without allocating a GPU.
        if reuse_only:
            result, message, details, new_state = assistant.run(image, query, state, threshold, text_threshold)
        else:
            result, message, details, new_state = general_inference(image, query, threshold, text_threshold, state)
    except QueryError as error:
        raise QueryError(str(error)) from None
    messages = []
    for row in new_state["history"]:
        messages.extend([{"role": "user", "content": row["query"]},
                         {"role": "assistant", "content": row["answer"]}])
    return result, messages, details, new_state


def construction_submit(image, threshold, text_threshold, output_mode, use_ppe):
    return openvision_predict(image, "person. helmet. safety vest.", threshold, text_threshold,
                              "工地安全检测", output_mode, use_ppe, return_state=True)


def construction_result(image, threshold, text_threshold, use_ppe):
    return openvision_predict(image, "person. helmet. safety vest.", threshold, text_threshold,
                              "工地安全检测", "仅目标检测", use_ppe, return_details=True)


@serialized
def traffic_result(image, threshold=0.30, text_threshold=0.25):
    """Run zero-shot all-vehicle & violation recognition (low-altitude aerial + street views)."""
    if image is None:
        raise QueryError("请先上传图片。")
    from PIL import Image, ImageOps
    from src.execution_context import VIDEO_FAST_DETECT
    from src.traffic_violation import (
        TRAFFIC_CONTEXT_PROMPT,
        analyze_traffic_violations,
        build_traffic_summary,
        detect_all_vehicles_zeroshot,
        draw_traffic_detections,
    )
    if isinstance(image, Image.Image):
        pil_image = ImageOps.exif_transpose(image).convert("RGB")
    else:
        with Image.open(image) as src:
            pil_image = ImageOps.exif_transpose(src).convert("RGB")

    detector = get_detector()
    yolo_det = get_yolo_detector()
    fast_video = bool(VIDEO_FAST_DETECT.get())
    veh_dets = detect_all_vehicles_zeroshot(
        detector,
        pil_image,
        threshold=float(threshold),
        text_threshold=float(text_threshold),
        allow_tiling=not fast_video,
        yolo_detector=yolo_det,
    )
    # Run street-context prompt unless already a uniform-scale 90° aerial lot
    ctx_dets = []
    if len(veh_dets) < 40:
        ctx_thr = max(0.20, round(float(threshold) * 0.78, 4))
        ctx_dets, _ = detector.predict(
            image_path=pil_image,
            text_prompt=TRAFFIC_CONTEXT_PROMPT,
            threshold=ctx_thr,
            text_threshold=float(text_threshold),
            small_objects=False,
        )
    detections = list(veh_dets) + list(ctx_dets)
    vlm = None if fast_video else get_vlm()
    traffic_report = analyze_traffic_violations(pil_image, detections, vlm=vlm)
    picture = draw_traffic_detections(pil_image, traffic_report)
    summary = build_traffic_summary(traffic_report)
    details = {"detections": detections, "traffic_report": traffic_report}
    return picture, picture, summary, details


def traffic_submit(image, threshold=0.30, text_threshold=0.25):
    picture, seg, summary, details = traffic_result(image, threshold, text_threshold)
    return picture, seg, summary, details["detections"]


