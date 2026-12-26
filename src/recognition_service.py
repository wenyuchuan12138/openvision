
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

from src.focus_enhancer import sahi_slice_regions
from src.local_verifier import refine_with_local_ppe
from src.pose_detector import refine_distant_poses
from src.safety_geometry import area, calculate_iou, filter_equipment, intersection, merge_truncated_person_boxes
from src.spatial_analyzer import STATUS_TEXT



from src.model_providers import get_detector, get_vlm, get_yolo_detector, get_pose_detector, get_ppe_detector, get_segmenter

def _has_real_image_texture(pil_image) -> bool:
    if pil_image is None or not hasattr(pil_image, "convert"):
        return False
    import numpy as np
    arr = np.asarray(pil_image.convert("L"), dtype=np.float32)
    return arr.size > 0 and float(np.std(arr)) >= 5.0


def recover_small_construction_people(
    pil_image,
    detections,
    yolo_detector,
    ppe_detector=None,
    detector=None,
    threshold=0.30,
    text_threshold=0.25,
):
    """Zero-shot tiled small-worker & occluded/seated worker recovery for distant construction scenes."""
    if pil_image is None or not _has_real_image_texture(pil_image):
        return detections
    w, h = pil_image.size
    if max(w, h) < 480:
        return detections

    persons = [d for d in detections if d.get("label") == "person"]
    p_heights = sorted(max(1.0, float(d["bbox"][3]) - float(d["bbox"][1])) for d in persons)
    need_tiling = (
        bool(SMALL_OBJECTS.get())
        or len(persons) < 4
        or (p_heights and (p_heights[len(p_heights) // 2] < 0.14 * h or p_heights[0] < 0.085 * h))
    )
    if not need_tiling:
        return detections

    slice_side = min(400, max(220, int(round(min(w, h) * 0.44))))
    regions = sahi_slice_regions(w, h, slice_size=slice_side, overlap_ratio=0.34, max_slices=16)
    if not regions:
        return detections

    yolo_conf = max(0.13, float(threshold) * 0.44)
    ppe_conf = max(0.13, float(threshold) * 0.43)
    upscale_tiles = min(w, h) < 760 or (p_heights and p_heights[0] <= 48.0)

    cand_persons = []
    cand_helmets = []
    cand_vests = []

    # Focused MM-Grounding-DINO zoom windows around small-person clusters (recovers 12..30px seated/bent/occluded workers)
    if detector is not None:
        small_seeds = [
            p["bbox"] for p in persons
            if (float(p["bbox"][3]) - float(p["bbox"][1])) <= 0.11 * h
        ]
        zoom_windows = []
        win_w = min(w, max(240, int(round(w * 0.52))))
        win_h = min(h, max(200, int(round(h * 0.34))))
        covered_seed = [False] * len(small_seeds)
        for idx_s, sb in enumerate(small_seeds):
            if covered_seed[idx_s]:
                continue
            scx, scy = (sb[0] + sb[2]) * 0.5, (sb[1] + sb[3]) * 0.5
            zx1 = max(0, min(w - win_w, int(round(scx - win_w * 0.5))))
            zy1 = max(0, min(h - win_h, int(round(scy - win_h * 0.5))))
            zx2, zy2 = min(w, zx1 + win_w), min(h, zy1 + win_h)
            for j_s, ob in enumerate(small_seeds):
                ocx, ocy = (ob[0] + ob[2]) * 0.5, (ob[1] + ob[3]) * 0.5
                if zx1 + 12 <= ocx <= zx2 - 12 and zy1 + 12 <= ocy <= zy2 - 12:
                    covered_seed[j_s] = True
            zoom_windows.append((zx1, zy1, zx2, zy2))
            if len(zoom_windows) >= 3:
                break

        dino_tile_thr = max(0.20, float(threshold) * 0.68)
        dino_tile_txt = max(0.18, float(text_threshold) * 0.75)
        for zx1, zy1, zx2, zy2 in zoom_windows:
            zw, zh = zx2 - zx1, zy2 - zy1
            if zw < 96 or zh < 96:
                continue
            zcrop = pil_image.crop((zx1, zy1, zx2, zy2))
            try:
                z_p, _ = detector.predict(
                    zcrop,
                    "person. worker. construction worker.",
                    threshold=dino_tile_thr,
                    text_threshold=dino_tile_txt,
                    small_objects=False,
                )
            except TypeError:
                z_p, _ = detector.predict(zcrop, "person. worker. construction worker.", dino_tile_thr, dino_tile_txt)
            except Exception:
                z_p = []
            for d in z_p:
                bx1, by1, bx2, by2 = (float(v) for v in d["bbox"])
                bw, bh = bx2 - bx1, by2 - by1
                sc = float(d.get("score", dino_tile_thr))
                if bw < 6.5 or bh < 10.5 or (bw > 0.75 * zw and bh > 0.75 * zh):
                    continue
                if bh > 0.115 * h or bw > 0.105 * w:
                    continue
                if bw / max(1.0, bh) > 1.35 and sc < 0.34:
                    continue
                touch_z_edge = (
                    (zx1 > 0 and bx1 <= 1.5)
                    or (zy1 > 0 and by1 <= 1.5)
                    or (zx2 < w and bx2 >= zw - 1.5)
                    or (zy2 < h and by2 >= zh - 1.5)
                )
                if touch_z_edge and (bw < 8.0 or bh < 12.0 or sc < 0.23):
                    continue
                cand_persons.append({
                    "label": "person",
                    "score": round(sc, 4),
                    "bbox": [round(bx1 + zx1, 2), round(by1 + zy1, 2), round(bx2 + zx1, 2), round(by2 + zy1, 2)],
                    "source": "GDINO_Zoom",
                })

    for sx1, sy1, sx2, sy2 in regions:
        tw, th = sx2 - sx1, sy2 - sy1
        if tw < 96 or th < 96:
            continue
        tile = pil_image.crop((sx1, sy1, sx2, sy2))
        tile_scale = 2.0 if upscale_tiles else 1.0
        if upscale_tiles:
            from PIL import Image as _PILImage
            tile_infer = tile.resize((tw * 2, th * 2), _PILImage.Resampling.BICUBIC)
        else:
            tile_infer = tile
        try:
            y_preds = yolo_detector.predict_construction_people(tile_infer, conf=yolo_conf)
        except Exception:
            y_preds = []
        for d in y_preds:
            if d.get("label") != "person":
                continue
            bx1, by1, bx2, by2 = (float(v) / tile_scale for v in d["bbox"])
            bw, bh = bx2 - bx1, by2 - by1
            sc = float(d.get("score", yolo_conf))
            # Tile recovery is specifically for small/distant workers; full-frame handles close/medium (>11.5% H) people
            if bw < 6.5 or bh < 11.0 or (bw > 0.85 * tw and bh > 0.85 * th):
                continue
            if bh > 0.115 * h or bw > 0.105 * w:
                continue
            touch_edge = (
                (sx1 > 0 and bx1 <= 2.0)
                or (sy1 > 0 and by1 <= 2.0)
                or (sx2 < w and bx2 >= tw - 2.0)
                or (sy2 < h and by2 >= th - 2.0)
            )
            if touch_edge and (bw < 8.5 or bh < 14.0 or sc < 0.22):
                continue
            cand_persons.append({
                "label": "person",
                "score": round(sc, 4),
                "bbox": [round(bx1 + sx1, 2), round(by1 + sy1, 2), round(bx2 + sx1, 2), round(by2 + sy1, 2)],
                "source": "YOLO_Tile",
            })

        if ppe_detector is not None:
            try:
                p_preds = ppe_detector.predict(tile_infer, conf=ppe_conf, imgsz=640)
            except TypeError:
                p_preds = ppe_detector.predict(tile_infer, conf=ppe_conf)
            except Exception:
                p_preds = []
            for d in p_preds:
                lbl = d.get("label")
                if lbl not in ("person", "helmet", "safety vest"):
                    continue
                bx1, by1, bx2, by2 = (float(v) / tile_scale for v in d["bbox"])
                bw, bh = bx2 - bx1, by2 - by1
                sc = float(d.get("score", ppe_conf))
                if bw < 4.0 or bh < 4.0 or (bw > 0.82 * tw and bh > 0.82 * th):
                    continue
                if lbl == "person" and (bh > 0.115 * h or bw > 0.105 * w):
                    continue
                mapped = {
                    "label": lbl,
                    "score": round(sc, 4),
                    "bbox": [round(bx1 + sx1, 2), round(by1 + sy1, 2), round(bx2 + sx1, 2), round(by2 + sy1, 2)],
                    "source": f"{d.get('source', 'SH17')}_Tile",
                }
                if lbl == "person" and bw >= 6.5 and bh >= 11.0:
                    cand_persons.append(mapped)
                elif lbl == "helmet" and bw <= 0.09 * w and bh <= 0.09 * h:
                    cand_helmets.append(mapped)
                elif lbl == "safety vest" and bw <= 0.11 * w and bh <= 0.13 * h:
                    cand_vests.append(mapped)

    merged = list(detections)
    cur_persons = [d for d in merged if d.get("label") == "person"]
    cur_helmets = [d for d in merged if d.get("label") == "helmet"]
    cur_vests = [d for d in merged if d.get("label") == "safety vest"]

    def _same_person_dup(cb, eb):
        if calculate_iou(cb, eb) >= 0.42:
            return True
        ca, ea = max(1e-6, area(cb)), max(1e-6, area(eb))
        inter = intersection(cb, eb)
        if inter <= 0.0:
            return False
        iw = max(0.0, min(cb[2], eb[2]) - max(cb[0], eb[0]))
        cw_b, ew_b = max(1.0, cb[2] - cb[0]), max(1.0, eb[2] - eb[0])
        horiz_iou = iw / max(1e-6, cw_b + ew_b - iw)
        if horiz_iou >= 0.72 and (inter / min(ca, ea)) >= 0.78:
            return True
        return False

    for cp in sorted(cand_persons, key=lambda item: float(item.get("score", 0.0)), reverse=True):
        cb = cp["bbox"]
        if any(_same_person_dup(cb, ep["bbox"]) for ep in cur_persons):
            continue
        # Reject multi-person group boxes that span >=2 already-detected distinct individual workers
        contained = [
            ep["bbox"] for ep in cur_persons
            if area(ep["bbox"]) < 0.75 * max(1e-6, area(cb))
            and intersection(cb, ep["bbox"]) / max(1e-6, area(ep["bbox"])) >= 0.70
        ]
        if len(contained) >= 2 and any(
            calculate_iou(contained[a], contained[b]) < 0.35
            for a in range(len(contained))
            for b in range(a + 1, len(contained))
        ):
            continue
        # Require low-confidence (<0.23) tile person candidates to either be small or carry PPE support
        if float(cp.get("score", 0.0)) < 0.23 and cp.get("source") != "GDINO_Zoom":
            has_ppe_overlap = any(
                intersection(cb, eq["bbox"]) / max(1e-6, area(eq["bbox"])) >= 0.35
                for eq in (cur_helmets + cand_helmets + cur_vests + cand_vests)
            )
            if not has_ppe_overlap and (cb[3] - cb[1]) > 0.08 * h:
                continue
        cur_persons.append(cp)
        merged.append(cp)

    for ch in sorted(cand_helmets, key=lambda item: float(item.get("score", 0.0)), reverse=True):
        cb = ch["bbox"]
        if any(calculate_iou(cb, eh["bbox"]) >= 0.42 or intersection(cb, eh["bbox"]) / max(1e-6, min(area(cb), area(eh["bbox"]))) >= 0.80 for eh in cur_helmets):
            continue
        cur_helmets.append(ch)
        merged.append(ch)

    for cv_det in sorted(cand_vests, key=lambda item: float(item.get("score", 0.0)), reverse=True):
        cb = cv_det["bbox"]
        if any(calculate_iou(cb, ev["bbox"]) >= 0.42 or intersection(cb, ev["bbox"]) / max(1e-6, min(area(cb), area(ev["bbox"]))) >= 0.80 for ev in cur_vests):
            continue
        cur_vests.append(cv_det)
        merged.append(cv_det)

    # PPE-anchored recovery for seated / half-occluded distant workers (e.g. behind foreground blocks or sitting on rails)
    small_p_heights = sorted(
        float(p["bbox"][3]) - float(p["bbox"][1])
        for p in cur_persons
        if (float(p["bbox"][3]) - float(p["bbox"][1])) <= 0.18 * h
    )
    med_small_h = small_p_heights[len(small_p_heights) // 2] if small_p_heights else min(48.0, 0.06 * h)

    def _helmet_claimed(hb):
        hcx, hcy = (hb[0] + hb[2]) * 0.5, (hb[1] + hb[3]) * 0.5
        for p in cur_persons:
            px1, py1, px2, py2 = p["bbox"]
            pw, ph = max(1.0, px2 - px1), max(1.0, py2 - py1)
            if (px1 - 0.22 * pw) <= hcx <= (px2 + 0.22 * pw) and (py1 - 0.35 * ph) <= hcy <= (py1 + 0.48 * ph):
                return True
        return False

    def _vest_claimed(vb):
        vcx, vcy = (vb[0] + vb[2]) * 0.5, (vb[1] + vb[3]) * 0.5
        va = max(1e-6, area(vb))
        for p in cur_persons:
            pb = p["bbox"]
            if (intersection(vb, pb) / va) >= 0.38:
                return True
            px1, py1, px2, py2 = pb
            if px1 <= vcx <= px2 and py1 <= vcy <= py2:
                return True
        return False

    for hm in sorted(cur_helmets, key=lambda item: float(item.get("score", 0.0)), reverse=True):
        hb = hm["bbox"]
        hw, hh = hb[2] - hb[0], hb[3] - hb[1]
        if hw > 0.08 * w or hh > 0.08 * h or float(hm.get("score", 0.0)) < 0.20:
            continue
        if _helmet_claimed(hb):
            continue
        hcx = (hb[0] + hb[2]) * 0.5
        best_vest = None
        best_v_score = 0.0
        for vs in cur_vests:
            vb = vs["bbox"]
            vw, vh = vb[2] - vb[0], vb[3] - vb[1]
            if vw > 0.10 * w or vh > 0.14 * h or _vest_claimed(vb):
                continue
            vcx = (vb[0] + vb[2]) * 0.5
            if abs(vcx - hcx) <= max(1.35 * hw, 0.85 * vw) and (hb[1] - 0.2 * hh) <= vb[1] <= (hb[3] + 1.8 * hh):
                sc = float(vs.get("score", 0.0))
                if sc > best_v_score:
                    best_v_score = sc
                    best_vest = vs
        if best_vest is not None:
            vb = best_vest["bbox"]
            vw, vh = vb[2] - vb[0], vb[3] - vb[1]
            sx1 = max(0.0, min(hb[0], vb[0]) - 0.12 * vw)
            sy1 = max(0.0, hb[1] - 0.06 * hh)
            sx2 = min(float(w), max(hb[2], vb[2]) + 0.12 * vw)
            sy2 = min(float(h), vb[3] + 0.45 * vh)
            sb = [round(sx1, 2), round(sy1, 2), round(sx2, 2), round(sy2, 2)]
            if not any(_same_person_dup(sb, ep["bbox"]) for ep in cur_persons):
                synth = {
                    "label": "person",
                    "score": round(min(0.85, 0.5 * (float(hm.get("score", 0.25)) + best_v_score) + 0.12), 4),
                    "bbox": sb,
                    "source": "PPE_Pair_Recovery",
                }
                cur_persons.append(synth)
                merged.append(synth)

    # Also recover distant seated/bent workers whose high-vis vest was cleanly detected on stairs without a person box
    if len(small_p_heights) >= 3:
        for vs in sorted(cur_vests, key=lambda item: float(item.get("score", 0.0)), reverse=True):
            if float(vs.get("score", 0.0)) < 0.30 or _vest_claimed(vs["bbox"]):
                continue
            vb = vs["bbox"]
            vw, vh = vb[2] - vb[0], vb[3] - vb[1]
            est_h = 2.15 * vh
            if not (0.32 * med_small_h <= est_h <= 1.90 * med_small_h):
                continue
            sx1 = max(0.0, vb[0] - 0.16 * vw)
            sy1 = max(0.0, vb[1] - 0.52 * vh)
            sx2 = min(float(w), vb[2] + 0.16 * vw)
            sy2 = min(float(h), vb[3] + 0.62 * vh)
            sb = [round(sx1, 2), round(sy1, 2), round(sx2, 2), round(sy2, 2)]
            if not any(_same_person_dup(sb, ep["bbox"]) for ep in cur_persons):
                synth = {
                    "label": "person",
                    "score": round(float(vs.get("score", 0.30)), 4),
                    "bbox": sb,
                    "source": "PPE_Vest_Recovery",
                }
                cur_persons.append(synth)
                merged.append(synth)

    # In distant crowd scenes (>=6 small workers), filter isolated giant low-score foreground tarp/material false hits
    small_crowd = [
        p for p in cur_persons
        if (float(p["bbox"][3]) - float(p["bbox"][1])) <= 0.09 * h
    ]
    if len(small_crowd) >= 6:
        med_sh = sorted(float(p["bbox"][3]) - float(p["bbox"][1]) for p in small_crowd)[len(small_crowd) // 2]
        med_sa = sorted(area(p["bbox"]) for p in small_crowd)[len(small_crowd) // 2]
        filtered_merged = []
        for item in merged:
            if item.get("label") == "person" and float(item.get("score", 1.0)) < 0.36:
                ib = item["bbox"]
                ih = float(ib[3]) - float(ib[1])
                ia = area(ib)
                if ih > 2.8 * med_sh and ia > 8.5 * max(1.0, med_sa):
                    has_eq = any(
                        intersection(ib, eq["bbox"]) / max(1e-6, area(eq["bbox"])) >= 0.50
                        for eq in (cur_helmets + cur_vests)
                    )
                    if not has_eq:
                        continue
            filtered_merged.append(item)
        merged = filtered_merged

    return merged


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
            "helmet. hard hat. safety helmet.",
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

        yolo_detector = get_yolo_detector()
        yolo_results = yolo_detector.predict_construction_people(pil_image, conf=threshold)
        detections = fuse_detections(
            grounding_results = detections,
            yolo_results = yolo_results
        )
        try:
            ppe_det_for_small = get_ppe_detector() if _has_real_image_texture(pil_image) else None
        except Exception:
            ppe_det_for_small = None
        detections = recover_small_construction_people(
            pil_image,
            detections,
            yolo_detector,
            ppe_detector=ppe_det_for_small,
            detector=detector if _has_real_image_texture(pil_image) else None,
            threshold=threshold,
            text_threshold=text_threshold,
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
            if SMALL_OBJECTS.get():
                persons = [d for d in detections if d["label"] == "person"]
                pose_results = refine_distant_poses(
                    pil_image, persons, pose_results,
                    lambda crop: pose_detector.predict(crop, imgsz=960),
                )
            detections = merge_truncated_person_boxes(detections, pose_results)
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


