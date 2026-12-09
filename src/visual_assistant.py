"""Session-scoped visual search. Counts come from selected boxes, never generated text."""
import copy
import hashlib
import math
from PIL import Image, ImageDraw, ImageFont, ImageOps
from src.query_plan import basic_plan, QueryError
from src.safety_geometry import calculate_iou
from src.postprocess import label_key, nms_by_label
from src.sliced_detection import resolve_prompt_label


def load_image(path):
    if isinstance(path, Image.Image):
        return ImageOps.exif_transpose(path).convert("RGB")
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    return image


def image_key(image):
    return hashlib.sha256(str(image.size).encode()+image.tobytes()).hexdigest()


def clean_candidates(detections, size):
    result = []
    for detection in detections:
        box, score, label = detection.get("bbox"), detection.get("score"), detection.get("label")
        if not isinstance(box, (list, tuple)) or len(box) != 4 or not isinstance(label, str):
            continue
        if not isinstance(score, (int, float)) or not math.isfinite(score) or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in box):
            continue
        x1, y1, x2, y2 = box
        box = [max(0, min(size[0], x1)), max(0, min(size[1], y1)), max(0, min(size[0], x2)), max(0, min(size[1], y2))]
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        result.append({"label": label.strip().lower(), "bbox": box, "score": float(score), "source": "Grounding DINO"})
    return nms_by_label(result)


def assign_ids(candidates, previous):
    next_id = max((d["object_id"] for d in previous), default=0)+1
    used = set()
    result = []
    for candidate in sorted(candidates, key=lambda d: (-d["score"], d["bbox"][0], d["bbox"][1])):
        matches = [(calculate_iou(candidate["bbox"], old["bbox"]), old["object_id"]) for old in previous
                   if old["label"] == candidate["label"] and old["object_id"] not in used]
        overlap, identity = max(matches, default=(0, None))
        if overlap < .5:
            identity, next_id = next_id, next_id+1
        used.add(identity)
        result.append({**candidate, "object_id": identity})
    return result


def in_position(obj, position, size):
    x1, y1, x2, y2 = obj["bbox"]
    cx, cy = (x1+x2)/2, (y1+y2)/2
    return {None: True, "left": cx < size[0]/2, "right": cx >= size[0]/2,
            "top": cy < size[1]/2, "bottom": cy >= size[1]/2}[position]


def render_objects(image, objects, selected_ids, unknown_ids=()):
    result = image.copy()
    draw = ImageDraw.Draw(result)
    font = ImageFont.load_default(size=max(14, image.width//85))
    for obj in objects:
        identity = obj["object_id"]
        if identity not in selected_ids and identity not in unknown_ids:
            continue
        color = "lime" if identity in selected_ids else "orange"
        draw.rectangle(obj["bbox"], outline=color, width=max(2, image.width//450))
        if (obj["bbox"][2] - obj["bbox"][0]) >= 68 and (obj["bbox"][3] - obj["bbox"][1]) >= 56:
            draw.text((obj["bbox"][0], max(0, obj["bbox"][1]-20)),
                      f"#{identity} {obj['label']}" + (" ?" if identity in unknown_ids else ""),
                      fill=color, font=font, stroke_width=1, stroke_fill="black")
    return result


class VisualAssistant:
    def __init__(self, detector_factory, vlm_factory=lambda: None):
        self.detector_factory, self.vlm_factory = detector_factory, vlm_factory

    def run(self, image_path, query, state=None, threshold=.3, text_threshold=.25):
        if not query or not query.strip() or len(query) > 1000:
            raise QueryError("请输入 1～1000 字的查找条件或追问。")
        if not image_path:
            raise QueryError("请先上传图片。")
        image = load_image(image_path)
        fingerprint = image_key(image)
        current = copy.deepcopy(state) if state and state.get("image_key") == fingerprint else {
            "image_key": fingerprint, "objects": [], "selected_ids": [], "unknown_ids": [], "history": []}
        vlm = None
        try:
            plan = basic_plan(query)
        except QueryError:
            vlm = self.vlm_factory()
            if vlm is None:
                raise
            context = [{"object_id": d["object_id"], "label": d["label"]} for d in current["objects"] if d["object_id"] in current["selected_ids"]]
            plan = vlm.plan(query, context)
        semantic = bool(plan.attributes or plan.relation or plan.relations)
        if semantic:
            vlm = vlm or self.vlm_factory()
            if vlm is None:
                raise QueryError("该请求含属性或关系条件，需要 Colab 免费 GPU 或本地 GPU 上的视觉理解模型；当前基础模式不会忽略条件返回结果。")
        if plan.action == "inspect":
            target = next((o for o in current["objects"] if o["object_id"] == plan.object_id), None)
            if target is None:
                raise QueryError("当前图片没有这个对象编号，请先检测或查看框上的编号。")
            message = f"对象 #{target['object_id']}：检测类别 {target['label']}；检测分数 {target['score']:.3f}（不是准确率）。\n边界框：{target['bbox']}。"
            details = {"plan": plan.to_dict(), "object": target}
            selected, unknown = [target["object_id"]], []
        else:
            if plan.targets:
                prompt = ". ".join(plan.targets) + "."
                detections, _ = self.detector_factory().predict(image_path, prompt, threshold, text_threshold)
                if len(plan.targets) > 1:
                    # Grounding DINO can join words across target boundaries.
                    # Only assign a class when the phrase resolves to one target.
                    labels = {label_key(target): target for target in plan.targets}
                    detections = [
                        {**item, "label": labels[key]}
                        for item in detections
                        if (key := label_key(resolve_prompt_label(str(item.get("label", "")), prompt))) in labels
                    ]
                candidates = assign_ids(clean_candidates(detections, image.size), current["objects"])
                if plan.action == "refine" and current["history"]:
                    previous_ids = set(current["selected_ids"] + current["unknown_ids"])
                    candidates = [o for o in candidates if o["object_id"] in previous_ids]
                # Update known objects without changing existing IDs used by follow-up questions.
                by_id = {o["object_id"]: o for o in current["objects"]}
                by_id.update({o["object_id"]: o for o in candidates})
                current["objects"] = list(by_id.values())
            elif current["history"] and plan.action in ("count", "refine"):
                candidates = [o for o in current["objects"] if o["object_id"] in current["selected_ids"]+current["unknown_ids"]]
            else:
                raise QueryError("请先指定要查找的物体，例如“框出杯子”或“person. car.”。")
            evidence = {}
            verification_note = "模型未给出有效复核或超过单次 32 个候选复核上限"
            eligible = [o for o in candidates if in_position(o, plan.position, image.size)]
            if semantic and eligible:
                # Bound total GPU work while checking more than one crowded-image batch.
                for offset in range(0, min(len(eligible), 32), 4):
                    try:
                        evidence.update(vlm.verify(image, eligible[offset:offset + 4], plan))
                    except QueryError:
                        continue
                    except (MemoryError, RuntimeError) as error:
                        if isinstance(error, MemoryError) or "out of memory" in str(error).lower():
                            verification_note = "显存或内存不足，停止后续复核；未完成的候选保留为无法确认"
                            break
                        raise
            for obj in candidates:
                identity = obj["object_id"]
                if obj not in eligible:
                    evidence[identity] = {"status": "no_match", "reason": "目标中心不在指定画面半区"}
                elif semantic:
                    evidence.setdefault(identity, {"status": "unknown", "reason": verification_note})
                    # A follow-up is an AND with the previous selection. Resolving a
                    # new attribute cannot erase uncertainty about an earlier one.
                    if (not plan.targets or (plan.action == "refine" and current["history"])) and identity in current["unknown_ids"] and evidence[identity]["status"] == "match":
                        evidence[identity] = {"status": "unknown", "reason": "本轮条件匹配，但上一轮条件仍未确认"}
                elif not plan.targets and identity in current["unknown_ids"]:
                    evidence[identity] = {"status": "unknown", "reason": "上一轮条件尚未确认"}
                else:
                    evidence[identity] = {"status": "match", "reason": "目标检测匹配"}
            selected = [o["object_id"] for o in candidates if evidence[o["object_id"]]["status"] == "match"]
            unknown = [o["object_id"] for o in candidates if evidence[o["object_id"]]["status"] == "unknown"]
            message = f"本次匹配 {len(selected)} 个目标；另有 {len(unknown)} 个候选无法确认。"
            if not candidates:
                message += "\n未检出目标，不代表图片中一定不存在。"
            if plan.position:
                message += "\n位置按目标框中心所在的画面半区筛选。"
            if semantic:
                message += "\n属性/关系由视觉模型复核，仍需检查图像证据；绿色为匹配，橙色为无法确认。"
            else:
                message += "\n计数来自检测框，可能受漏检和误检影响。"
            details = {"plan": plan.to_dict(), "matched_count": len(selected), "unknown_count": len(unknown),
                       "objects": [{**o, "verification": evidence[o["object_id"]]} for o in candidates]}
        current.update(selected_ids=selected, unknown_ids=unknown)
        current["history"] = (current["history"]+[{"query": query, "answer": message}])[-10:]
        return render_objects(image, current["objects"], selected, unknown), message, details, current
