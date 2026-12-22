"""Open-vocabulary detector upgraded to Route 2.5 MM-Grounding-DINO (Neural-HMM + s1-POMDP)."""
import os
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision.ops import nms
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from src.mm_hmm import (
    DEFAULT_HMM_WEIGHTS_PATH,
    DEFAULT_MM_GROUNDING_DINO_ID,
    LLMDetBackboneExtractor,
    NeuralHMMPOMDPDetector,
    NeuralLatentHMMDecoder,
)
from src.mm_hmm.geometry import box_cxcywh_to_xyxy


def parse_text_prompt(text_prompt):
    """Parse dot-separated prompt string or sequence into ordered unique lowercase labels."""
    if isinstance(text_prompt, (list, tuple)):
        raw = [str(item) for item in text_prompt]
    else:
        raw = str(text_prompt or "").split(".")
    labels = []
    seen = set()
    for part in raw:
        clean = " ".join(part.replace("_", " ").strip().lower().split())
        if clean and clean not in seen:
            seen.add(clean)
            labels.append(clean)
    return labels


def load_neural_hmm(weights_path=None, device="cpu"):
    """Load the trained ~43K Route 2.5 Forward-Backward Neural-HMM weights."""
    path = Path(weights_path) if weights_path is not None else DEFAULT_HMM_WEIGHTS_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Neural-HMM checkpoint not found: {path}")
    hmm = NeuralLatentHMMDecoder()
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    state_dict = ckpt.get("state_dict", ckpt.get("model_state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
    hmm.load_state_dict(state_dict, strict=True)
    hmm.to(device).eval()
    return hmm


class GroundingDINODetector:
    """Route 2.5 MM-Grounding-DINO open-vocabulary detector (Neural-HMM + s1-POMDP).

    - Static images default to full Route 2.5 (Forward-Backward Neural-HMM + Adaptive-Scale
      s1-POMDP + coverage-normalized cross-view Bayesian WBF).
    - Video / real-time camera / tiled sub-crops use fast 1x Pure Neural-HMM single-pass
      inference (still calibrated by learned s2 belief and stabilized Layer-5/6 boxes).
    """

    def __init__(
        self,
        model_id=DEFAULT_MM_GROUNDING_DINO_ID,
        device=None,
        hmm_weights=None,
        enable_pomdp=None,
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        local_model = Path(__file__).resolve().parents[1] / ".venv/models/mm_grounding_dino_tiny_o365v1_goldg_grit_v3det"
        if model_id == DEFAULT_MM_GROUNDING_DINO_ID and (local_model / "model.safetensors").is_file():
            model_id = str(local_model)

        self.device = str(device)
        self.model_id = model_id
        if enable_pomdp is None:
            env_flag = os.environ.get("OPENVISION_USE_POMDP", "1").strip().lower()
            self.enable_pomdp = env_flag not in {"0", "false", "no", "off"}
        else:
            self.enable_pomdp = bool(enable_pomdp)

        print(f"正在加载模型（V2 Route 2.5 MM-Grounding-DINO）：{model_id}")
        print(f"当前设备：{self.device}")

        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(self.device)
        self.model.eval()

        self.extractor = LLMDetBackboneExtractor(model=self.model, processor=self.processor, freeze=True)
        self.neural_hmm = load_neural_hmm(weights_path=hmm_weights, device=self.device)
        self.pomdp_detector = NeuralHMMPOMDPDetector(
            extractor=self.extractor,
            neural_hmm=self.neural_hmm,
            device=self.device,
        )

    def predict(self, image_path, text_prompt, threshold=0.30, text_threshold=0.25, small_objects=None):
        """Run open-vocabulary detection on an image path or PIL image."""
        if isinstance(image_path, Image.Image):
            image = ImageOps.exif_transpose(image_path).convert("RGB")
        else:
            with Image.open(image_path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")

        if small_objects is None:
            from src.execution_context import SMALL_OBJECTS
            small_objects = SMALL_OBJECTS.get()

        if small_objects:
            from src.sliced_detection import resolve_prompt_label, sliced_predict

            def detect_crop(crop):
                return [
                    {**item, "label": resolve_prompt_label(item["label"], text_prompt)}
                    for item in self.predict_image(
                        crop, text_prompt, threshold, text_threshold, use_pomdp=False
                    )
                ]

            found = sliced_predict(image, detect_crop)
        else:
            found = self.predict_image(image, text_prompt, threshold, text_threshold)
        return found, image

    @torch.inference_mode()
    def predict_fast_hmm(
        self,
        image,
        labels,
        threshold=0.30,
        shortest_edge=None,
        longest_edge=1333,
        nms_iou=0.65,
    ):
        """1x single-pass Pure Neural-HMM detection (fast for video, camera, and SAHI tiles)."""
        clean_labels = parse_text_prompt(labels)
        if not clean_labels:
            return []

        use_fp16 = self.device.startswith("cuda")
        proc_kwargs = {"images": [image], "text": [clean_labels], "padding": True, "return_tensors": "pt"}
        if shortest_edge is not None:
            proc_kwargs["size"] = {"shortest_edge": int(shortest_edge), "longest_edge": int(longest_edge)}
        inputs = self.processor(**proc_kwargs)
        inputs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

        with torch.amp.autocast("cuda", enabled=use_fp16):
            traj = self.extractor(
                pixel_values=inputs["pixel_values"],
                input_ids=inputs["input_ids"],
                token_type_ids=inputs.get("token_type_ids"),
                attention_mask=inputs.get("attention_mask"),
                pixel_mask=inputs.get("pixel_mask"),
            )

        hmm_out = self.neural_hmm(traj)
        tokenizer = getattr(self.processor, "tokenizer", None)
        phrase_probs = self.extractor.aggregate_phrase_scores(
            traj.layer_logits[0, -1].float(),
            inputs["input_ids"],
            tokenizer=tokenizer,
            text_labels=clean_labels,
        )
        beta = float(self.neural_hmm.get_cal_beta().item())
        cal_probs = self.neural_hmm.calibrate_phrase_probs(
            phrase_probs, hmm_out.converged_belief[0], beta=beta
        )
        boxes_xyxy = box_cxcywh_to_xyxy(hmm_out.stabilized_boxes[0].float()).clamp(0.0, 1.0)

        width, height = image.size
        detections = []
        thr = float(threshold)
        for cls_idx, label in enumerate(clean_labels):
            sc = cal_probs[:, cls_idx]
            keep = torch.where(sc >= thr)[0]
            if keep.numel() == 0:
                continue
            bc = boxes_xyxy[keep]
            scc = sc[keep]
            if bc.shape[0] > 1:
                nk = nms(bc, scc, float(nms_iou))
                bc, scc = bc[nk], scc[nk]
            for box, score in zip(bc.cpu().tolist(), scc.cpu().tolist()):
                x1 = round(max(0.0, box[0] * width), 2)
                y1 = round(max(0.0, box[1] * height), 2)
                x2 = round(min(float(width), box[2] * width), 2)
                y2 = round(min(float(height), box[3] * height), 2)
                if x2 > x1 and y2 > y1:
                    detections.append({
                        "label": label,
                        "score": round(float(score), 4),
                        "bbox": [x1, y1, x2, y2],
                    })
        detections.sort(key=lambda d: d["score"], reverse=True)
        return detections

    def predict_image(self, image, text_prompt, threshold=0.30, text_threshold=0.25, use_pomdp=None):
        """Detect objects in a PIL image using Route 2.5 POMDP (static) or 1x Neural-HMM (fast)."""
        labels = parse_text_prompt(text_prompt)
        if not labels:
            return []

        if use_pomdp is None:
            from src.execution_context import VIDEO_FAST_DETECT
            use_pomdp = self.enable_pomdp and not VIDEO_FAST_DETECT.get()

        if not use_pomdp or self.pomdp_detector is None:
            return self.predict_fast_hmm(image, labels, threshold=threshold)

        result = self.pomdp_detector.detect(image=image, text_labels=labels, max_per_image=100)
        width, height = image.size
        thr = float(threshold)
        detections = []
        for box, score, cid in zip(
            result.boxes_xyxy_norm.tolist(),
            result.scores.tolist(),
            result.class_ids.tolist(),
        ):
            if float(score) < thr:
                continue
            x1 = round(max(0.0, box[0] * width), 2)
            y1 = round(max(0.0, box[1] * height), 2)
            x2 = round(min(float(width), box[2] * width), 2)
            y2 = round(min(float(height), box[3] * height), 2)
            if x2 > x1 and y2 > y1:
                detections.append({
                    "label": labels[int(cid)],
                    "score": round(float(score), 4),
                    "bbox": [x1, y1, x2, y2],
                })
        return detections
