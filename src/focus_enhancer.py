"""Small-object focus enhancement powered by Swin2SR (mv-lab/swin2sr) and SAHI GreedyNMM (obss/sahi).

Provides:
1. Lightweight neural 2x/4x super-resolution (caidas/swin2SR-lightweight-x2-64) with exact
   unpadded coordinate preservation and automatic offline fallback to CLAHE + Unsharp + Lanczos.
2. SAHI-style overlapping slice generation and Greedy Non-Maximum Merging (GreedyNMM) with
   Intersection-over-Smaller-Area (IOS) to heal split objects across slice seams.
"""
from math import ceil
import os
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter
from src.postprocess import calculate_iou, label_key

SWIN2SR_MODEL_ID = os.environ.get("OPENVISION_SR_MODEL", "caidas/swin2SR-lightweight-x2-64")

FOCUS_STRENGTH_CHOICES = [
    ("标准增强（2× 锐化）", "standard"),
    ("超分增强（Swin2SR + SAHI）", "sr_sahi"),
    ("极限微距（4× 超分 + 密切片）", "ultra_sr"),
]

FOCUS_STRENGTH_CONFIG = {
    "standard": {
        "key": "standard",
        "label": "标准增强",
        "method_tag": "2×保边锐化",
        "use_sr": False,
        "sr_passes": 0,
        "min_side": 640,
        "max_scale": 2.0,
        "max_dim": 1024,
        "conf_factor": 0.75,
        "subtile": False,
        "tile_size": 640,
        "overlap": 0.25,
        "ppe_imgsz": 960,
    },
    "sr_sahi": {
        "key": "sr_sahi",
        "label": "Swin2SR+SAHI",
        "method_tag": "Swin2SR超分+SAHI切片",
        "use_sr": True,
        "sr_passes": 1,
        "min_side": 960,
        "max_scale": 2.8,
        "max_dim": 1280,
        "conf_factor": 0.58,
        "subtile": True,
        "tile_size": 512,
        "overlap": 0.28,
        "ppe_imgsz": 1088,
    },
    "ultra_sr": {
        "key": "ultra_sr",
        "label": "4×超分微距",
        "method_tag": "4×超分+SAHI密切片",
        "use_sr": True,
        "sr_passes": 2,
        "min_side": 1152,
        "max_scale": 4.0,
        "max_dim": 1440,
        "conf_factor": 0.45,
        "subtile": True,
        "tile_size": 384,
        "overlap": 0.35,
        "ppe_imgsz": 1280,
    },
}

BOOST_ALIASES = {
    "standard": "standard",
    "deep": "sr_sahi",
    "sr_sahi": "sr_sahi",
    "ultra": "ultra_sr",
    "ultra_sr": "ultra_sr",
}

VALID_FOCUS_BOOSTS = set(BOOST_ALIASES.keys())


def resolve_focus_config(boost="sr_sahi"):
    key = BOOST_ALIASES.get(str(boost or "sr_sahi"), "sr_sahi")
    return FOCUS_STRENGTH_CONFIG[key]


def enhance_crop_classical(crop, target_size=None):
    """Edge-preserving contrast recovery (CLAHE) + Lanczos upscale + gentle Unsharp Mask."""
    rgb = crop.convert("RGB")
    try:
        import cv2
        arr = np.asarray(rgb, dtype=np.uint8)
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
        l_enhanced = cv2.addWeighted(l_chan, 0.5, clahe.apply(l_chan), 0.5, 0)
        merged = cv2.merge((l_enhanced, a_chan, b_chan))
        rgb = Image.fromarray(cv2.cvtColor(merged, cv2.COLOR_LAB2RGB))
    except Exception:
        pass

    if target_size is not None and tuple(target_size) != rgb.size:
        nw, nh = max(16, int(target_size[0])), max(16, int(target_size[1]))
        rgb = rgb.resize((nw, nh), Image.Resampling.LANCZOS)

    return rgb.filter(ImageFilter.UnsharpMask(radius=1.15, percent=110, threshold=3))


class Swin2SRUpscaler:
    """Lazy wrapper around HuggingFace Swin2SRForImageSuperResolution (mv-lab/swin2sr)."""

    def __init__(self, model_id=SWIN2SR_MODEL_ID):
        self.model_id = model_id
        self.processor = None
        self.model = None
        self.device = "cpu"
        self.failed = False

    def _ensure_loaded(self):
        if self.model is not None:
            return True
        if self.failed or os.environ.get("OPENVISION_DISABLE_SR") == "1":
            return False
        try:
            import torch
            # On CPU-only hosts, neural Transformer SR adds multi-second frame latency and HF network checks;
            # reserve neural Swin2SR for CUDA GPUs (e.g. Colab T4) unless explicitly forced.
            if not torch.cuda.is_available() and os.environ.get("OPENVISION_FORCE_CPU_SR") != "1":
                return False
            from transformers import Swin2SRForImageSuperResolution, Swin2SRImageProcessor

            cache_dir = Path(__file__).resolve().parents[1] / ".runtime/models/swin2sr"
            cache_dir.mkdir(parents=True, exist_ok=True)
            try:
                self.processor = Swin2SRImageProcessor.from_pretrained(
                    self.model_id, cache_dir=str(cache_dir), local_files_only=True
                )
                self.model = Swin2SRForImageSuperResolution.from_pretrained(
                    self.model_id, cache_dir=str(cache_dir), local_files_only=True
                )
            except Exception:
                if os.environ.get("HF_HUB_OFFLINE") == "1":
                    raise
                self.processor = Swin2SRImageProcessor.from_pretrained(
                    self.model_id, cache_dir=str(cache_dir)
                )
                self.model = Swin2SRForImageSuperResolution.from_pretrained(
                    self.model_id, cache_dir=str(cache_dir)
                )
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model.to(self.device).eval()
            return True
        except Exception:
            self.failed = True
            self.processor = None
            self.model = None
            return False

    def upscale_2x(self, image):
        """Run exact 2x neural super-resolution without window-padding coordinate drift."""
        if not self._ensure_loaded():
            return None
        import torch

        rgb = image.convert("RGB")
        in_w, in_h = rgb.size
        # Bound input size on CPU/GPU so real-time camera focus remains responsive.
        max_input_side = 448 if self.device == "cuda" else 224
        work = rgb
        if max(in_w, in_h) > max_input_side:
            ratio = max_input_side / float(max(in_w, in_h))
            work = rgb.resize((max(8, round(in_w * ratio)), max(8, round(in_h * ratio))), Image.Resampling.LANCZOS)

        ww, wh = work.size
        with torch.inference_mode():
            inputs = self.processor(work, return_tensors="pt").to(self.device)
            outputs = self.model(**inputs)
            recon = outputs.reconstruction.data.squeeze(0).float().cpu().clamp_(0.0, 1.0).numpy()

        out_arr = np.transpose(recon, (1, 2, 0))
        out_arr = np.rint(out_arr * 255.0).astype(np.uint8)
        sr_img = Image.fromarray(out_arr)
        # Crop away any right/bottom padding introduced by Swin2SR window_size=8 alignment!
        exact_2x = (ww * 2, wh * 2)
        if sr_img.size != exact_2x and sr_img.width >= exact_2x[0] and sr_img.height >= exact_2x[1]:
            sr_img = sr_img.crop((0, 0, exact_2x[0], exact_2x[1]))
        if work.size != (in_w, in_h):
            sr_img = sr_img.resize((in_w * 2, in_h * 2), Image.Resampling.LANCZOS)
        return sr_img


_sr_upscaler = None


def get_sr_upscaler():
    global _sr_upscaler
    if _sr_upscaler is None:
        _sr_upscaler = Swin2SRUpscaler()
    return _sr_upscaler


def release_focus_enhancer():
    global _sr_upscaler
    _sr_upscaler = None


def enhance_focus_crop(crop, boost="sr_sahi", upscaler=None):
    """Upscale and sharpen a 1:1 native camera crop for tiny/distant object recognition.

    Returns (enhanced_pil_image, resolved_config_dict, used_neural_sr_bool).
    """
    import torch
    cfg = resolve_focus_config(boost)
    cw, ch = max(1, crop.width), max(1, crop.height)
    has_cuda = torch.cuda.is_available() or upscaler is not None
    max_dim = float(cfg["max_dim"]) if has_cuda else min(float(cfg["max_dim"]), 800.0)
    min_side = float(cfg["min_side"]) if has_cuda else min(float(cfg["min_side"]), 640.0)
    scale = min(
        float(cfg["max_scale"]),
        max_dim / max(cw, ch),
        max(1.0, min_side / min(cw, ch)),
    )
    target_w = max(16, round(cw * scale))
    target_h = max(16, round(ch * scale))

    used_sr = False
    current = crop.convert("RGB")
    if cfg["use_sr"] and scale > 1.12:
        sr = get_sr_upscaler() if upscaler is None else upscaler
        sr_once = sr.upscale_2x(current) if sr is not None else None
        if sr_once is not None:
            used_sr = True
            current = sr_once
            # Optional second 2x pass in ultra_sr mode when crop is still tiny (<240px)
            if cfg.get("sr_passes", 1) >= 2 and max(current.size) <= 240 and scale >= 3.0:
                sr_twice = sr.upscale_2x(current)
                if sr_twice is not None:
                    current = sr_twice
            if current.size != (target_w, target_h):
                current = current.resize((target_w, target_h), Image.Resampling.LANCZOS)
            current = current.filter(ImageFilter.UnsharpMask(radius=1.0, percent=85, threshold=3))

    if not used_sr:
        if scale <= 1.05:
            current = enhance_crop_classical(current, target_size=None)
        else:
            current = enhance_crop_classical(current, target_size=(target_w, target_h))

    effective_cfg = dict(cfg)
    if cfg["use_sr"] and not used_sr:
        effective_cfg["method_tag"] = f"{round(scale, 1)}×保边增强+SAHI"
    return current, effective_cfg, used_sr


def calculate_ios(box1, box2):
    """Intersection over Smaller Area (SAHI metric for sliced small-object merging)."""
    ix1, iy1 = max(box1[0], box2[0]), max(box1[1], box2[1])
    ix2, iy2 = min(box1[2], box2[2]), min(box1[3], box2[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    smaller = min(area1, area2)
    return inter / smaller if smaller > 0.0 else 0.0


def sahi_slice_regions(width, height, slice_size=512, overlap_ratio=0.28, max_slices=20):
    """Generate SAHI overlapping slice windows across an enhanced focus crop."""
    slice_size = max(64, int(slice_size))
    overlap_ratio = min(0.45, max(0.1, float(overlap_ratio)))

    def axis_starts(length, win):
        if length <= win:
            return [0]
        step = max(16, win * (1.0 - overlap_ratio))
        count = ceil((length - win) / step) + 1
        return sorted(set(round(i * (length - win) / max(1, count - 1)) for i in range(count)))

    win = slice_size
    while True:
        xs = axis_starts(width, win)
        ys = axis_starts(height, win)
        if len(xs) * len(ys) <= max_slices or win >= max(width, height):
            break
        win = round(win * 1.25)

    return [(x, y, min(x + win, width), min(y + win, height)) for y in ys for x in xs]


def greedy_nmm(detections, match_threshold=0.5, match_metric="IOS"):
    """SAHI Greedy Non-Maximum Merging (GreedyNMM) grouped by canonical label.

    Merges overlapping or slice-split predictions of the same object into a unified
    bounding box while preserving distinct nearby small objects.
    """
    if not detections:
        return []
    metric = str(match_metric or "IOS").upper()
    merged_all = []
    labels = sorted(set(label_key(d["label"]) for d in detections))

    for group_label in labels:
        pool = sorted(
            (dict(d) for d in detections if label_key(d["label"]) == group_label),
            key=lambda x: float(x.get("score", 0.0)),
            reverse=True,
        )
        while pool:
            anchor = pool.pop(0)
            ax1, ay1, ax2, ay2 = (float(v) for v in anchor["bbox"])
            anchor_area = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
            survivors = []
            for cand in pool:
                cb = [float(v) for v in cand["bbox"]]
                cand_area = max(1e-6, (cb[2] - cb[0]) * (cb[3] - cb[1]))
                iou = calculate_iou([ax1, ay1, ax2, ay2], cb)
                ios = calculate_ios([ax1, ay1, ax2, ay2], cb)
                size_ratio = min(anchor_area, cand_area) / max(anchor_area, cand_area)
                matched = (
                    iou >= match_threshold
                    or (metric == "IOS" and ios >= match_threshold and size_ratio >= 0.22)
                )
                if matched:
                    # Merge split slice fragments into their tight union
                    ax1, ay1 = min(ax1, cb[0]), min(ay1, cb[1])
                    ax2, ay2 = max(ax2, cb[2]), max(ay2, cb[3])
                    anchor_area = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
                    if not anchor.get("detail") and cand.get("detail"):
                        anchor["detail"] = cand["detail"]
                else:
                    survivors.append(cand)
            anchor["bbox"] = [ax1, ay1, ax2, ay2]
            merged_all.append(anchor)
            pool = survivors
    return merged_all


def find_salient_foreground_boxes(image, max_boxes=4):
    """Locate distinct high-contrast physical objects inside a focus crop using OpenCV edges.

    Used ONLY to corroborate sub-threshold open-vocabulary detections inside a user's
    explicit focus box (never invents boxes on uniform/blank backgrounds).
    """
    try:
        import cv2
    except Exception:
        return []
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]
    if h < 16 or w < 16:
        return []
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # Uniform / blank background guard: require meaningful intensity spread
    if float(np.percentile(gray, 95) - np.percentile(gray, 5)) < 22.0:
        return []
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    med = float(np.median(blur))
    low = int(max(18, 0.55 * med))
    high = int(max(45, min(220, 1.25 * med)))
    edges = cv2.Canny(blur, low, high)
    k = max(3, min(11, round(min(w, h) * 0.035)) | 1)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((k, k), dtype=np.uint8), iterations=2)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    crop_area = float(w * h)
    proposals = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = float(bw * bh)
        if area < crop_area * 0.015 or area > crop_area * 0.94:
            continue
        if min(bw, bh) < 6:
            continue
        # Measure interior-vs-ring contrast so flat noise contours are rejected
        pad = max(4, round(min(bw, bh) * 0.25))
        ox1, oy1 = max(0, x - pad), max(0, y - pad)
        ox2, oy2 = min(w, x + bw + pad), min(h, y + bh + pad)
        outer = blur[oy1:oy2, ox1:ox2]
        inner = blur[y:y + bh, x:x + bw]
        if outer.size <= inner.size:
            continue
        ring_mean = (float(outer.sum()) - float(inner.sum())) / max(1, outer.size - inner.size)
        contrast = abs(float(inner.mean()) - ring_mean) + float(inner.std()) * 0.5
        if contrast >= 14.0:
            proposals.append((contrast * (area / crop_area) ** 0.25, [float(x), float(y), float(x + bw), float(y + bh)]))
    proposals.sort(key=lambda item: item[0], reverse=True)
    return [box for _, box in proposals[:max_boxes]]

