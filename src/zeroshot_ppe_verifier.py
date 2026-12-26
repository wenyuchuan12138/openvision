"""Universal zero-shot open-vocabulary PPE head & torso verifier powered by SigLIP2.

No custom branch classifier weights required: uses pretrained generalist vision-language
contrastive scoring (with purely affirmative competing visual descriptions to avoid
bag-of-words negation bias) to:
1. Distinguish rigid construction hard hats / safety helmets from bare hair and soft
   cloth baseball caps / beanies / hoods.
2. Distinguish high-visibility reflective safety vests from ordinary hoodies, sweaters,
   jackets, and plain everyday clothing.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
LOCAL_SIGLIP2_DIR = ROOT / ".venv/models/siglip2-base-patch16-224"
DEFAULT_SIGLIP2_ID = "google/siglip2-base-patch16-224"

HEAD_PROMPTS = [
    "this is a photo of a hard plastic construction safety helmet",
    "this is a photo of uncovered human hair on a bare head",
    "this is a photo of a soft cloth baseball cap or knit beanie",
]

TORSO_PROMPTS = [
    "this is a photo of a fluorescent high visibility reflective safety vest",
    "this is a photo of a dark hoodie, sweatshirt, or plain casual jacket",
    "this is a photo of an ordinary shirt, sweater, or everyday clothing",
]


def _resolve_siglip2_source() -> str:
    override = os.environ.get("OPENVISION_SIGLIP2_MODEL", "").strip()
    if override:
        return override
    if (LOCAL_SIGLIP2_DIR / "model.safetensors").is_file():
        return str(LOCAL_SIGLIP2_DIR)
    return DEFAULT_SIGLIP2_ID


def _as_feature_tensor(out) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    if hasattr(out, "image_embeds") and out.image_embeds is not None:
        return out.image_embeds
    if hasattr(out, "text_embeds") and out.text_embeds is not None:
        return out.text_embeds
    return out[0]


@lru_cache(maxsize=1)
def get_zeroshot_ppe_model():
    """Lazily load SigLIP2 processor, model, and pre-encoded head/torso text embeddings."""
    if os.environ.get("OPENVISION_DISABLE_ZEROSHOT_PPE", "").strip().lower() in {"1", "true", "yes", "off"}:
        return None
    try:
        from transformers import AutoModel, AutoProcessor

        source = _resolve_siglip2_source()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        processor = AutoProcessor.from_pretrained(source)
        model = AutoModel.from_pretrained(source).to(device).eval()

        with torch.inference_mode():
            head_txt = processor(text=HEAD_PROMPTS, padding="max_length", max_length=64, return_tensors="pt").to(device)
            torso_txt = processor(text=TORSO_PROMPTS, padding="max_length", max_length=64, return_tensors="pt").to(device)
            head_embeds = _as_feature_tensor(model.get_text_features(**head_txt)).float()
            head_embeds = head_embeds / head_embeds.norm(p=2, dim=-1, keepdim=True)
            torso_embeds = _as_feature_tensor(model.get_text_features(**torso_txt)).float()
            torso_embeds = torso_embeds / torso_embeds.norm(p=2, dim=-1, keepdim=True)

        return {
            "processor": processor,
            "model": model,
            "device": device,
            "head_embeds": head_embeds,
            "torso_embeds": torso_embeds,
        }
    except Exception as exc:
        print(f"[ZeroShotPPE] SigLIP2 load skipped: {exc}")
        return None


def release_zeroshot_ppe_verifier():
    get_zeroshot_ppe_model.cache_clear()


def _has_real_visual_texture(crop: Image.Image, min_side: int = 14, min_std: float = 8.0) -> bool:
    if crop is None or crop.width < min_side or crop.height < min_side:
        return False
    arr = np.asarray(crop.convert("RGB"), dtype=np.float32)
    return float(np.std(arr)) >= min_std


@torch.inference_mode()
def score_ppe_crops_zeroshot(
    head_crops: dict[int, Image.Image],
    torso_crops: dict[int, Image.Image],
) -> tuple[dict[int, dict], dict[int, dict]]:
    """Batch-score localized person head and torso crops with zero-shot SigLIP2.

    Skips synthetic uniform blank canvases (`std < 8.0`) automatically so unit tests
    using `Image.new('RGB', ...)` run instantaneously without loading VLM weights.
    """
    valid_heads = {pid: im for pid, im in (head_crops or {}).items() if _has_real_visual_texture(im, min_side=14)}
    valid_torsos = {pid: im for pid, im in (torso_crops or {}).items() if _has_real_visual_texture(im, min_side=18)}
    if not valid_heads and not valid_torsos:
        return {}, {}

    bundle = get_zeroshot_ppe_model()
    if bundle is None:
        return {}, {}

    processor = bundle["processor"]
    model = bundle["model"]
    device = bundle["device"]
    scale = model.logit_scale.exp()
    bias = model.logit_bias

    ordered_ids = [("head", pid, im) for pid, im in valid_heads.items()] + [
        ("torso", pid, im) for pid, im in valid_torsos.items()
    ]
    all_imgs = [item[2].convert("RGB") for item in ordered_ids]

    img_inputs = processor(images=all_imgs, return_tensors="pt").to(device)
    use_fp16 = str(device).startswith("cuda")
    with torch.amp.autocast("cuda", enabled=use_fp16):
        img_embeds = _as_feature_tensor(model.get_image_features(**img_inputs))
    img_embeds = img_embeds.float()
    img_embeds = img_embeds / img_embeds.norm(p=2, dim=-1, keepdim=True)

    head_scores: dict[int, dict] = {}
    torso_scores: dict[int, dict] = {}

    n_heads = len(valid_heads)
    if n_heads > 0:
        h_emb = img_embeds[:n_heads]
        h_logits = (h_emb @ bundle["head_embeds"].float().T) * scale.float() + bias.float()
        h_probs = h_logits.softmax(dim=-1).cpu().tolist()
        for (_, pid, _), p in zip(ordered_ids[:n_heads], h_probs):
            helmet_p = float(p[0])
            bare_p = float(p[1])
            cap_p = float(p[2])
            head_scores[pid] = {
                "helmet_prob": round(helmet_p, 4),
                "bare_prob": round(bare_p, 4),
                "soft_cap_prob": round(cap_p, 4),
                "non_helmet_prob": round(bare_p + cap_p, 4),
            }

    if len(valid_torsos) > 0:
        t_emb = img_embeds[n_heads:]
        t_logits = (t_emb @ bundle["torso_embeds"].float().T) * scale.float() + bias.float()
        t_probs = t_logits.softmax(dim=-1).cpu().tolist()
        for (_, pid, _), p in zip(ordered_ids[n_heads:], t_probs):
            vest_p = float(p[0])
            plain_p = float(p[1] + p[2])
            torso_scores[pid] = {
                "vest_prob": round(vest_p, 4),
                "plain_prob": round(plain_p, 4),
            }

    return head_scores, torso_scores
