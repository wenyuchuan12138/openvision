"""Opt-in torso classifier for explicit missing-vest evidence."""
from functools import lru_cache
import os
from pathlib import Path

from src.spatial_analyzer import _resolution_insufficient


@lru_cache(maxsize=1)
def _load_classifier(weights, encoder_path):
    import torch
    from transformers import AutoImageProcessor, SiglipModel

    data = torch.load(weights, map_location="cpu", weights_only=True)
    processor = AutoImageProcessor.from_pretrained(encoder_path, local_files_only=True)
    encoder = SiglipModel.from_pretrained(encoder_path, local_files_only=True).eval().vision_model
    head = torch.nn.Linear(data["mean"].numel(), 1)
    head.load_state_dict(data["head"])
    return processor, encoder, head.eval(), data


def score_vest_absence(crops):
    import torch

    weights = os.environ["OPENVISION_VEST_ABSENCE_WEIGHTS"]
    encoder_path = os.environ.get("OPENVISION_VEST_ENCODER") or str(
        Path(__file__).resolve().parents[1] / ".venv/models/siglip2-base-patch16-224")
    processor, encoder, head, data = _load_classifier(weights, encoder_path)
    scores = []
    with torch.inference_mode():
        for start in range(0, len(crops), 12):
            batch = processor(images=crops[start:start + 12], return_tensors="pt")
            vectors = encoder(**batch).pooler_output
            scores.extend(head((vectors - data["mean"]) / data["scale"]).flatten().sigmoid().tolist())
    return scores


def add_vest_absence_evidence(image, persons, audits, verification, score=score_vest_absence):
    crops, targets = [], []
    for person, audit in zip(persons, audits, strict=True):
        owner = audit["person_id"]
        region = audit["regions"]
        if (verification[owner]["vest"]["reason"] != "no_local_vest_confirmation"
                or not region["body_reliable"]
                or _resolution_insufficient(person["bbox"], region, "vest")):
            continue
        left, top, right, bottom = map(round, region["body"])
        box = max(0, left), max(0, top), min(image.width, right), min(image.height, bottom)
        if min(box[2] - box[0], box[3] - box[1]) >= 14:
            targets.append(audit)
            crops.append(image.crop(box))
    if not crops:
        return
    for audit, confidence in zip(targets, score(crops), strict=True):
        if confidence >= .67:
            evidence = {"status": "absent", "visible": True, "explicit_negative": True,
                        "reason": "torso_classifier_absence", "score": confidence}
            verification[audit["person_id"]]["vest"] = evidence
            audit["verification"] = evidence
