"""Grounded camera detection with bounded prompts and exact phrase labels."""
from functools import lru_cache
import os
from pathlib import Path
from src.execution_context import MODEL_LOCK
from src.camera_vocabulary import COMMON_CLASSES, prompts_for, canonical_label
from src.postprocess import nms_by_label, calculate_iou


def merge_detections(primary, supplementary):
    """Fill uncovered objects without comparing uncalibrated model scores."""
    result = list(primary)
    for item in sorted(supplementary, key=lambda d: d['score'], reverse=True):
        if not any(calculate_iou(item['bbox'], other['bbox']) >
                   (.5 if item['label'] == other['label'] else .75) for other in result):
            result.append(item)
    return result


class CameraDetector:
    def __init__(self, detector=None, image_size=800, use_fast=None):
        self.use_fast = detector is None if use_fast is None else use_fast
        if detector is None:
            from src.model_providers import get_detector
            detector = get_detector()
        self.detector = detector
        self.model = detector.model
        self.processor = detector.processor
        self.image_size = image_size
        self.default_classes = COMMON_CLASSES
        self.fast_model = None
        self.fast_prompts = None

    def _fast_targets(self, image, targets, conf):
        if self.fast_model is None:
            root = Path(__file__).resolve().parents[1]
            os.environ.setdefault('YOLO_CONFIG_DIR', str(root/'.runtime/yolo'))
            os.environ.setdefault('YOLO_AUTOINSTALL', 'false')
            (root/'.runtime/yolo').mkdir(parents=True, exist_ok=True)
            from ultralytics import YOLOWorld
            weights = root/'.runtime/models/yolov8s-worldv2.pt'
            weights.parent.mkdir(parents=True, exist_ok=True)
            self.fast_model = YOLOWorld(str(weights)).to(self.detector.device)
        requested = set(prompts_for(list(targets), self.default_classes))
        prompts = tuple(dict.fromkeys((*prompts_for(['__all__'], self.default_classes), *sorted(requested))))
        if prompts != self.fast_prompts:
            self.fast_model.set_classes(list(prompts))
            self.fast_prompts = prompts
        result = self.fast_model.predict(image, conf=float(conf), imgsz=640,
                                        iou=.5, agnostic_nms=False, verbose=False)[0]
        found = [dict(bbox=row[:4], score=row[4], label=canonical_label(result.names[int(row[5])], targets))
                 for row in result.boxes.data.cpu().tolist() if result.names[int(row[5])] in requested]
        return nms_by_label(found, iou_threshold=.5)

    @lru_cache(maxsize=16)
    def _batches(self, labels):
        # Grounding DINO has a 256-token text limit. Pack whole category names;
        # never silently truncate the tail of an all-object scan.
        batches, current = [], []
        for label in labels:
            candidate = '. '.join([*current, label])+'.'
            if len(self.processor.tokenizer(candidate)['input_ids']) > 200:
                if not current:
                    raise ValueError('物体名称过长，请使用简短的类别名称。')
                batches.append(current)
                current = []
                if len(self.processor.tokenizer(label+'.')['input_ids']) > 200:
                    raise ValueError('物体名称过长，请使用简短的类别名称。')
            current.append(label)
        if current:
            batches.append(current)
        result = []
        for group in batches:
            text = '. '.join(group)+'.'
            offsets = self.processor.tokenizer(text, return_offsets_mapping=True)['offset_mapping']
            spans, start = [], 0
            for label in group:
                end = start+len(label)
                spans.append([i for i, (a, b) in enumerate(offsets) if b > start and a < end])
                start = end+2
            result.append((group, text, spans))
        return result

    def predict_targets(self, image, targets, conf):
        with MODEL_LOCK:
            primary = self._grounded_targets(image, targets, conf)
            if not self.use_fast:
                return primary
            return merge_detections(primary, self._fast_targets(image, targets, conf))

    def _grounded_targets(self, image, targets, conf):
        import torch
        requested = tuple(prompts_for(list(targets), self.default_classes))
        # Competing scene categories help distinguish an object from its wearer
        # or background. Requested phrases come first and are never truncated.
        labels = requested if list(targets) == ['__all__'] else tuple(dict.fromkeys(
            (*requested, *prompts_for(list(self.default_classes)))))
        detections = []
        with MODEL_LOCK, torch.inference_mode():
            for group, text, spans in self._batches(labels):
                if not any(label in requested for label in group):
                    continue
                inputs = self.processor(images=image, text=text, return_tensors='pt',
                    size={'shortest_edge': self.image_size, 'longest_edge': 1333}).to(self.detector.device)
                output = self.model(**inputs)
                probabilities = output.logits[0].sigmoid()
                # Score complete phrases, not token fragments or joined labels.
                scores = torch.stack([probabilities[:, span].mean(-1) for span in spans], dim=-1)
                confidence, classes = scores.max(-1)
                keep = confidence >= float(conf)
                for score, cls, box in zip(confidence[keep].tolist(), classes[keep].tolist(),
                                           output.pred_boxes[0][keep].tolist()):
                    if group[cls] not in requested:
                        continue
                    x, y, w, h = box
                    bbox = [max(0, (x-w/2)*image.width), max(0, (y-h/2)*image.height),
                            min(image.width, (x+w/2)*image.width), min(image.height, (y+h/2)*image.height)]
                    if bbox[2] > bbox[0] and bbox[3] > bbox[1]:
                        detections.append(dict(bbox=bbox, score=score,
                            label=canonical_label(group[cls], targets)))
        detections = nms_by_label(detections, iou_threshold=.5)
        kept = []
        for item in sorted(detections, key=lambda d: d['score'], reverse=True):
            if not any(calculate_iou(item['bbox'], other['bbox']) > .85 for other in kept):
                kept.append(item)
        return kept


@lru_cache(maxsize=1)
def get_camera_detector():
    return CameraDetector()
