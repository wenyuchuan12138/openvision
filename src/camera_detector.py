"""Grounded camera detection with bounded prompts, exact labels, and far-range tiling."""
from functools import lru_cache
import os
from pathlib import Path
from src.execution_context import MODEL_LOCK
from src.camera_vocabulary import COMMON_CLASSES, prompts_for, canonical_label
from src.focus_enhancer import (
    calculate_ios,
    enhance_focus_crop,
    find_salient_foreground_boxes,
    greedy_nmm,
    sahi_slice_regions,
)
from src.postprocess import nms_by_label, calculate_iou, duplicate_box, label_key
from src.sliced_detection import merge_slice_detections, tile_regions


def magnify_focus_crop(crop, boost='sr_sahi'):
    enhanced, cfg, _ = enhance_focus_crop(crop, boost=boost)
    return enhanced, cfg


def merge_detections(primary, supplementary):
    """Fill uncovered objects without comparing uncalibrated model scores."""
    result = nms_by_label(primary)
    for item in sorted(supplementary, key=lambda d: d['score'], reverse=True):
        if not any(duplicate_box(item['bbox'], other['bbox'])
                   if label_key(item['label']) == label_key(other['label']) else
                   calculate_iou(item['bbox'], other['bbox']) > .75 for other in result):
            result.append(item)
    return result


def gate_small_candidates(grounded, fast, conf, previous_candidates=()):
    """Accept sub-threshold small boxes only when dual-model or two-step corroborated."""
    confirmed = [d for d in grounded if d['score'] >= conf]
    fast_confirmed = [d for d in fast if d['score'] >= conf]
    confirmed = merge_detections(confirmed, fast_confirmed)

    sub_grounded = [d for d in grounded if d['score'] < conf]
    sub_fast = [d for d in fast if d['score'] < conf]
    corroborated = []
    for item in sub_grounded + sub_fast:
        box = item['bbox']
        if min(box[2] - box[0], box[3] - box[1]) > 48:
            continue  # Large objects do not need sub-threshold relaxation.
        dual_agree = (
            any(o['label'] == item['label'] and calculate_iou(box, o['bbox']) >= .40
                for o in (fast if item in sub_grounded else grounded))
        )
        temporal_agree = any(
            o['label'] == item['label'] and calculate_iou(box, o['bbox']) >= .35
            for o in previous_candidates
        )
        if dual_agree or temporal_agree:
            corroborated.append(item)
    next_memory = [dict(d) for d in (sub_grounded + sub_fast)[:32]]
    return merge_detections(confirmed, corroborated), next_memory


class CameraDetector:
    supports_far_range = True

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
        self._tile_cursor = 0
        self._recent_subthreshold = []
        self._recent_key = None

    def _fast_targets(self, image, targets, conf, imgsz=640, compete_default=True):
        if self.fast_model is None:
            root = Path(__file__).resolve().parents[1]
            os.environ.setdefault('YOLO_CONFIG_DIR', str(root/'.runtime/yolo'))
            os.environ.setdefault('YOLO_AUTOINSTALL', 'false')
            (root/'.runtime/yolo').mkdir(parents=True, exist_ok=True)
            from ultralytics import YOLOWorld
            weights = root/'.runtime/models/yolov8s-worldv2.pt'
            weights.parent.mkdir(parents=True, exist_ok=True)
            self.fast_model = YOLOWorld(str(weights)).to(self.detector.device)
        requested = tuple(prompts_for(list(targets), self.default_classes))
        requested_set = set(requested)
        if list(targets) == ['__all__'] or not compete_default:
            prompts = tuple(dict.fromkeys(requested))
        else:
            prompts = tuple(dict.fromkeys((*prompts_for(['__all__'], self.default_classes), *sorted(requested_set))))
        if prompts != self.fast_prompts:
            self.fast_model.set_classes(list(prompts))
            self.fast_prompts = prompts
        result = self.fast_model.predict(image, conf=float(conf), imgsz=int(imgsz),
                                        iou=.5, agnostic_nms=False, verbose=False)[0]
        found = [dict(bbox=row[:4], score=row[4], label=canonical_label(result.names[int(row[5])], targets))
                 for row in result.boxes.data.cpu().tolist() if result.names[int(row[5])] in requested_set]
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

    def _next_tiles(self, width, height, tile_size=640, tiles_per_step=2):
        regions = tile_regions(width, height, size=tile_size, overlap=.2, max_tiles=25)
        if len(regions) <= 1 or tiles_per_step <= 0:
            return []
        count = min(int(tiles_per_step), len(regions))
        start = self._tile_cursor % len(regions)
        self._tile_cursor = (start + count) % len(regions)
        return [regions[(start + i) % len(regions)] for i in range(count)]

    def _map_tile_boxes(self, items, region, image_size):
        left, top, right, bottom = region
        width, height = image_size
        mapped = []
        for item in items:
            x1, y1, x2, y2 = item['bbox']
            if ((left and x1 <= 2) or (top and y1 <= 2) or
                    (right < width and x2 >= right - left - 2) or
                    (bottom < height and y2 >= bottom - top - 2)):
                continue
            box = [max(left, left + x1), max(top, top + y1),
                   min(right, left + x2), min(bottom, top + y2)]
            if box[2] > box[0] and box[3] > box[1]:
                mapped.append({**item, 'bbox': box})
        return mapped

    def _map_sahi_slice(self, items, region):
        left, top, right, bottom = region
        mapped = []
        for item in items:
            x1, y1, x2, y2 = item['bbox']
            box = [max(left, left + x1), max(top, top + y1),
                   min(right, left + x2), min(bottom, top + y2)]
            if (box[2] - box[0]) >= 3.0 and (box[3] - box[1]) >= 3.0:
                mapped.append({**item, 'bbox': box})
        return mapped

    def _call_grounded(self, image, targets, conf, shortest_edge=None, longest_edge=1333, compete_default=True):
        fn = self._grounded_targets
        if getattr(fn, '__func__', None) is CameraDetector._grounded_targets:
            return fn(image, targets, conf, shortest_edge=shortest_edge,
                      longest_edge=longest_edge, compete_default=compete_default)
        return fn(image, targets, conf, shortest_edge=shortest_edge, longest_edge=longest_edge)

    def _project_region_candidates(self, items, region_box, frame_size, crop_size, focus_box, method_tag):
        fw, fh = frame_size
        rx1, ry1, rx2, ry2 = region_box
        fx1, fy1, fx2, fy2 = focus_box
        fpx = [fx1 * fw, fy1 * fh, fx2 * fw, fy2 * fh]
        ox, oy = rx1 * fw, ry1 * fh
        rw, rh = (rx2 - rx1) * fw, (ry2 - ry1) * fh
        mw, mh = max(1, crop_size[0]), max(1, crop_size[1])
        projected = []
        for item in items:
            bx1, by1, bx2, by2 = item['bbox']
            # Only drop ultra-thin (<5% width/height) edge-clipping slivers
            if ((rx1 > .01 and bx1 <= 1.0 and (bx2 - bx1) < mw * .06) or
                    (ry1 > .01 and by1 <= 1.0 and (by2 - by1) < mh * .06) or
                    (rx2 < .99 and bx2 >= mw - 1.0 and (bx2 - bx1) < mw * .06) or
                    (ry2 < .99 and by2 >= mh - 1.0 and (by2 - by1) < mh * .06)):
                continue
            box = [
                max(0., ox + bx1 * (rw / mw)),
                max(0., oy + by1 * (rh / mh)),
                min(float(fw), ox + bx2 * (rw / mw)),
                min(float(fh), oy + by2 * (rh / mh)),
            ]
            if (box[2] - box[0]) < 2.5 or (box[3] - box[1]) < 2.5:
                continue
            # Strictly keep only detections belonging to the user's focus_box
            cx, cy = (box[0] + box[2]) * .5, (box[1] + box[3]) * .5
            center_in = (fpx[0] <= cx <= fpx[2] and fpx[1] <= cy <= fpx[3])
            if not center_in and calculate_ios(box, fpx) < .48:
                continue
            # Clamp slightly spilled context-window box edges neatly to focus_box if >80% inside
            clamped = [
                max(fpx[0], box[0]) if region_box != focus_box else box[0],
                max(fpx[1], box[1]) if region_box != focus_box else box[1],
                min(fpx[2], box[2]) if region_box != focus_box else box[2],
                min(fpx[3], box[3]) if region_box != focus_box else box[3],
            ]
            if (clamped[2] - clamped[0]) >= 2.5 and (clamped[3] - clamped[1]) >= 2.5:
                projected.append({
                    **item,
                    'bbox': clamped,
                    'detail': f"框选强度识别（{method_tag}）",
                })
        return projected

    def predict_focus_region(self, focus_crop, focus_box, frame_size, targets, conf,
                             boost='sr_sahi', full_image=None):
        """Run Swin2SR super-resolution + context halo + SAHI GreedyNMM (IOS) on boxed zone."""
        on_cuda = str(getattr(getattr(self, 'detector', None), 'device', 'cpu')).startswith('cuda')
        is_all = list(targets) == ['__all__']
        magnified, cfg, _ = enhance_focus_crop(focus_crop, boost=boost)
        deep_conf = max(.11, round(float(conf) * cfg['conf_factor'], 4))
        probe_conf = max(.055, round(deep_conf * .48, 4))

        short_edge = max(self.image_size, 960) if on_cuda else min(self.image_size, 800)
        long_edge = 1440 if on_cuda else 1120
        # Run full dual-model (Grounding DINO + YOLO-World) on the focus crop without unrelated 80-class dilution
        raw_grounded = self._call_grounded(
            magnified, targets, probe_conf,
            shortest_edge=short_edge, longest_edge=long_edge,
            compete_default=is_all,
        )
        raw_fast = (
            self._fast_targets(magnified, targets, probe_conf, imgsz=960 if on_cuda else 640, compete_default=is_all)
            if self.use_fast else []
        )
        confirmed_g = [d for d in raw_grounded if d['score'] >= deep_conf]
        confirmed_f = [d for d in raw_fast if d['score'] >= deep_conf]
        candidates = list(merge_detections(confirmed_g, confirmed_f))

        need_subtiles = (
            cfg['subtile']
            and (focus_crop.width > 320 or focus_crop.height > 320)
            and (magnified.width > cfg['tile_size'] * 1.15 or magnified.height > cfg['tile_size'] * 1.15)
            and (on_cuda or cfg['key'] == 'ultra_sr')
        )
        if need_subtiles:
            max_slices = (6 if cfg['key'] == 'ultra_sr' else 4) if on_cuda else 2
            sub_g, sub_f = [], []
            for region in sahi_slice_regions(
                magnified.width, magnified.height,
                slice_size=cfg['tile_size'], overlap_ratio=cfg['overlap'], max_slices=max_slices,
            ):
                sub = magnified.crop(region)
                if not is_all or not self.use_fast or on_cuda:
                    sub_g.extend(self._map_sahi_slice(
                        self._call_grounded(
                            sub, targets, deep_conf,
                            shortest_edge=800 if on_cuda else 640,
                            longest_edge=1200 if on_cuda else 960,
                            compete_default=is_all,
                        ),
                        region,
                    ))
                if self.use_fast:
                    sub_f.extend(self._map_sahi_slice(
                        self._fast_targets(sub, targets, deep_conf, imgsz=640, compete_default=is_all),
                        region,
                    ))
            candidates.extend(merge_detections(sub_g, sub_f))

        merged = greedy_nmm(candidates, match_threshold=.5, match_metric='IOS')
        # In all-object ('__all__') crops, suppress rectangular crop-border artifacts (e.g. 'picture frame')
        # spanning >=93% of both crop width & height when concrete interior objects are present,
        # and deduplicate cross-class boxes covering the exact same physical object (IoU > 0.65).
        mw_f, mh_f = float(max(1, magnified.width)), float(max(1, magnified.height))
        if is_all and len(merged) > 1:
            interior = [
                d for d in merged
                if (d['bbox'][2] - d['bbox'][0]) < mw_f * .93 or (d['bbox'][3] - d['bbox'][1]) < mh_f * .93
            ]
            if interior:
                merged = interior
        deduped = []
        for item in sorted(merged, key=lambda d: float(d.get('score', 0.)), reverse=True):
            if not any(calculate_iou(item['bbox'], kept['bbox']) > .65 for kept in deduped):
                deduped.append(item)

        projected = self._project_region_candidates(
            deduped,
            focus_box, frame_size, magnified.size, focus_box, cfg['method_tag'],
        )

        # Context-padded halo pass (+60% surrounding context) when tight crop lacks surrounding visual cues
        # (e.g. a tight box around a door handle without the door edge, or an electric meter on a wall).
        fx1, fy1, fx2, fy2 = focus_box
        span_w, span_h = fx2 - fx1, fy2 - fy1
        if not projected and full_image is not None and (span_w * span_h) < .45:
            pad_x, pad_y = max(.06, span_w * .65), max(.06, span_h * .65)
            ctx_box = [
                max(0., fx1 - pad_x),
                max(0., fy1 - pad_y),
                min(1., fx2 + pad_x),
                min(1., fy2 + pad_y),
            ]
            if (ctx_box[2] - ctx_box[0]) > span_w + .02 or (ctx_box[3] - ctx_box[1]) > span_h + .02:
                ctx_crop = full_image.crop((
                    max(0, round(ctx_box[0] * full_image.width)),
                    max(0, round(ctx_box[1] * full_image.height)),
                    min(full_image.width, round(ctx_box[2] * full_image.width)),
                    min(full_image.height, round(ctx_box[3] * full_image.height)),
                ))
                if ctx_crop.width >= 16 and ctx_crop.height >= 16:
                    ctx_mag, _, _ = enhance_focus_crop(ctx_crop, boost=boost)
                    ctx_conf = max(.08, round(deep_conf * .78, 4))
                    ctx_g = self._call_grounded(
                        ctx_mag, targets, ctx_conf,
                        shortest_edge=short_edge, longest_edge=long_edge,
                        compete_default=is_all,
                    )
                    ctx_f = (
                        self._fast_targets(ctx_mag, targets, ctx_conf, imgsz=960 if on_cuda else 640, compete_default=is_all)
                        if self.use_fast else []
                    )
                    ctx_merged = greedy_nmm(merge_detections(ctx_g, ctx_f), match_threshold=.5, match_metric='IOS')
                    projected.extend(self._project_region_candidates(
                        ctx_merged, ctx_box, frame_size, ctx_mag.size, focus_box, cfg['method_tag'] + '+上下文'
                    ))

        # Salient physical foreground corroboration: if user explicitly boxed a real high-contrast object
        # and semantic model scored between probe_conf (0.055) and deep_conf, promote corroborated match!
        if not projected:
            sub_pool = sorted(
                merge_detections(raw_grounded, raw_fast),
                key=lambda d: float(d.get('score', 0.)),
                reverse=True,
            )
            if sub_pool:
                salient_boxes = find_salient_foreground_boxes(magnified)
                corroborated = []
                for cand in sub_pool:
                    cb = cand['bbox']
                    if any(calculate_iou(cb, sb) >= .18 or calculate_ios(cb, sb) >= .42 for sb in salient_boxes):
                        corroborated.append(cand)
                if corroborated:
                    projected.extend(self._project_region_candidates(
                        greedy_nmm(corroborated[:3], match_threshold=.5, match_metric='IOS'),
                        focus_box, frame_size, magnified.size, focus_box, cfg['method_tag'] + '+显著增强',
                    ))

        return greedy_nmm(projected, match_threshold=.5, match_metric='IOS')

    def predict_targets(self, image, targets, conf, far_range=False, tiles_per_step=4,
                        focus_box=None, focus_image=None, focus_boost='sr_sahi'):
        conf = float(conf)
        with MODEL_LOCK:
            # When user selects a custom crop box, strictly run recognition ONLY on that cropped region
            # and skip all detection outside the crop box.
            if focus_box is not None:
                fx1, fy1, fx2, fy2 = focus_box
                crop = focus_image if focus_image is not None else image.crop((
                    max(0, round(fx1 * image.width)),
                    max(0, round(fy1 * image.height)),
                    min(image.width, round(fx2 * image.width)),
                    min(image.height, round(fy2 * image.height)),
                ))
                if crop.width < 8 or crop.height < 8:
                    return []
                return self.predict_focus_region(
                    crop, focus_box, image.size, targets, conf, boost=focus_boost, full_image=image
                )

            if not far_range:
                primary = self._grounded_targets(image, targets, conf)
                return (primary if not self.use_fast
                        else merge_detections(primary, self._fast_targets(image, targets, conf)))

            key = tuple(targets)
            if key != self._recent_key:
                self._recent_subthreshold = []
                self._recent_key = key
            relaxed = max(.18, round(conf * .78, 4))
            grounded_full = self._grounded_targets(
                image, targets, relaxed, shortest_edge=max(self.image_size, 1024), longest_edge=1600
            )
            fast_full = self._fast_targets(image, targets, relaxed, imgsz=1280) if self.use_fast else []
            full_merged, next_mem = gate_small_candidates(
                grounded_full, fast_full, conf, self._recent_subthreshold
            )

            tiles = self._next_tiles(image.width, image.height, tile_size=640, tiles_per_step=tiles_per_step)
            tile_grounded, tile_fast = [], []
            for region in tiles:
                crop = image.crop(region)
                if list(targets) != ['__all__'] or not self.use_fast:
                    raw_g = self._grounded_targets(crop, targets, relaxed, shortest_edge=800, longest_edge=1333)
                    tile_grounded.extend(self._map_tile_boxes(raw_g, region, image.size))
                if self.use_fast:
                    raw_f = self._fast_targets(crop, targets, relaxed, imgsz=640)
                    tile_fast.extend(self._map_tile_boxes(raw_f, region, image.size))

            if tile_grounded or tile_fast:
                tile_merged, tile_mem = gate_small_candidates(
                    tile_grounded, tile_fast, conf, self._recent_subthreshold
                )
                next_mem = (next_mem + tile_mem)[:32]
                self._recent_subthreshold = next_mem
                return merge_slice_detections(
                    sorted(tile_merged, key=lambda d: d['score'], reverse=True), primary=full_merged
                )
            self._recent_subthreshold = next_mem
            return full_merged

    def _grounded_targets(self, image, targets, conf, shortest_edge=None, longest_edge=1333, compete_default=True):
        import torch
        shortest_edge = self.image_size if shortest_edge is None else int(shortest_edge)
        requested = tuple(prompts_for(list(targets), self.default_classes))
        # Competing scene categories help distinguish an object from its wearer
        # or background. Inside focused single-object crops, omit unrelated 80-class dilution.
        labels = requested if (list(targets) == ['__all__'] or not compete_default) else tuple(dict.fromkeys(
            (*requested, *prompts_for(list(self.default_classes)))))
        detections = []
        use_hmm = (
            hasattr(self.detector, 'predict_fast_hmm')
            and getattr(self.detector, 'neural_hmm', None) is not None
        )
        with MODEL_LOCK, torch.inference_mode():
            for group, text, spans in self._batches(labels):
                if not any(label in requested for label in group):
                    continue
                if use_hmm:
                    batch_found = self.detector.predict_fast_hmm(
                        image, group, threshold=float(conf),
                        shortest_edge=shortest_edge, longest_edge=int(longest_edge),
                    )
                    for item in batch_found:
                        if item['label'] in requested:
                            detections.append(dict(
                                bbox=item['bbox'],
                                score=item['score'],
                                label=canonical_label(item['label'], targets),
                            ))
                    continue
                inputs = self.processor(images=image, text=text, return_tensors='pt',
                    size={'shortest_edge': shortest_edge, 'longest_edge': int(longest_edge)}).to(self.detector.device)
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
