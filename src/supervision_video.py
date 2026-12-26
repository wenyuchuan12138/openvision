"""Roboflow Supervision (https://github.com/roboflow/supervision) integration for OpenVision.

Provides:
1. Temporal bounding-box smoothing via `sv.DetectionsSmoother` paired with ByteTrack IDs.
2. Broadcast-grade frame & video annotation (`sv.BoxAnnotator`, `sv.BoxCornerAnnotator`,
   `sv.TraceAnnotator(smooth=True)`, `sv.LabelAnnotator(smart_position=True)`), automatically
   hiding text banners on tiny (<56px) targets so distant workers are never covered.
3. Small-object sliced video detection via `sv.InferenceSlicer` (`NON_MAX_MERGE` + `IOS`).
4. Browser-playable H.264 (`libx264`, `yuv420p`) MP4 video writer powered by PyAV (`av`).
"""
from collections import Counter
from functools import lru_cache
from fractions import Fraction
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import supervision as sv
from src.safety_geometry import area, calculate_iou, intersection


def propagate_boxes(previous, current, items):
    """Move boxes between detector updates using consistent local feature motion."""
    if previous is None or not items:
        return []
    height, width = current.shape
    groups = []
    offset = 0
    for item in items:
        box = np.asarray(item['bbox'], dtype=np.float32)
        x1, y1, x2, y2 = box.astype(int)
        left, top = max(0, x1), max(0, y1)
        crop = previous[top:min(height, y2), left:min(width, x2)]
        if min(crop.shape) < 5:
            continue
        points = cv2.goodFeaturesToTrack(crop, 20, .02, 3)
        if min(crop.shape) < 16 and (points is None or len(points) < 3):
            points = cv2.goodFeaturesToTrack(crop, 12, .02, 1.5)
        if points is None or len(points) < 3:
            continue
        points += np.array([left, top], dtype=np.float32)
        end = offset + len(points)
        groups.append((item, box, points, slice(offset, end)))
        offset = end
    if not groups:
        return []
    points = np.concatenate([group[2] for group in groups])
    followed, found, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None)
    if followed is None:
        return []
    returned, back, _ = cv2.calcOpticalFlowPyrLK(current, previous, followed, None)
    if returned is None:
        return []
    good = found.ravel().astype(bool) & back.ravel().astype(bool)
    good &= np.linalg.norm((points - returned).reshape(-1, 2), axis=1) < 1.5
    displacement = (followed - points).reshape(-1, 2)
    updated = []
    for item, box, group_points, segment in groups:
        valid = good[segment]
        if np.count_nonzero(valid) < max(3, len(group_points) // 2):
            continue
        motion = displacement[segment][valid]
        # Round-trip flow can succeed on an occluder too. Require agreement
        # before extending a track or using its location at the next detection.
        bounds = box.astype(int)
        tolerance = float(np.clip(.05 * min(bounds[2:] - bounds[:2]), 1.5, 5.0))
        distance = np.linalg.norm(motion[:, None] - motion[None, :], axis=2)
        support = distance <= tolerance
        inliers = support[np.argmax(support.sum(axis=1))]
        anchors = group_points.reshape(-1, 2)[valid]
        tracked = anchors + motion
        required = max(3, .6 * len(motion))
        span = box[2:] - box[:2]
        if (np.count_nonzero(inliers) < required and item.get('label') == 'person'
                and span[1] >= 1.5 * span[0]
                and not any(other is not item and intersection(box, other['bbox']) > 0 for other in items)):
            # Limbs can move at different speeds while the person moves in
            # one direction. Do not use this fallback for overlapping boxes.
            median = np.median(motion, axis=0)
            speed = np.linalg.norm(median)
            lengths = np.linalg.norm(motion, axis=1)
            candidate = (lengths >= 1) & (motion @ median >= .9 * lengths * speed)
            candidate &= lengths <= speed + .1 * span[1]
            if speed >= 1 and np.count_nonzero(candidate) >= max(6, .8 * len(motion)):
                inliers = candidate
                required = np.count_nonzero(candidate)
        if np.count_nonzero(inliers) < required:
            # Scale changes distribute the corner velocities in different
            # directions. Require a strong shared transform before following.
            matrix, matched = cv2.estimateAffinePartial2D(
                anchors, tracked, method=cv2.RANSAC, ransacReprojThreshold=1.5)
            if matrix is None or np.count_nonzero(matched) < max(5, .8 * len(anchors)):
                continue
            scale = float(np.hypot(matrix[0, 0], matrix[1, 0]))
            if not .9 <= scale <= 1.1 or abs(matrix[1, 0]) > .12 * scale:
                continue
            corners = box.reshape(2, 2)
            center = corners.mean(axis=0)
            resized = center @ matrix[:, :2].T + matrix[:, 2] + (corners - center) * scale
        else:
            anchors, tracked = anchors[inliers], tracked[inliers]
            pivot = np.median(anchors, axis=0)
            delta = np.median(motion[inliers], axis=0)
            before = np.linalg.norm(anchors[:, None] - anchors[None, :], axis=2)
            far = before >= max(8, .25 * min(box[2:] - box[:2]))
            scale = 1.
            if np.count_nonzero(far) >= 6:
                after = np.linalg.norm(tracked[:, None] - tracked[None, :], axis=2)
                ratios = after[far] / before[far]
                estimate = float(np.median(ratios))
                if .92 <= estimate <= 1.08 and np.median(np.abs(ratios - estimate)) < .025:
                    scale = estimate
            resized = pivot + delta + (box.reshape(2, 2) - pivot) * scale
        moved = np.clip(resized.ravel(), 0, [width, height, width, height])
        if moved[2] > moved[0] and moved[3] > moved[1]:
            updated.append({**item, 'bbox': moved.tolist()})
    return updated


@lru_cache(maxsize=1)
def resolve_cjk_font_path():
    """Find a system CJK TrueType font on Windows or Linux/Colab for `sv.RichLabelAnnotator`."""
    candidates = (
        "C:/Windows/Fonts/msyhbd.ttc",
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/simsun.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/arphic/uming.ttc",
    )
    for p in candidates:
        if Path(p).is_file():
            return p
    return None


ASCII_STATUS_FALLBACK = {
    "符合": "OK",
    "待复核": "Review",
    "不符合": "Alert",
}


def sanitize_label_for_font(text, has_cjk_font):
    text = str(text or "")
    if has_cjk_font or text.isascii():
        return text
    for zh, en in ASCII_STATUS_FALLBACK.items():
        text = text.replace(zh, en)
    return text if text.isascii() else "".join(ch if ord(ch) < 128 else "" for ch in text).strip()

# Status color palette: 0 = satisfied (Emerald), 1 = unknown (Amber), 2 = not_satisfied (Crimson), 3 = general (Cyan)
STATUS_INDEX = {
    "satisfied": 0,
    "compliant": 0,
    "match": 0,
    "unknown": 1,
    "uncertain": 1,
    "not_satisfied": 2,
    "violation": 2,
    "general": 3,
}

TRACK_COLORS = (
    (37, 99, 235), (147, 51, 234), (8, 145, 178), (219, 39, 119),
    (4, 120, 87), (67, 56, 202), (77, 124, 15), (126, 34, 206),
)

SUPERVISION_PALETTE = sv.ColorPalette(colors=[
    sv.Color(r=16, g=185, b=129),   # 0: Emerald compliant / confirmed
    sv.Color(r=245, g=158, b=11),   # 1: Amber pending / review
    sv.Color(r=239, g=68, b=68),    # 2: Red violation
    sv.Color(r=6, g=182, b=212),    # 3: Cyan general object
    *(sv.Color(r=r, g=g, b=b) for r, g, b in TRACK_COLORS),
])


def parse_numeric_tracker_id(raw_id, fallback=1):
    """Extract stable positive integer tracker_id from '1:3' or integer IDs for Supervision."""
    if isinstance(raw_id, (int, np.integer)):
        return int(raw_id)
    text = str(raw_id or "")
    if ":" in text:
        epoch_part, local_part = text.split(":", 1)
        if epoch_part.isdigit() and local_part.isdigit():
            return int(epoch_part) * 10000 + int(local_part)
    digits = "".join(ch for ch in text if ch.isdigit())
    return int(digits) if digits else int(fallback)


class SupervisionBoxSmoother:
    """Thin wrapper over `sv.DetectionsSmoother` for dictionary track lists."""

    def __init__(self, length=5):
        self.smoother = sv.DetectionsSmoother(length=max(2, int(length)))

    def smooth_tracks(self, tracks):
        if not tracks:
            return []
        xyxy = np.asarray([t["bbox"] for t in tracks], dtype=np.float32).reshape(-1, 4)
        conf = np.asarray([float(t.get("score", 0.85)) for t in tracks], dtype=np.float32)
        cls_id = np.zeros(len(tracks), dtype=int)
        trk_id = np.asarray(
            [parse_numeric_tracker_id(t.get("track_id", t.get("local_id", i + 1)), i + 1)
             for i, t in enumerate(tracks)],
            dtype=int,
        )
        dets = sv.Detections(xyxy=xyxy, confidence=conf, class_id=cls_id, tracker_id=trk_id)
        smoothed = self.smoother.update_with_detections(dets)
        if smoothed.tracker_id is None:
            return tracks
        by_id = {identity: [round(float(v), 2) for v in box]
                 for identity, box in zip(smoothed.tracker_id, smoothed.xyxy)}
        return [{**track, 'bbox': by_id.get(identity, track['bbox'])}
                for track, identity in zip(tracks, trk_id)]


class SupervisionVideoAnnotator:
    """Stateful Supervision annotator with smooth trajectory traces and smart non-overlapping labels."""

    def __init__(self, trace_length=24):
        self.box_annotator = sv.BoxAnnotator(
            color=SUPERVISION_PALETTE,
            thickness=2,
            color_lookup=sv.ColorLookup.CLASS,
        )
        self.small_box_annotator = sv.BoxAnnotator(
            color=SUPERVISION_PALETTE,
            thickness=1,
            color_lookup=sv.ColorLookup.CLASS,
        )
        self.corner_annotator = sv.BoxCornerAnnotator(
            color=SUPERVISION_PALETTE,
            thickness=3,
            corner_length=14,
            color_lookup=sv.ColorLookup.CLASS,
        )
        self.trace_annotator = sv.TraceAnnotator(
            color=SUPERVISION_PALETTE,
            position=sv.Position.BOTTOM_CENTER,
            trace_length=max(6, int(trace_length)),
            thickness=2,
            smooth=True,
            color_lookup=sv.ColorLookup.CLASS,
        )
        self.previous_trace_boxes = {}
        self.compact_categories = set()
        self.cjk_font = resolve_cjk_font_path()
        self.rich_labels = {}
        self.label_annotator = sv.LabelAnnotator(
            color=SUPERVISION_PALETTE,
            color_lookup=sv.ColorLookup.CLASS,
            text_color=sv.Color.WHITE,
            text_scale=0.48,
            text_thickness=1,
            text_padding=6,
            border_radius=4,
            smart_position=True,
        )
        self.id_annotator = sv.LabelAnnotator(
            color=SUPERVISION_PALETTE,
            color_lookup=sv.ColorLookup.CLASS,
            text_color=sv.Color.WHITE,
            text_scale=0.42,
            text_thickness=1,
            text_padding=2,
            border_radius=2,
            smart_position=True,
        )

    def reset(self):
        self.previous_trace_boxes.clear()
        self.compact_categories.clear()
        self.trace_annotator.trace = sv.annotators.utils.Trace(
            max_size=self.trace_annotator.trace.max_size,
            anchor=sv.Position.BOTTOM_CENTER,
        ) if hasattr(sv.annotators, "utils") and hasattr(sv.annotators.utils, "Trace") else sv.TraceAnnotator(
            color=SUPERVISION_PALETTE,
            position=sv.Position.BOTTOM_CENTER,
            trace_length=24,
            thickness=2,
            smooth=True,
            color_lookup=sv.ColorLookup.CLASS,
        ).trace

    def annotate_pil(self, pil_image, items, show_traces=None):
        """Render items ([{bbox, track_id, label, status}]) onto a PIL RGB image using Supervision."""
        bgr = cv2.cvtColor(np.asarray(pil_image.convert("RGB"), dtype=np.uint8), cv2.COLOR_RGB2BGR)
        annotated_bgr = self.annotate_bgr(bgr, items, show_traces=show_traces)
        return Image.fromarray(cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB))

    def annotate_bgr(self, frame_bgr, items, show_traces=None):
        draw_traces = show_traces is True
        compact_preview_labels = show_traces is not False
        canvas = frame_bgr.copy()
        if not items:
            if compact_preview_labels:
                self.reset()
            return canvas

        xyxy = np.asarray([it["bbox"] for it in items], dtype=np.float32).reshape(-1, 4)
        conf = np.asarray([float(it.get("score", 0.9)) for it in items], dtype=np.float32)
        trk_ids = np.asarray(
            [parse_numeric_tracker_id(it.get("track_id", i + 1), i + 1) for i, it in enumerate(items)],
            dtype=int,
        )
        cls_ids = np.asarray(
            [4 + identity % len(TRACK_COLORS) if item.get('status') == 'track'
             else STATUS_INDEX.get(str(item.get('status', 'unknown')), 1)
             for item, identity in zip(items, trk_ids)],
            dtype=int,
        )
        dets = sv.Detections(xyxy=xyxy, confidence=conf, class_id=cls_ids, tracker_id=trk_ids)

        if draw_traces:
            current = dict(zip(trk_ids.tolist(), xyxy))
            continuous = []
            for identity, box in current.items():
                previous = self.previous_trace_boxes.get(identity)
                if previous is None:
                    continue
                # TraceAnnotator follows the bottom center. Scale horizontal
                # and vertical motion separately so a tall, narrow box cannot
                # drag its history sideways onto a neighboring person.
                dx = ((box[0] + box[2]) - (previous[0] + previous[2])) / 2
                dy = box[3] - previous[3]
                width, height = np.maximum(box[2:] - box[:2], previous[2:] - previous[:2])
                if (dx / max(8, .75 * width)) ** 2 + (dy / max(8, .55 * height)) ** 2 <= 1:
                    continuous.append(identity)
            trace = self.trace_annotator.trace
            keep = np.isin(trace.tracker_id, continuous)
            trace.frame_id = trace.frame_id[keep]
            trace.xy = trace.xy[keep]
            trace.tracker_id = trace.tracker_id[keep]
            self.previous_trace_boxes = current
            try:
                canvas = self.trace_annotator.annotate(scene=canvas, detections=dets)
            except Exception:
                pass
        sizes = xyxy[:, 2:] - xyxy[:, :2]
        tiny = np.min(sizes, axis=1) < 16
        canvas = self.small_box_annotator.annotate(scene=canvas, detections=dets[tiny])
        canvas = self.box_annotator.annotate(scene=canvas, detections=dets[~tiny])

        # Thick corners and banners can cover the object in small boxes.
        large = (sizes[:, 0] >= 52) & (sizes[:, 1] >= 44)
        canvas = self.corner_annotator.annotate(scene=canvas, detections=dets[large])
        large_indices = [i for i in np.flatnonzero(large) if items[i].get("display_label")]
        if compact_preview_labels:
            counts = Counter(item.get('label') for item in items if item.get('status') == 'track')
            self.compact_categories.update(label for label, count in counts.items() if label and count >= 8)
            compact = [i for i in large_indices if items[i].get('status') == 'track'
                       and items[i].get('label') in self.compact_categories]
            if compact:
                canvas = self.id_annotator.annotate(scene=canvas, detections=dets[compact],
                    labels=[f"#{items[i].get('track_id', trk_ids[i])}" for i in compact])
                compact_set = set(compact)
                large_indices = [i for i in large_indices if i not in compact_set]
        if large_indices:
            sub_dets = dets[large_indices]
            label_ann = self.label_annotator
            if self.cjk_font and hasattr(sv, "RichLabelAnnotator"):
                size = max(13, min(18, frame_bgr.shape[1] // 72))
                if size not in self.rich_labels:
                    self.rich_labels[size] = sv.RichLabelAnnotator(
                        color=SUPERVISION_PALETTE,
                        color_lookup=sv.ColorLookup.CLASS,
                        text_color=sv.Color.WHITE,
                        font_path=self.cjk_font,
                        font_size=size,
                        text_padding=6,
                        border_radius=5,
                        smart_position=True,
                    )
                label_ann = self.rich_labels[size]
            has_cjk = label_ann is not self.label_annotator
            labels = [sanitize_label_for_font(items[i]["display_label"], has_cjk) for i in large_indices]
            canvas = label_ann.annotate(scene=canvas, detections=sub_dets, labels=labels)
        return canvas


def sliced_person_detections(image_pil, yolo_detector, conf=0.12):
    """Use `supervision.InferenceSlicer` (`NON_MAX_MERGE` + `IOS`) for small/distant video workers."""
    width, height = image_pil.size
    slice_side = 640 if max(width, height) >= 960 else min(640, max(320, min(width, height)))
    full_preds = [d for d in yolo_detector.predict(image_pil, conf=conf) if d.get("label") == "person"]
    if max(image_pil.size) <= slice_side:
        return full_preds

    rgb = np.asarray(image_pil.convert("RGB"), dtype=np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    def callback(tile_bgr: np.ndarray) -> sv.Detections:
        tile_pil = Image.fromarray(cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2RGB))
        preds = [d for d in yolo_detector.predict(tile_pil, conf=conf) if d.get("label") == "person"]
        if not preds:
            return sv.Detections.empty()
        xyxy = np.asarray([d["bbox"] for d in preds], dtype=np.float32).reshape(-1, 4)
        scores = np.asarray([float(d.get("score", conf)) for d in preds], dtype=np.float32)
        cls_id = np.zeros(len(preds), dtype=int)
        return sv.Detections(xyxy=xyxy, confidence=scores, class_id=cls_id)

    slicer = sv.InferenceSlicer(
        callback=callback,
        slice_wh=(slice_side, slice_side),
        overlap_wh=(int(slice_side * 0.25), int(slice_side * 0.25)),
        overlap_filter=sv.OverlapFilter.NON_MAX_MERGE,
        iou_threshold=0.5,
        overlap_metric=sv.OverlapMetric.IOS,
        thread_workers=1,
    )
    merged = slicer(bgr)
    # A slice edge can cut off the side of a person already detected in the
    # full frame. A narrow, vertically aligned fragment should not get an ID.
    full_boxes = [d["bbox"] for d in full_preds if d.get("score", conf) >= .3]
    combined = [
        (box, score) for box, score in zip(merged.xyxy.tolist(), merged.confidence.tolist())
        if not any(
            area(box) < .65 * area(full)
            and intersection(box, full) >= .85 * area(box)
            and max(abs(box[1] - full[1]), abs(box[3] - full[3])) <= .15 * (full[3] - full[1])
            for full in full_boxes
        )
    ]
    # Recheck the strongest small, tile-only candidates with a closer view.
    # Use the same detector and require it to locate the same object.
    checks = 0
    verified = []
    for box, score in sorted(combined, key=lambda item: item[1], reverse=True):
        x1, y1, x2, y2 = box
        if (checks < 4 and score < .45 and max(x2 - x1, y2 - y1) <= 128
                and not any(calculate_iou(box, d["bbox"]) >= .35 for d in full_preds)):
            checks += 1
            crop_width, crop_height = min(320, width), min(320, height)
            left = int(np.clip((x1 + x2 - crop_width) / 2, 0, width - crop_width))
            top = int(np.clip((y1 + y2 - crop_height) / 2, 0, height - crop_height))
            crop = image_pil.crop((left, top, left + crop_width, top + crop_height))
            local_box = [x1 - left, y1 - top, x2 - left, y2 - top]
            if not any(d["label"] == "person" and calculate_iou(local_box, d["bbox"]) >= .35
                       for d in yolo_detector.predict(crop, conf=conf)):
                continue
        verified.append((box, score))
    verified.extend((d["bbox"], d.get("score", conf)) for d in full_preds)
    if not verified:
        return []
    boxes, scores = zip(*verified)
    detections = sv.Detections(
        xyxy=np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
        confidence=np.asarray(scores, dtype=np.float32),
        class_id=np.zeros(len(boxes), dtype=int),
    ).with_nmm(threshold=0.5, class_agnostic=True)
    return [
        {"label": "person", "bbox": [float(v) for v in box], "score": float(sc)}
        for box, sc in zip(detections.xyxy.tolist(), detections.confidence.tolist())
    ]


class H264PreviewWriter:
    """Browser-compatible H.264 MP4 with playback metadata at the start."""

    def __init__(self, output_path, fps=12.0, max_side=1280):
        self.output_path = Path(output_path)
        self.fps = float(fps)
        self.max_side = int(max_side)
        self._container = None
        self._stream = None
        self._last_packet = None
        self._size = None
        self.frames_written = 0
        self.duration_seconds = 0.
        self.time_base = Fraction(1, 90_000)

    def _init_size(self, w, h):
        import av

        scale = min(1.0, self.max_side / max(w, h, 1))
        # yuv420p requires even width & height
        ew = max(16, int(round(w * scale)) & ~1)
        eh = max(16, int(round(h * scale)) & ~1)
        self._size = (ew, eh)
        container = av.open(str(self.output_path), mode="w", options={"movflags": "+faststart"})
        try:
            rate = Fraction(self.fps).limit_denominator(100_000)
            stream = container.add_stream("libx264", rate=rate)
            stream.width = ew
            stream.height = eh
            stream.pix_fmt = "yuv420p"
            stream.codec_context.time_base = self.time_base
            stream.options = {"crf": "23", "preset": "veryfast", "bf": "0"}
        except Exception:
            container.close()
            raise
        self._container, self._stream = container, stream

    def write_bgr(self, frame_bgr, timestamp=None):
        if frame_bgr is None:
            return
        h, w = frame_bgr.shape[:2]
        if self._size is None:
            self._init_size(w, h)
        ew, eh = self._size
        if (w, h) != (ew, eh):
            frame_bgr = cv2.resize(frame_bgr, (ew, eh), interpolation=cv2.INTER_AREA)

        import av
        av_frame = av.VideoFrame.from_ndarray(frame_bgr, format="bgr24")
        timestamp = self.frames_written / self.fps if timestamp is None else timestamp
        av_frame.pts = round(timestamp / self.time_base)
        av_frame.time_base = self.time_base
        self._mux_before_last(self._stream.encode(av_frame))
        self.frames_written += 1
        self.duration_seconds = timestamp + 1 / self.fps

    def _mux_before_last(self, packets):
        # Keep the last packet until the clip boundary is known. This lets
        # the final frame end at the requested time even on variable-rate input.
        for packet in packets:
            if self._last_packet is not None:
                self._container.mux(self._last_packet)
            self._last_packet = packet

    def prepare_overlay(self, frame_bgr, items):
        height, width = frame_bgr.shape[:2]
        if self._size is None:
            self._init_size(width, height)
        output_width, output_height = self._size
        if self._size != (width, height):
            frame_bgr = cv2.resize(frame_bgr, self._size, interpolation=cv2.INTER_AREA)
            sx, sy = output_width / width, output_height / height
            items = [{**item, 'bbox': [item['bbox'][0] * sx, item['bbox'][1] * sy,
                                       item['bbox'][2] * sx, item['bbox'][3] * sy]}
                     for item in items]
        return frame_bgr, items

    def write_annotated(self, frame_bgr, items, annotator, timestamp=None):
        frame_bgr, items = self.prepare_overlay(frame_bgr, items)
        self.write_bgr(annotator.annotate_bgr(frame_bgr, items), timestamp)

    def close(self, end_time=None):
        try:
            if self._stream is not None and self._container is not None:
                try:
                    self._mux_before_last(self._stream.encode())
                    packet = self._last_packet
                    if packet is not None:
                        if end_time is not None and end_time > float(packet.pts * packet.time_base):
                            packet.duration = round(end_time / packet.time_base) - packet.pts
                            self.duration_seconds = end_time
                        self._container.mux(packet)
                finally:
                    self._container.close()
        finally:
            self._container = None
            self._stream = None
            self._last_packet = None
