"""Bounded video sampling with geometric tracking and merged observation events."""
import math
from pathlib import Path

import cv2
from scipy.optimize import linear_sum_assignment
import numpy as np
from PIL import Image, ImageDraw
from src.safety_geometry import calculate_iou
from src.postprocess import nms_by_label, label_key


def _appearance(image, box):
    x1, y1, x2, y2 = box
    inset_x, inset_y = .2 * (x2 - x1), .15 * (y2 - y1)
    height, width = image.shape[:2]
    left, right = max(0, int(x1 + inset_x)), min(width, int(x2 - inset_x))
    top, bottom = max(0, int(y1 + inset_y)), min(height, int(y2 - inset_y))
    if right - left < 8 or bottom - top < 8:
        return None
    pixels = image[top:bottom, left:right]
    hist = np.concatenate([cv2.calcHist([pixels], [channel], None, [16], [0, 256])
                           for channel in range(3)]).ravel()
    return np.sqrt(hist / hist.sum())


class Tracker:
    def __init__(self, threshold=.3, max_gap=2, *, smooth=True, edge_gap=None):
        self.threshold, self.max_gap = threshold, max_gap
        self.edge_gap = edge_gap or 0
        self.tracks = {}
        self.next_id = 1
        self.smoother = None
        if smooth:
            try:
                from src.supervision_video import SupervisionBoxSmoother
                self.smoother = SupervisionBoxSmoother(length=4)
            except ImportError:
                pass

    def update(self, objects, step, timestamp, *, motion_boxes=None, image=None):
        objects = nms_by_label([{**o, 'score': o.get('score', 1.)} for o in objects])
        appearances = [_appearance(image, obj['bbox']) if image is not None else None for obj in objects]
        motion_boxes = motion_boxes or {}
        active = [t for t in self.tracks.values() if step - t["last_step"] <= max(self.max_gap, self.edge_gap)]
        scores = np.zeros((len(active), len(objects)))
        edge_scores = np.zeros_like(scores)
        clear_motion = np.zeros(scores.shape, dtype=bool)
        overlap_weight = 1 / (1 + min(scores.shape))
        anchor_threshold = max(.65, self.threshold)
        for i, track in enumerate(active):
            has_flow = track["track_id"] in motion_boxes
            gap = step - track["last_step"]
            tb = motion_boxes.get(track["track_id"], track["bbox"])
            stale_edge = False
            if image is not None and gap >= 3 and not has_flow:
                height, width = image.shape[:2]
                stale_edge = min(tb[0], tb[1], width - tb[2], height - tb[3]) <= 2
            if gap > self.max_gap and not stale_edge:
                continue
            # One missed detection can interrupt optical flow. Use the last
            # measured motion only as a recovery candidate, never to draw a box.
            recovery = None
            if not has_flow and 2 <= gap <= 3 and track.get("velocity") is not None:
                recovery = np.asarray(tb) + gap * np.asarray(track["velocity"])
            tcx, tcy = (tb[0] + tb[2]) * .5, (tb[1] + tb[3]) * .5
            max_dx = max(14., 1.25 * (tb[2] - tb[0]))
            max_dy = max(14., .85 * (tb[3] - tb[1]))
            for j, obj in enumerate(objects):
                roi_track_id = obj.get('_roi_track_id')
                if roi_track_id is not None and roi_track_id != track['track_id']:
                    continue
                if label_key(track["label"]) == label_key(obj["label"]):
                    prior, current = track.get('appearance'), appearances[j]
                    similarity = float(np.dot(prior, current)) if prior is not None and current is not None else None
                    # A different-looking target can enter the same spot
                    # while a track is missing. Geometry alone is insufficient.
                    if gap > 1 and not has_flow and similarity is not None and similarity < .45:
                        continue
                    ob = obj["bbox"]
                    overlap = calculate_iou(tb, ob)
                    if stale_edge:
                        # A clipped person may stand almost still while
                        # successive detector updates miss them. Require both
                        # position and appearance, and prefer any recent match.
                        same_edge = any(
                            max(tb[index], ob[index]) <= 2 if index < 2
                            else min(tb[index], ob[index]) >= boundary - 2
                            for index, boundary in enumerate((0, 0, width, height))
                        )
                        if (roi_track_id is None and gap <= self.edge_gap
                                and similarity is not None and similarity >= .86
                                and (overlap >= .65 or (same_edge and overlap >= .52))):
                            edge_scores[i, j] = overlap
                        continue
                    clear_motion[i, j] = roi_track_id is None and has_flow and overlap >= anchor_threshold
                    if overlap >= self.threshold:
                        scores[i, j] = 1.0 + overlap * overlap_weight
                    else:
                        ocx, ocy = (ob[0] + ob[2]) * .5, (ob[1] + ob[3]) * .5
                        distance = math.hypot((tcx - ocx) / max_dx, (tcy - ocy) / max_dy)
                        if distance <= 1.:
                            scores[i, j] = .5 + .4 * (1. - distance)
                    if similarity is not None and scores[i, j] > 0:
                        # Keep the appearance contribution on the same scale as
                        # box overlap so crowded scenes do not drown out motion.
                        weight = overlap_weight if overlap >= self.threshold else 1.
                        scores[i, j] += .2 * weight * (similarity - .5)
                    elif recovery is not None and similarity is not None:
                        overlap = calculate_iou(recovery, ob)
                        if overlap >= .4 and similarity >= .85:
                            scores[i, j] = .35 + .1 * overlap
                    if roi_track_id is not None:
                        scores[i, j] = min(scores[i, j], .4)
        # A uniquely matched flow box is stronger evidence than an old box
        # left behind by a missing target. Reserve it before weaker matches.
        anchored = clear_motion & (clear_motion.sum(axis=1, keepdims=True) == 1) & (clear_motion.sum(axis=0) == 1)
        reserved_tracks, reserved_objects = np.nonzero(anchored)
        assigned = {int(j): active[i] for i, j in zip(reserved_tracks, reserved_objects)}
        remaining_tracks = np.delete(np.arange(len(active)), reserved_tracks)
        remaining_objects = np.delete(np.arange(len(objects)), reserved_objects)
        left, right = linear_sum_assignment(-scores[np.ix_(remaining_tracks, remaining_objects)])
        for i, j in zip(remaining_tracks[left], remaining_objects[right]):
            if scores[i, j] > 0:
                assigned[int(j)] = active[i]
        # A stale border track may only reclaim a detection left unmatched.
        # Require a unique match in both directions among those leftovers.
        assigned_ids = {track['track_id'] for track in assigned.values()}
        for i, track in enumerate(active):
            if track['track_id'] in assigned_ids:
                edge_scores[i, :] = 0
        for j in assigned:
            edge_scores[:, j] = 0
        viable = edge_scores > 0
        unique = viable & (viable.sum(axis=1, keepdims=True) == 1) & (viable.sum(axis=0) == 1)
        for i, j in zip(*np.nonzero(unique)):
            assigned[int(j)] = active[i]
        result = []
        for j, obj in enumerate(objects):
            track = assigned.get(j)
            if track is None:
                if '_roi_track_id' in obj:
                    continue
                track = {"track_id": self.next_id, "label": obj["label"], "first_seen": timestamp,
                         "observations": 0, "confirmed_observations": 0, "streak": 0, "last_step": -100}
                self.tracks[self.next_id] = track
                self.next_id += 1
            confirmed = obj.get("verification", {}).get("status", "match") == "match"
            adjacent = track["last_step"] == step - 1
            if appearances[j] is not None:
                track["velocity"] = (np.asarray(obj["bbox"]) - track["bbox"]).tolist() if adjacent else None
            track["streak"] = (track["streak"] + 1 if track["last_step"] == step - 1 else 1) if confirmed else 0
            for kind, status in obj.get("ppe_status", {}).items():
                history = track.setdefault("ppe_history", {}).setdefault(kind, {"streak": 0, "events": []})
                if status == "absent":
                    if not adjacent or history["streak"] == 0:
                        history["first_pending"] = timestamp
                        history["streak"] = 0
                    history["streak"] += 1
                    if history["streak"] == 3:
                        history["events"].append({"first_observed": history["first_pending"], "confirmed_at": timestamp, "last_observed": timestamp})
                    elif history["streak"] > 3:
                        history["events"][-1]["last_observed"] = timestamp
                else:
                    history["streak"] = 0
            track.update(bbox=list(obj["bbox"]), last_step=step, last_seen=timestamp,
                         observations=track["observations"] + 1,
                         confirmed_observations=track["confirmed_observations"] + int(confirmed))
            if appearances[j] is not None:
                track['appearance'] = appearances[j]
            track["persistent"] = track.get("persistent", False) or track["streak"] >= 3
            result.append({**obj, "track_id": track["track_id"], "persistent": track["persistent"]})
        if self.smoother is not None and result:
            result = self.smoother.smooth_tracks(result)
            for item in result:
                if item["track_id"] in self.tracks:
                    self.tracks[item["track_id"]]["bbox"] = list(item["bbox"])
        return result


def analyze_video(api, path, scene, query, directory, interval=2, max_samples=30, small_objects=False):
    interval, max_samples = float(interval), int(max_samples)
    if not math.isfinite(interval) or not 1 <= interval <= 60 or not 1 <= max_samples <= 60:
        raise ValueError("抽帧间隔为 1～60 秒，最多分析 1～60 帧。")
    if scene not in ("general", "construction") or (scene == "general" and not query.strip()):
        raise ValueError("请选择场景并填写完整目标指令。")
    if not path or Path(path).stat().st_size > 200 * 1024**2:
        raise ValueError("请选择不超过 200 MB 的视频。")
    capture = cv2.VideoCapture(str(path))
    tracker, frames, pictures = Tracker(), [], {}
    try:
        fps, total = capture.get(cv2.CAP_PROP_FPS), capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if not capture.isOpened() or not math.isfinite(fps) or fps <= 0 or not math.isfinite(total) or total <= 0:
            raise ValueError("无法读取视频帧率或长度，请使用可解码的 MP4/AVI 视频。")
        width, height = capture.get(cv2.CAP_PROP_FRAME_WIDTH), capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if width * height > 25_000_000:
            raise ValueError("视频画面超过 2500 万像素。")
        stride = max(1, round(fps * interval))
        indexes = range(0, int(total), stride)
        for step, frame_index in enumerate(indexes):
            if step >= max_samples:
                break
            timestamp = frame_index / fps
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = capture.read()
            if not ok:
                frames.append({"step": step, "time_seconds": timestamp, "error": "帧解码失败"})
                continue
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if not small_objects:
                image.thumbnail((1280, 1280))
            image_path = Path(directory) / "frame_input.png"
            image.save(image_path)
            try:
                result = api.run(scene, str(image_path), query if scene == "general" else "", state={},
                                 **({'small_objects': True} if small_objects else {}))
                candidates = result.details.get("objects", result.details.get("detections", []))
                candidates = [r for r in candidates if r.get("verification", {}).get("status", "match") != "no_match"]
                persons = (result.details.get("spatial_report") or {}).get("person_results", [])
                candidates = [dict(r) for r in candidates]
                for obj in candidates:
                    if obj["label"] == "person":
                        matching = [p for p in persons if calculate_iou(p["person_bbox"], obj["bbox"]) >= .99]
                        obj["ppe_status"] = {kind: matching[0].get(kind + "_status", "unknown") if matching else "unknown" for kind in ("helmet", "vest")}
                tracked = tracker.update(candidates, step, timestamp)
                canvas = image.copy()
                draw = ImageDraw.Draw(canvas)
                for obj in tracked:
                    color = "lime" if obj.get("verification", {}).get("status", "match") == "match" else "orange"
                    draw.rectangle(obj["bbox"], outline=color, width=3)
                    draw.text((obj["bbox"][0], obj["bbox"][1]), f"T{obj['track_id']} {obj['label']}", fill=color, stroke_width=1, stroke_fill="black")
                filename = f"frame_{step:03d}.png"
                pictures[filename] = canvas
                frames.append({"step": step, "time_seconds": timestamp, "image": filename,
                               "objects": tracked, "result": result.report(), "analysis_size": list(image.size)})
            except Exception as error:
                frames.append({"step": step, "time_seconds": timestamp, "error": str(error)})
                # Stop GPU allocation attempts after an OOM instead of repeating failures.
                if isinstance(error, MemoryError) or "out of memory" in str(error).lower():
                    break
        if not frames:
            raise ValueError("没有可分析的视频帧。")
        return {"schema_version": 1, "scene": scene, "query": query, "duration_seconds": total / fps,
                "sampling_interval_seconds": stride / fps, "sample_limit": max_samples,
                "truncated": len(frames) < len(indexes), "frames": frames,
                "events": list(tracker.tracks.values()),
                "ppe_events": [{"track_id": t["track_id"], "equipment": kind, **event}
                               for t in tracker.tracks.values() for kind, history in t.get("ppe_history", {}).items() for event in history["events"]],
                "note": "事件按几何轨迹合并；连续三次采样匹配标记 persistent，不代表安全合规。快速移动、遮挡和镜头切换可能换号；未采样时段未检查。"}, pictures
    finally:
        capture.release()
