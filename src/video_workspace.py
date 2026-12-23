"""Bounded video jobs: two-rate inference, reviewable evidence and explicit persistence."""
import copy
import hashlib
import json
import math
import shutil
import tempfile
import threading
import time
import zipfile
from pathlib import Path
from uuid import uuid4
import cv2
import numpy as np
from PIL import Image, ImageDraw
from src.execution_context import MODEL_LOCK, OUTPUT_ROOT, VIDEO_FAST_DETECT
from src.image_workspace import now
from src.postprocess import calculate_iou, label_key
from src.query_plan import QueryError, basic_plan, validate_plan
from src.run_manifest import run_manifest
from src.site_profiles import DEFAULT_PROFILE, validate_profile
from src.video_tracking import PersonTracker, TemporalEvidence, associate
from src.workspace_store import encoded, identifier, STORE_LOCK

TEXT = {'unknown': '待复核', 'satisfied': '符合', 'not_satisfied': '不符合'}


PREVIEW_MEMORY_LIMIT = 64 * 1024**2
PREVIEW_BUFFER_LIMIT = 256 * 1024**2


def _unfiltered_person_query(query, parsed_plan):
    try:
        plan = basic_plan(query) if parsed_plan is None else validate_plan(parsed_plan)
    except QueryError:
        return False
    return (plan.action == 'detect' and plan.targets in (['person'], ['people'])
            and not (plan.attributes or plan.position or plan.relation or plan.relations))


def frame_targets(frame):
    return frame.get('objects', frame.get('persons', []))


def _file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024**2), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _hard_cut(previous, current):
    difference = float(cv2.absdiff(previous, current).mean()) / 255
    if difference > .35:
        return True
    if difference <= .17:
        return False
    # Require a change in the color distribution as well as pixel positions
    # so pans and moving workers are less likely to restart the tracker.
    distributions = []
    for frame in (previous, current):
        blue, green, red = cv2.split(frame // 64)
        counts = np.bincount((blue + 4 * green + 16 * red).ravel(), minlength=64)
        distributions.append(np.sqrt(counts / counts.sum()))
    return np.linalg.norm(distributions[0] - distributions[1]) > .24 * np.sqrt(2)


class VideoWorkspace:
    def __init__(self, root=None, api=None, detector=None, tracker_factory=None):
        self.root = Path(root or Path(__file__).resolve().parents[1]/'.runtime/video_workbench')
        self.root.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix='openvision-video-')
        self.directory = Path(self.temp.name)
        self.api, self.detector = api, detector
        self.tracker_factory = tracker_factory or PersonTracker
        self.record = None
        self.stop = threading.Event()
        self.guard = threading.RLock()
        self.worker = None

    def __deepcopy__(self, memo):
        return VideoWorkspace(self.root)

    @property
    def active(self):
        return self.worker is not None and self.worker.is_alive()

    def cancel(self):
        self.stop.set()

    def close(self):
        self.cancel()
        if not self.active:
            self.temp.cleanup()

    def start(self, path, profile=None, tracking_fps=5, evidence_fps=1, max_seconds=120, small_objects=False,
              scene='construction', query=''):
        with self.guard:
            if self.active:
                raise ValueError('已有视频正在处理，请等待或停止。')
            profile = validate_profile(profile or DEFAULT_PROFILE)
            if scene not in ('general', 'construction', 'traffic') or (scene == 'general' and not query.strip()):
                raise ValueError('请选择识别用途；通用视频需要填写查找目标。')
            if type(small_objects) is not bool:
                raise ValueError('小目标增强开关应为布尔值。')
            values = [float(tracking_fps), float(evidence_fps), float(max_seconds)]
            if not all(math.isfinite(v) for v in values) or not 1 <= values[0] <= 10 or not .2 <= values[1] <= 2 or values[1] > values[0] or not 1 <= values[2] <= 300:
                raise ValueError('跟踪 1～10 帧/秒，检查 0.2～2 次/秒且不高于跟踪，时长 1～300 秒。')
            path = Path(path)
            if not path.is_file() or path.stat().st_size > 200*1024**2:
                raise ValueError('视频必须存在且不超过 200 MB。')
            identity = uuid4().hex
            jobdir = self.directory/identity
            jobdir.mkdir()
            source = jobdir/('source'+path.suffix)
            shutil.copyfile(path, source)
            self.stop.clear()
            self.record = {'schema_version': 1, 'id': identity, 'created_at': now(), 'filename': path.name,
                'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(), 'profile': profile,
                'scene': scene, 'query': query.strip(),
                'status': 'queued', 'error': None, 'frames': [], 'events': [], 'reviews': [],
                'settings': {'tracking_fps': values[0], 'evidence_fps': values[1], 'max_seconds': values[2],
                             'small_objects': small_objects,
                             'enter_seconds': 2., 'clear_seconds': 1., 'minimum_observations': 3,
                             'evidence_ttl_seconds': max(2., 1.5/values[1])},
                'progress': 0., 'processed_seconds': 0., 'decoded_seconds': 0., 'manifest': {}, 'scene_changes': 0,
                'note': '轨迹编号不代表身份。事件仅覆盖有效观察；工作服款式未支持。项目包含关键帧，不包含原视频。'}
            self.worker = threading.Thread(target=self._run, args=(source, jobdir), daemon=True)
            self.worker.start()
        return identity

    def snapshot(self):
        with self.guard:
            return copy.deepcopy(self.record)

    def _detect(self, image):
        if self.detector:
            return self.detector(image)
        from src.model_providers import get_yolo_detector
        yolo = get_yolo_detector()
        if (self.record or {}).get('settings', {}).get('small_objects', False):
            from src.supervision_video import sliced_person_detections
            return sliced_person_detections(image, yolo, conf=.12)
        # Retain low confidence boxes for association, never for compliance.
        return yolo.predict_construction_people(image, conf=.1)

    def preview_video_path(self):
        r = self.record
        if not r or not r.get('id'):
            return None
        for base in (self.directory / r['id'], self.root / r['id']):
            cand = base / 'preview.mp4'
            if cand.is_file() and cand.stat().st_size > 256:
                return str(cand)
        return None

    def _run(self, source, jobdir):
        started = time.monotonic()
        cap = cv2.VideoCapture(str(source))
        r = self.record
        evidence = None
        preview_writer = None
        preview_end = None
        timeline = None
        waiting_frames = []
        waiting_spool = None
        calls = 0
        fast_token = VIDEO_FAST_DETECT.set(True)
        try:
            r['status'] = 'running'
            fps, count = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
            width, height = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            if not cap.isOpened() or not all(math.isfinite(v) and v > 0 for v in (fps, count, width, height)) or width*height > 25_000_000:
                raise ValueError('无法读取视频或画面超过 2500 万像素。')
            settings = r['settings']
            small_objects = settings['small_objects']
            general = r.get('scene') == 'general'
            traffic = r.get('scene') == 'traffic'
            actual_fps = min(fps, settings['tracking_fps'])
            detection_period = 1 / actual_fps
            evidence_period = 1 / min(actual_fps, settings['evidence_fps'])
            preview_fps = fps
            r['duration_seconds'] = count/fps
            r['actual_tracking_fps'] = actual_fps
            r['covered_limit_seconds'] = min(count/fps, settings['max_seconds'])
            evidence = TemporalEvidence(r['profile']['checks'], ttl=settings['evidence_ttl_seconds'])
            from src.video_analysis import Tracker
            from src.supervision_video import H264PreviewWriter, SupervisionVideoAnnotator, propagate_boxes
            from src.traffic_violation import TrafficVideoViolationTracker
            traffic_tracker = TrafficVideoViolationTracker() if traffic else None
            def new_tracker():
                if general or traffic:
                    return Tracker(threshold=.25, max_gap=4, smooth=False, edge_gap=math.ceil(actual_fps))
                return self.tracker_factory(actual_fps)

            tracker = new_tracker()
            sv_annotator = SupervisionVideoAnnotator(trace_length=max(10, round(preview_fps * 2.2)))
            preview_writer = H264PreviewWriter(jobdir / 'preview.incomplete.mp4', fps=preview_fps,
                                               max_side=1920 if small_objects else 960)
            waiting_bytes = 0

            timeline = (jobdir / 'tracks.jsonl').open('w', encoding='utf8')

            def emit_frame(frame, items, timestamp):
                preview_writer.write_annotated(frame, items, sv_annotator, timestamp)
                height, width = frame.shape[:2]
                boxes = {str(item['track_id']): [round(float(v) / scale, 6)
                         for v, scale in zip(item['bbox'], (width, height, width, height))]
                         for item in items}
                timeline.write(json.dumps([timestamp, boxes], separators=(',', ':')) + '\n')

            anchors = {}

            def flush_waiting(confirmed=(), bridges=()):
                nonlocal waiting_frames, waiting_bytes
                frames, waiting_frames = waiting_frames, []
                waiting_bytes = 0
                if waiting_spool is not None:
                    waiting_spool.seek(0)
                for frame, items, timestamp in frames:
                    if frame is None:
                        frame = np.load(waiting_spool, allow_pickle=False)
                    visible = [item for item in items
                               if not item.get('pending_confirmation') or item['track_id'] in confirmed]
                    present = {item['track_id'] for item in visible}
                    for start, before, end, after in bridges:
                        if after['track_id'] in present or not start < timestamp < end:
                            continue
                        fraction = (timestamp - start) / (end - start)
                        box = [a + (b - a) * fraction for a, b in zip(before['bbox'], after['bbox'])]
                        if not any(label_key(item.get('label', 'person')) == label_key(after.get('label', 'person'))
                                   and calculate_iou(box, item['bbox']) >= .3 for item in visible):
                            # A later inspection must not change an earlier PPE decision.
                            visible.append({**(after if general else before), 'bbox': box})
                    emit_frame(frame, visible, timestamp)
                if waiting_spool is not None:
                    waiting_spool.seek(0)
                    waiting_spool.truncate()

            def write_preview(frame, items, timestamp):
                nonlocal waiting_bytes, waiting_spool
                flow_gap = not anchors.keys() <= {item['track_id'] for item in items}
                if waiting_frames or flow_gap or any(item.get('pending_confirmation') for item in items):
                    frame, items = preview_writer.prepare_overlay(frame, items)
                    if waiting_bytes + frame.nbytes <= PREVIEW_BUFFER_LIMIT:
                        waiting_bytes += frame.nbytes
                        if waiting_bytes > PREVIEW_MEMORY_LIMIT:
                            if waiting_spool is None:
                                waiting_spool = tempfile.TemporaryFile(dir=jobdir)
                            np.save(waiting_spool, frame, allow_pickle=False)
                            frame = None
                        waiting_frames.append((frame, items, timestamp))
                        return
                    flush_waiting()
                visible = [item for item in items if not item.get('pending_confirmation')]
                emit_frame(frame, visible, timestamp)

            def confirm_positions(frame, items, timestamp):
                nonlocal anchors
                _, scaled = preview_writer.prepare_overlay(frame, items)
                confirmed = {item['track_id']: item for item in scaled if not item.get('pending_confirmation')}
                bridges = []
                max_gap, min_iou = (1.1, .3) if general else (.6, .55)
                for track_id in anchors.keys() & confirmed.keys():
                    start, before = anchors[track_id]
                    after = confirmed[track_id]
                    if timestamp - start <= max_gap and calculate_iou(before['bbox'], after['bbox']) >= min_iou:
                        bridges.append((start, before, timestamp, after))
                flush_waiting(confirmed, bridges)
                anchors = {track_id: (timestamp, item) for track_id, item in confirmed.items()}

            latest_sv_items = []
            previous_gray = None
            missed_gray = None
            missed_items = []

            def advance_boxes(gray):
                nonlocal previous_gray, missed_gray, missed_items
                moved = propagate_boxes(previous_gray, gray, latest_sv_items)
                # Retry a dropped flow track from the last frame where it was
                # visible. One bad intermediate frame need not erase the box
                # until inference runs again.
                if missed_items:
                    moved.extend(propagate_boxes(missed_gray, gray, missed_items))
                moved_ids = {item['track_id'] for item in moved}
                missed_items = [item for item in latest_sv_items if item['track_id'] not in moved_ids]
                missed_gray, previous_gray = previous_gray, gray
                return moved

            epoch, previous, next_check = 1, None, 0.
            next_detection = 0
            stored_bytes = 0
            if self.api is None:
                from src.recognition_api import RecognitionAPI
                self.api = RecognitionAPI()
            r['manifest'] = run_manifest()
            r['manifest'].update(threshold=r['profile']['threshold'], text_threshold=r['profile']['text_threshold'],
                                 tracker='Supervision+IoU' if general else 'Supervision+ByteTrack',
                                 note='阈值为本任务配置快照；源代码摘要用于区分版本。')
            first_pts = None
            timestamp = -1 / fps
            limit = r['covered_limit_seconds']
            for _ in range(int(count)):
                if self.stop.is_set():
                    break
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f'视频在约 {timestamp + 1 / fps:.2f} 秒解码失败；已完成结果仍可保存。')
                pts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if first_pts is None:
                    first_pts = pts if math.isfinite(pts) else 0.
                relative = round(pts - first_pts, 9)
                previous_timestamp = timestamp
                timestamp = relative if math.isfinite(relative) and relative > timestamp else timestamp + 1 / fps
                if timestamp + 1e-6 >= settings['max_seconds']:
                    preview_end = float(settings['max_seconds'])
                    r['truncated_at_seconds'] = preview_end
                    break
                r['decoded_seconds'] = timestamp + 1 / fps
                progress = min(1., r['decoded_seconds'] / limit)
                work_bgr = frame
                if not small_objects and max(frame.shape[:2]) > 1280:
                    scale = 1280 / max(frame.shape[:2])
                    size = (max(1, round(frame.shape[1] * scale)), max(1, round(frame.shape[0] * scale)))
                    work_bgr = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                gray = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY)
                small = cv2.resize(work_bgr, (32, 32), interpolation=cv2.INTER_AREA)
                hard_cut = previous is not None and _hard_cut(previous, small)
                time_gap = previous is not None and timestamp - previous_timestamp > max(1., 3 / fps)
                if hard_cut or time_gap:
                    flush_waiting()
                    evidence.reset('scene_change' if hard_cut else 'evidence_expired')
                    tracker = new_tracker()
                    sv_annotator.reset()
                    anchors.clear()
                    latest_sv_items = []
                    missed_items = []
                    previous_gray = missed_gray = None
                    next_detection = timestamp
                    next_check = timestamp
                    epoch += 1
                    r['scene_changes'] += int(hard_cut)
                previous = small
                if timestamp + .5 / fps + 1e-6 < next_detection:
                    latest_sv_items = advance_boxes(gray)
                    write_preview(work_bgr, latest_sv_items, timestamp)
                    with self.guard:
                        r['processed_seconds'] = timestamp
                        r['progress'] = progress
                    continue
                next_detection = max(next_detection + detection_period, timestamp + detection_period - .5 / fps)
                is_evidence_step = timestamp + .5 / fps + 1e-6 >= next_check
                if is_evidence_step:
                    next_check = max(next_check + evidence_period, timestamp + evidence_period - .5 / fps)
                image = Image.fromarray(cv2.cvtColor(work_bgr, cv2.COLOR_BGR2RGB))
                if general or traffic:
                    propagated = advance_boxes(gray)
                    motion_boxes = {
                        int(item['track_id'].split(':')[1]): item['bbox']
                        for item in propagated
                    }
                    missed_items = []
                    if traffic:
                        delta_bytes, latest_sv_items = self._traffic_frame(
                            image, jobdir, tracker, traffic_tracker, calls, timestamp, epoch, sv_annotator,
                            motion_boxes=motion_boxes, save_evidence=is_evidence_step,
                        )
                    else:
                        delta_bytes, latest_sv_items = self._general_frame(
                            image, jobdir, tracker, calls, timestamp, epoch, sv_annotator,
                            motion_boxes=motion_boxes, save_evidence=is_evidence_step,
                        )
                    stored_bytes += delta_bytes
                    confirm_positions(work_bgr, latest_sv_items, timestamp)
                    detected_ids = {item['track_id'] for item in latest_sv_items}
                    missed = [
                        {**item, 'pending_confirmation': True}
                        for item in propagated
                        if not item['pending_confirmation'] and item['track_id'] not in detected_ids
                        and not any(label_key(item['label']) == label_key(other['label'])
                                    and calculate_iou(item['bbox'], other['bbox']) >= .3
                                    for other in latest_sv_items)
                    ]
                    latest_sv_items.extend(missed)
                    write_preview(work_bgr, latest_sv_items, timestamp)
                    calls += 1
                    if stored_bytes > 400*1024**2:
                        raise ValueError('关键帧已达 400 MB 限制，请缩短视频或降低检查频率。')
                    with self.guard:
                        r['processed_seconds'] = timestamp
                        r['progress'] = progress
                    continue
                previous_gray = gray
                missed_items = []
                with MODEL_LOCK:
                    if self.stop.is_set():
                        break
                    tracked = tracker.update(self._detect(image))
                    calls += 1
                if self.stop.is_set():
                    break
                for track in tracked:
                    track['track_id'] = f'{epoch}:{track["local_id"]}'
                evidence.expire(timestamp)
                if is_evidence_step:
                    evidence.mark_unobserved({track['track_id'] for track in tracked})
                    filename = f'frame_{len(r["frames"]):05d}.png'
                    source = self._frame_source(image, jobdir)
                    profile = r['profile']
                    token = OUTPUT_ROOT.set(str(jobdir/'intermediate'))
                    try:
                        result = self.api.run('construction', source, state={},
                            threshold=profile['threshold'], text_threshold=profile['text_threshold'], use_ppe=profile['use_ppe'],
                            **({'small_objects': True} if r['settings'].get('small_objects', False) else {}))
                    finally:
                        OUTPUT_ROOT.reset(token)
                    persons = (result.details.get('spatial_report') or {}).get('person_results', [])
                    matches = associate(tracked, persons)
                    rows = []
                    for i, track in enumerate(tracked):
                        person = matches.get(i, {})
                        observed_box = track.get('detection_bbox', track['bbox'])
                        reliable = track['score'] >= .3 and observed_box[3] - observed_box[1] >= 64
                        for kind in profile['checks']:
                            status = person.get(kind+'_status', 'unknown') if reliable and kind != 'workwear' else 'unknown'
                            evidence.observe(track['track_id'], kind, status, timestamp, filename)
                        rows.append({**track, 'decision': evidence.decision(track['track_id']),
                                     'evidence': copy.deepcopy(person), 'association_reliable': bool(person) and reliable})
                    latest_sv_items = [
                        {
                            'bbox': row['bbox'],
                            'track_id': row['track_id'],
                            'score': row.get('score', .85),
                            'status': row['decision']['status'],
                            'display_label': f"#{row['track_id']} {TEXT.get(row['decision']['status'], '')}",
                        }
                        for row in rows
                    ]
                    canvas = sv_annotator.annotate_pil(image, latest_sv_items, show_traces=False)
                    canvas.save(jobdir/filename)
                    original = filename.replace('frame_', 'original_')
                    image.save(jobdir/original)
                    stored_bytes += (jobdir/filename).stat().st_size + (jobdir/original).stat().st_size
                    if stored_bytes > 400*1024**2:
                        raise ValueError('关键帧已达 400 MB 限制，请缩短视频或降低检查频率。')
                    with self.guard:
                        r['frames'].append({'time': timestamp, 'image': filename, 'original': original,
                            'persons': rows, 'raw_result': result.report()})
                        r['events'] = copy.deepcopy(evidence.events)
                else:
                    latest_sv_items = [
                        {
                            'bbox': tr['bbox'],
                            'track_id': tr['track_id'],
                            'score': tr.get('score', .85),
                            'status': evidence.decision(tr['track_id'])['status'],
                            'display_label': f"#{tr['track_id']} {TEXT.get(evidence.decision(tr['track_id'])['status'], '')}",
                        }
                        for tr in tracked
                    ]
                if preview_writer is not None:
                    confirm_positions(work_bgr, latest_sv_items, timestamp)
                    emit_frame(work_bgr, latest_sv_items, timestamp)
                with self.guard:
                    r['processed_seconds'] = timestamp
                    r['progress'] = progress
            flush_waiting()
            r['status'] = 'cancelled' if self.stop.is_set() else 'success'
            if r['status'] == 'success':
                r['progress'] = 1.
        except Exception as error:
            r.update(status='failed', error=f'{type(error).__name__}: {error}')
        finally:
            if preview_writer is not None:
                try:
                    try:
                        if waiting_frames:
                            flush_waiting()
                    finally:
                        preview_writer.close(end_time=preview_end)
                    if preview_writer.frames_written:
                        if preview_end is not None:
                            r['decoded_seconds'] = min(r['decoded_seconds'], preview_end)
                        preview_writer.output_path.replace(jobdir / 'preview.mp4')
                        r['preview_seconds'] = preview_writer.duration_seconds
                        r['duration_seconds'] = max(r['duration_seconds'], r['preview_seconds'])
                except Exception as error:
                    if r['status'] != 'failed':
                        r.update(status='failed', error=f'标注视频保存失败：{error}')
                finally:
                    preview_writer.output_path.unlink(missing_ok=True)
            if timeline is not None:
                timeline.close()
            if waiting_spool is not None:
                waiting_spool.close()
            cap.release()
            if evidence:
                evidence.reset('task_ended')
                saved_frames = {f['image'] for f in r['frames']}
                last_saved_time = r['frames'][-1]['time'] if r['frames'] else -1
                events = copy.deepcopy(evidence.events)
                for event in events:
                    event['keyframes'] = [n for n in event['keyframes'] if n in saved_frames]
                    event['last_observed'] = min(event['last_observed'], last_saved_time)
                r['events'] = [e for e in events if e['keyframes'] and e['confirmed_at'] <= last_saved_time]
            r['elapsed_seconds'] = time.monotonic()-started
            r['tracking_calls'] = calls
            r['processing_fps'] = calls/max(r['elapsed_seconds'], .001)
            import sys
            torch = sys.modules.get('torch')
            r['process_cuda_peak_allocated_mb'] = (torch.cuda.max_memory_allocated()/1024**2
                if torch and torch.cuda.is_available() else None)
            VIDEO_FAST_DETECT.reset(fast_token)
            # No credentials, model weights or intermediate inference directories enter exports.

    def _frame_source(self, image, jobdir):
        if getattr(self.api, 'accepts_image_frames', False):
            return image
        path = jobdir/'input.png'
        image.save(path)
        return str(path)

    def _general_frame(self, image, jobdir, tracker, step, timestamp, epoch, sv_annotator=None,
                       *, motion_boxes=None, save_evidence=True):
        r = self.record
        source = self._frame_source(image, jobdir)
        profile = r['profile']
        token = OUTPUT_ROOT.set(str(jobdir/'intermediate'))
        try:
            result = self.api.run('general', source, query=r['query'], state={},
                threshold=profile['threshold'], text_threshold=profile['text_threshold'],
                small_objects=r['settings']['small_objects'])
        finally:
            OUTPUT_ROOT.reset(token)
        candidates = result.details.get('objects', result.details.get('detections', []))
        candidates = [o for o in candidates if o.get('verification', {}).get('status', 'match') != 'no_match']
        if r['settings']['small_objects'] and _unfiltered_person_query(r['query'], result.details.get('plan')):
            candidates.extend(self._recover_small_people(image, tracker, step, candidates, motion_boxes or {}))
        objects = tracker.update(candidates, step, timestamp, motion_boxes=motion_boxes,
                                 image=np.asarray(image))
        sv_items = []
        for item in objects:
            track = tracker.tracks[item['track_id']]
            track['last_local_recovery'] = item.pop('_roi_track_id', None) is not None
            item['track_id'] = f'{epoch}:{item["track_id"]}'
            # Weak proposals need consecutive detections before they appear
            # in the video. A miss must break the initial confirmation streak.
            score = item.get('score')
            weak = score is not None and score < min(.9, profile['threshold'] + .08)
            track['video_confirmed'] = track.get('video_confirmed', False) or not weak or track['streak'] >= 2
            pending = not track['video_confirmed']
            item['pending_confirmation'] = pending
            st = 'unknown' if item.get('verification', {}).get('status') == 'unknown' else 'track'
            sv_items.append({
                'bbox': item['bbox'],
                'track_id': item['track_id'],
                'label': item['label'],
                'score': item.get('score', .85),
                'pending_confirmation': pending,
                'status': st,
                'display_label': f"#{item['track_id']} {item['label']}",
            })
        if not save_evidence:
            return 0, sv_items
        if sv_annotator is not None:
            visible = [item for item in sv_items if not item['pending_confirmation']]
            canvas = sv_annotator.annotate_pil(image, visible, show_traces=False)
        else:
            canvas = image.copy()
            draw = ImageDraw.Draw(canvas)
            for item in objects:
                color = 'orange' if item.get('verification', {}).get('status') == 'unknown' else 'lime'
                draw.rectangle(item['bbox'], outline=color, width=2)
                draw.text(item['bbox'][:2], f"T{item['track_id']} {item['label']}", fill=color,
                          stroke_width=1, stroke_fill='black')
        filename = f'frame_{len(r["frames"]):05d}.png'
        original = filename.replace('frame_', 'original_')
        canvas.save(jobdir/filename)
        image.save(jobdir/original)
        with self.guard:
            r['frames'].append(dict(time=timestamp, image=filename, original=original,
                                    persons=[], objects=objects, raw_result=result.report()))
        return (jobdir/filename).stat().st_size + (jobdir/original).stat().st_size, sv_items

    def _traffic_frame(self, image, jobdir, tracker, traffic_tracker, step, timestamp, epoch,
                       sv_annotator=None, *, motion_boxes=None, save_evidence=True):
        r = self.record
        source = self._frame_source(image, jobdir)
        profile = r['profile']
        token = OUTPUT_ROOT.set(str(jobdir/'intermediate'))
        try:
            result = self.api.run('traffic', source, query='', state={},
                threshold=profile['threshold'], text_threshold=profile['text_threshold'],
                small_objects=r['settings']['small_objects'])
        finally:
            OUTPUT_ROOT.reset(token)
        tr = result.details.get('traffic_report') or {}
        raw_vehicles = tr.get('vehicle_results') or []
        candidates = [
            {
                'label': v['label'],
                'label_zh': v.get('label_zh', v['label']),
                'bbox': list(v['bbox']),
                'score': v.get('score', 0.8),
                'motion_token': v.get('motion_token', '<STATE_UNCERTAIN>'),
                'motion_label_zh': v.get('motion_label_zh', '动静待复核'),
                'status': v.get('status', 'compliant'),
                'violations': list(v.get('violations') or []),
                'violation_reasons': list(v.get('violation_reasons') or []),
                'reason_summary': v.get('reason_summary', '未检出明显交通违规'),
            }
            for v in raw_vehicles
        ]
        objects = tracker.update(candidates, step, timestamp, motion_boxes=motion_boxes,
                                 image=np.asarray(image))
        for item in objects:
            item['track_id'] = f'{epoch}:{item["track_id"]}'
        if traffic_tracker is not None:
            traffic_tracker.update(objects, timestamp, image.size)
        sv_items = []
        for item in objects:
            v_state = item.get('status', 'compliant')
            sv_status = {'violation': 'not_satisfied', 'uncertain': 'unknown', 'compliant': 'satisfied'}.get(v_state, 'track')
            tag = item['violations'][0]['title'] if item.get('violations') else ('待复核' if v_state == 'uncertain' else '正常')
            sv_items.append({
                'bbox': item['bbox'],
                'track_id': item['track_id'],
                'label': item.get('label_zh', item['label']),
                'score': item.get('score', 0.85),
                'pending_confirmation': False,
                'status': sv_status,
                'display_label': f"#{item['track_id']} {item.get('label_zh', item['label'])}·{tag}",
            })
        if not save_evidence:
            return 0, sv_items
        if sv_annotator is not None:
            canvas = sv_annotator.annotate_pil(image, sv_items, show_traces=False)
        else:
            canvas = image.copy()
            draw = ImageDraw.Draw(canvas)
            for item in objects:
                color = {'violation': 'red', 'uncertain': 'orange', 'compliant': 'lime'}.get(item.get('status'), 'lime')
                draw.rectangle(item['bbox'], outline=color, width=3 if item.get('status') == 'violation' else 2)
                draw.text(item['bbox'][:2], f"T{item['track_id']} {item.get('label_zh', item['label'])}",
                          fill=color, stroke_width=1, stroke_fill='black')
        filename = f'frame_{len(r["frames"]):05d}.png'
        original = filename.replace('frame_', 'original_')
        canvas.save(jobdir/filename)
        image.save(jobdir/original)
        with self.guard:
            r['frames'].append(dict(time=timestamp, image=filename, original=original,
                                    persons=[], objects=objects, raw_result=result.report()))
        return (jobdir/filename).stat().st_size + (jobdir/original).stat().st_size, sv_items

    def _recover_small_people(self, image, tracker, step, candidates, motion_boxes):
        """Recheck recent, confirmed distant people missed by the full-frame detector."""
        from src.model_providers import get_yolo_detector

        width, height = image.size
        occupied = [item['bbox'] for item in candidates if label_key(item['label']) == 'person']
        regions = []
        for track_id, track in tracker.tracks.items():
            if not track.get('video_confirmed') or track['last_step'] != step - 1:
                continue
            if label_key(track['label']) != 'person':
                continue
            box = motion_boxes.get(track_id, track['bbox'])
            x1, y1, x2, y2 = box
            w, h = x2 - x1, y2 - y1
            if not 12 <= w <= .035 * width or not 24 <= h <= .09 * height:
                continue
            edges = sum(distance <= 4 for distance in (x1, y1, width - x2, height - y2))
            if edges > 1 or (edges and track.get('last_local_recovery')):
                continue
            if any(calculate_iou(box, other) >= .55 for other in occupied):
                continue
            regions.append((w * h, track_id, box, bool(edges)))
        recovered = []
        for _, track_id, box, clipped in sorted(regions)[:4]:
            if self.stop.is_set():
                break
            if any(calculate_iou(box, other['bbox']) >= .45 for other in recovered):
                continue
            x1, y1, x2, y2 = box
            pad_x = max(8, (x2 - x1) * .55)
            pad_y = max(3, (y2 - y1) * .05)
            left, top = max(0, math.floor(x1 - pad_x)), max(0, math.floor(y1 - pad_y))
            crop = image.crop((left, top, min(width, math.ceil(x2 + pad_x)),
                               min(height, math.ceil(y2 + (2 if clipped else 4) * pad_y))))
            with MODEL_LOCK:
                detector = self.detector or get_yolo_detector().predict
                found = detector(crop, conf=.5) if self.detector is None else detector(crop)
            matches = []
            for item in found:
                if label_key(item['label']) != 'person' or item.get('score', 0.) < .5:
                    continue
                translated = [value + offset for value, offset in zip(item['bbox'], (left, top, left, top))]
                overlap = calculate_iou(box, translated)
                if overlap >= (.65 if clipped else .55) and all(
                        calculate_iou(translated, other) < .5 for other in occupied):
                    matches.append({**item, 'bbox': translated, '_roi_track_id': track_id})
            if len(matches) == 1:
                recovered.append(matches[0])
        return recovered

    def frame_path(self, index=0, original=False):
        r = self.snapshot()
        if not r or not r['frames']:
            return None
        row = r['frames'][min(max(int(index), 0), len(r['frames'])-1)]
        return str(self.directory/r['id']/row['original' if original else 'image'])

    def review(self, frame_index, track_id, decision, note):
        if self.active or not self.record:
            raise ValueError('请先完成或停止任务。')
        if decision not in TEXT or not isinstance(note, str) or not note.strip() or len(note) > 2000:
            raise ValueError('请选择有效结论并填写 1～2000 字复核说明。')
        r = self.record
        index = int(frame_index)
        if not 0 <= index < len(r['frames']) or track_id not in [p['track_id'] for p in frame_targets(r['frames'][index])]:
            raise ValueError('所选关键帧中没有该目标编号。')
        r['reviews'].append({'version': len(r['reviews'])+1, 'created_at': now(), 'frame_index': index,
                             'track_id': track_id, 'decision': decision, 'note': note.strip()})

    def _files(self, record):
        return {name for f in record['frames'] for name in (f['image'], f['original'])}

    def save(self):
        if self.active or not self.record or not self.record['frames']:
            raise ValueError('请先完成或停止任务，且至少有一张关键帧。')
        r = copy.deepcopy(self.record)
        source = self.directory/r['id']
        files = {n: (source/n).read_bytes() for n in self._files(r)}
        r['files_sha256'] = {n: hashlib.sha256(b).hexdigest() for n, b in files.items()}
        self._validate(r, files)
        if len(encoded(r)) > 32*1024**2 or sum(map(len, files.values())) > 400*1024**2:
            raise ValueError('记录或关键帧过大，请缩短分析时长。')
        preview = source/'preview.mp4'
        if preview.is_file():
            r['preview_sha256'] = _file_sha256(preview)
        self._write(r, files, preview if preview.is_file() else None)
        return r['id']

    def _write(self, record, files, preview=None):
        with STORE_LOCK:
            target = self.root/identifier(record['id'])
            target.mkdir(exist_ok=True)
            for name, content in files.items():
                (target/name).write_bytes(content)
            if preview is not None:
                shutil.copy2(preview, target / 'preview.mp4')
            temp = target/(uuid4().hex+'.tmp')
            temp.write_bytes(encoded(record))
            temp.replace(target/'record.json')

    def history(self):
        return [(json.loads(p.read_text(encoding='utf-8'))['filename']+' · '+p.parent.name[:8], p.parent.name)
                for p in sorted(self.root.glob('*/record.json'))]

    def load(self, identity):
        if self.active:
            raise ValueError('请先停止当前视频。')
        if not identity:
            raise ValueError('请先在历史列表中选择一个任务。')
        path = self.root/identifier(identity)
        record = json.loads((path/'record.json').read_text(encoding='utf-8'))
        files = {n: (path/n).read_bytes() for n in self._files(record)}
        self._validate(record, files)
        target = self.directory/record['id']
        target.mkdir(exist_ok=True)
        for name, content in files.items():
            (target/name).write_bytes(content)
        if (path / 'preview.mp4').is_file():
            shutil.copy2(path / 'preview.mp4', target / 'preview.mp4')
        self.record = record

    def export(self, identity):
        if not identity:
            raise ValueError('请先选择已保存的历史任务。')
        path = self.root/identifier(identity)
        record = json.loads((path/'record.json').read_text(encoding='utf-8'))
        names = self._files(record) | {'record.json'}
        preview = path/'preview.mp4'
        if preview.is_file():
            record['preview_sha256'] = _file_sha256(preview)
            names.add('preview.mp4')
        if sum((path/n).stat().st_size for n in names) > 512*1024**2:
            raise ValueError('项目超过 512 MB，请缩短视频任务。')
        output = self.directory/(uuid4().hex+'.zip')
        with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as z:
            for name in sorted(names):
                if name == 'record.json':
                    z.writestr(name, encoded(record))
                else:
                    z.write(path/name, name, compress_type=zipfile.ZIP_STORED)
        return str(output)

    def import_project(self, path):
        if Path(path).stat().st_size > 512*1024**2:
            raise ValueError('项目包超过 512 MB。')
        with tempfile.TemporaryDirectory(prefix='openvision-restore-') as staging, zipfile.ZipFile(path) as z:
            infos = z.infolist()
            names = [i.filename for i in infos]
            if (len(names) > 1202 or len(set(names)) != len(names) or sum(i.file_size for i in infos) > 512*1024**2
                    or any(i.file_size > 32*1024**2 for i in infos if i.filename != 'preview.mp4')
                    or 'record.json' not in names):
                raise ValueError('项目包大小、文件数量或结构无效。')
            import re
            if any(n not in {'record.json', 'preview.mp4'} and not re.fullmatch(r'(frame|original)_\d{5}\.png', n) for n in names):
                raise ValueError('项目包含不允许的路径或文件。')
            if z.getinfo('record.json').file_size > 32*1024**2:
                raise ValueError('记录过大。')
            record = json.loads(z.read('record.json'))
            files = {n: z.read(n) for n in names if n not in {'record.json', 'preview.mp4'}}
            self._validate(record, files)
            preview = None
            if 'preview.mp4' in names:
                preview = Path(staging)/'preview.mp4'
                with z.open('preview.mp4') as source, preview.open('wb') as target:
                    shutil.copyfileobj(source, target, length=1024**2)
                if _file_sha256(preview) != record.get('preview_sha256'):
                    raise ValueError('标注视频校验失败。')
            elif 'preview_sha256' in record:
                raise ValueError('备份缺少标注视频。')
            fingerprint = hashlib.sha256(encoded(record)).hexdigest()
            with STORE_LOCK:
                for p in self.root.glob('*/record.json'):
                    old = json.loads(p.read_text(encoding='utf-8'))
                    old_preview = p.parent/'preview.mp4'
                    if (preview is not None and old['id'] == record['id']
                            and 'preview_sha256' not in old and old_preview.is_file()):
                        old['preview_sha256'] = _file_sha256(old_preview)
                    if encoded(old) == encoded(record) or old.get('import_fingerprint') == fingerprint:
                        return old['id']
                if (self.root/record['id']).exists():
                    record.update(imported_from=record['id'], id=uuid4().hex, import_fingerprint=fingerprint)
                self._write(record, files, preview)
        return record['id']

    def _validate(self, r, files):
        import io
        import re
        identifier(r['id'])
        if not isinstance(r['filename'], str) or not isinstance(r['created_at'], str) or not re.fullmatch('[a-f0-9]{64}', r['source_sha256']):
            raise ValueError('视频来源信息不完整。')
        if r['schema_version'] != 1 or r['status'] not in ('success', 'failed', 'cancelled') or not isinstance(r['frames'], list) or not 1 <= len(r['frames']) <= 600:
            raise ValueError('视频记录版本、状态或关键帧数量无效。')
        validate_profile(r['profile'])
        if r.get('scene', 'construction') not in ('general', 'construction'):
            raise ValueError('视频识别用途无效。')
        if r.get('scene') == 'general' and (not isinstance(r.get('query'), str) or not r['query'].strip()):
            raise ValueError('通用视频缺少目标指令。')
        if set(files) != self._files(r) or set(files) != set(r['files_sha256']):
            raise ValueError('关键帧文件不完整。')
        for name, content in files.items():
            if not re.fullmatch(r'(frame|original)_\d{5}\.png', name) or hashlib.sha256(content).hexdigest() != r['files_sha256'][name]:
                raise ValueError('关键帧路径或校验无效。')
            with Image.open(io.BytesIO(content)) as image:
                if image.format != 'PNG' or image.width*image.height > (25_000_000 if r.get('settings', {}).get('small_objects') else 1280**2):
                    raise ValueError('关键帧图片无效。')
                image.verify()
        for frame in r['frames']:
            if not isinstance(frame['time'], (int, float)) or not math.isfinite(frame['time']) or frame['time'] < 0:
                raise ValueError('关键帧时间无效。')
            for obj in frame.get('objects', []):
                box = obj.get('bbox', [])
                if (not isinstance(obj.get('label'), str) or not obj['label'].strip() or
                    not re.fullmatch(r'\d+:\d+', str(obj.get('track_id', ''))) or
                    len(box) != 4 or any(type(v) not in (int, float) or not math.isfinite(v) for v in box) or
                    box[2] <= box[0] or box[3] <= box[1]):
                    raise ValueError('视频目标类别、编号或坐标无效。')
            for person in frame['persons']:
                if person['decision']['status'] not in TEXT or not re.fullmatch(r'\d+:\d+', person['track_id']):
                    raise ValueError('人员结果无效。')
                box = person['bbox']
                if len(box) != 4 or any(type(v) not in (int, float) or not math.isfinite(v) for v in box) or box[2] <= box[0] or box[3] <= box[1]:
                    raise ValueError('人员坐标无效。')
                if set(person['decision']['checks']) != set(r['profile']['checks']) or any(v not in TEXT for v in person['decision']['checks'].values()):
                    raise ValueError('人员检查项无效。')
        for review in r['reviews']:
            index = review['frame_index']
            if type(index) is not int or not 0 <= index < len(r['frames']) or review['decision'] not in TEXT or not isinstance(review['note'], str) or len(review['note']) > 2000 or review['track_id'] not in [p['track_id'] for p in frame_targets(r['frames'][index])]:
                raise ValueError('复核版本无效。')
        if not isinstance(r['events'], list) or not isinstance(r['manifest'], dict):
            raise ValueError('缺少事件或运行信息。')
        track_ids = {p['track_id'] for f in r['frames'] for p in f['persons']}
        for e in r['events']:
            if e['track_id'] not in track_ids or e['check'] not in r['profile']['checks'] or not e['keyframes'] or any(n not in files for n in e['keyframes']):
                raise ValueError('事件引用无效。')
            times = [e[k] for k in ('start', 'confirmed_at', 'last_observed')]
            if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in times) or times != sorted(times):
                raise ValueError('事件时间无效。')
        encoded(r)
