"""ByteTrack adapter and timestamp-based evidence, independent of frontends."""
from types import SimpleNamespace
import numpy as np
from src.safety_geometry import calculate_iou
from src.postprocess import nms_by_label


class PersonTracker:
    def __init__(self, fps=5):
        import os
        from pathlib import Path
        os.environ.setdefault('YOLO_CONFIG_DIR', str(Path(__file__).resolve().parents[1]/'.runtime/yolo'))
        os.environ.setdefault('YOLO_AUTOINSTALL', 'false')
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.trackers.basetrack import BaseTrack
        from src.execution_context import MODEL_LOCK
        with MODEL_LOCK:
            previous = BaseTrack._count
            try:
                # Extended lost-track buffer (~2.8s) keeps worker IDs stable across heavy occlusions
                self.engine = BYTETracker(SimpleNamespace(track_high_thresh=.25, track_low_thresh=.08,
                    new_track_thresh=.28, track_buffer=max(10, round(fps * 2.8)), match_thresh=.85, fuse_score=True))
            finally:
                BaseTrack._count = previous
        from src.supervision_video import SupervisionBoxSmoother
        self.smoother = SupervisionBoxSmoother(length=max(2, min(5, round(fps))))
        self.counter = 0

    def update(self, detections):
        from ultralytics.engine.results import Boxes
        persons = nms_by_label([d for d in detections if d['label'] == 'person'])
        rows = [[*d['bbox'], d['score'], 0] for d in persons]
        boxes = Boxes(np.asarray(rows, dtype=np.float32).reshape(-1, 6), (1280, 1280))
        from ultralytics.trackers.basetrack import BaseTrack
        from src.execution_context import MODEL_LOCK
        with MODEL_LOCK:
            previous = BaseTrack._count
            try:
                BaseTrack._count = self.counter
                tracks = self.engine.update(boxes)
                self.counter = BaseTrack._count
            finally:
                BaseTrack._count = previous
        raw_tracks = []
        for row in tracks:
            box = list(map(float, row[:4]))
            detection = persons[int(row[7])]
            observed = detection['bbox']
            # An expanding silhouette can outrun the filter's aspect ratio.
            # Keep the matched identity and use the current observation in that case.
            width = box[2] - box[0]
            observed_width = observed[2] - observed[0]
            observed_height = observed[3] - observed[1]
            expands = (observed_width >= 1.4 * width > 0
                       and observed_width - width >= .2 * observed_height)
            direct_box = expands and detection['score'] >= .5 and calculate_iou(box, observed) >= .45
            raw_tracks.append({'bbox': list(observed) if direct_box else box,
                               'local_id': int(row[4]), 'score': float(row[5]),
                               'direct_box': direct_box})
        smoothed = self.smoother.smooth_tracks(raw_tracks)
        return [
            {'local_id': current['local_id'], 'score': current['score'],
             'bbox': display['bbox'] if not current['direct_box']
             and calculate_iou(current['bbox'], display['bbox']) >= .7 else current['bbox'],
             'detection_bbox': current['bbox']}
            for current, display in zip(raw_tracks, smoothed)
        ]


def associate(tracks, persons, threshold=.5, margin=.15):
    """Require mutually unique matches. Crossings do not inherit a neighbour's PPE."""
    matches = {}
    boxes = [t.get('detection_bbox', t['bbox']) for t in tracks]
    for i, box in enumerate(boxes):
        candidates = sorted([(calculate_iou(box, p['person_bbox']), j)
                             for j, p in enumerate(persons)], reverse=True)
        if not candidates or candidates[0][0] < threshold:
            continue
        best, j = candidates[0]
        if len(candidates) > 1 and best - candidates[1][0] < margin:
            continue
        competitors = [calculate_iou(other, persons[j]['person_bbox']) for k, other in enumerate(boxes) if k != i]
        if competitors and best - max(competitors) < margin:
            continue
        matches[i] = persons[j]
    return matches


class TemporalEvidence:
    """Unknown interrupts confirmation; historical events remain immutable evidence."""
    def __init__(self, checks, enter=2., clear=1., ttl=2., minimum=3):
        self.checks, self.enter, self.clear, self.ttl, self.minimum = checks, enter, clear, ttl, minimum
        self.states, self.events = {}, []

    def observe(self, track, kind, status, timestamp, frame):
        key = (track, kind)
        state = self.states.setdefault(key, {'status': 'unknown', 'last': None, 'pending': None,
                                             'count': 0, 'event': None})
        if state['last'] is not None and timestamp - state['last'] > self.ttl:
            self._unknown(state, 'evidence_expired')
        state['last'] = timestamp
        if status not in ('present', 'absent'):
            self._unknown(state, 'insufficient_evidence')
            return 'unknown'
        if state['pending'] != status:
            state.update(pending=status, since=timestamp, count=0)
        state['count'] += 1
        required = self.enter if status == 'absent' else self.clear
        if state['count'] >= self.minimum and timestamp - state['since'] >= required:
            state['status'] = 'not_satisfied' if status == 'absent' else 'satisfied'
            if status == 'absent' and state['event'] is None:
                event = {'id': len(self.events) + 1, 'track_id': track, 'check': kind,
                         'start': state['since'], 'confirmed_at': timestamp, 'last_observed': timestamp,
                         'end_reason': None, 'keyframes': [frame]}
                self.events.append(event)
                state['event'] = event
            elif status == 'present' and state['event']:
                state['event']['end_reason'] = 'clear_evidence'
                state['event'] = None
        else:
            # A change of observed state cannot keep the previous conclusion green/red.
            state['status'] = 'unknown'
        if state['event'] and status == 'absent':
            state['event']['last_observed'] = timestamp
            if frame not in state['event']['keyframes'] and len(state['event']['keyframes']) < 5:
                state['event']['keyframes'].append(frame)
        return state['status']

    def _unknown(self, state, reason):
        if state['event']:
            state['event']['end_reason'] = reason
        state.update(status='unknown', pending=None, count=0, event=None)

    def expire(self, timestamp):
        for state in self.states.values():
            if state['last'] is not None and timestamp - state['last'] > self.ttl:
                self._unknown(state, 'evidence_expired')

    def mark_unobserved(self, observed_tracks):
        """An empty review interval breaks the PPE evidence streak for that track."""
        for (track, _), state in self.states.items():
            if track not in observed_tracks:
                self._unknown(state, 'insufficient_evidence')

    def reset(self, reason='scene_change'):
        for state in self.states.values():
            self._unknown(state, reason)

    def decision(self, track):
        statuses = {k: self.states.get((track, k), {}).get('status', 'unknown') for k in self.checks}
        decision = ('not_satisfied' if 'not_satisfied' in statuses.values() else
                    'satisfied' if statuses and all(v == 'satisfied' for v in statuses.values()) else 'unknown')
        return {'status': decision, 'checks': statuses}
