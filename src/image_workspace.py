"""Shared image task lifecycle. UI adapters do not own inference or persistence."""
import copy
import hashlib
import io
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
from PIL import Image, ImageOps, ImageDraw, ImageFont
from src.site_profiles import DEFAULT_PROFILE, validate_profile, apply_profile
from src.run_manifest import run_manifest
from src.evaluation import validate_boxes

from src.execution_context import MODEL_LOCK, OUTPUT_ROOT
STATUS_TEXT = {'satisfied': '符合', 'not_satisfied': '不符合', 'unknown': '待复核',
               'success': '成功', 'failed': '失败', 'queued': '排队', 'running': '处理中', 'cancelled': '已取消'}


def now():
    return datetime.now(timezone.utc).isoformat()


def normalized_image(content):
    if len(content) > 40 * 1024**2:
        raise ValueError('单张图片不得超过 40 MB。')
    with Image.open(io.BytesIO(content)) as source:
        if source.width * source.height > 25_000_000:
            raise ValueError('单张图片不得超过 2500 万像素。')
        image = ImageOps.exif_transpose(source).convert('RGB')
    out = io.BytesIO()
    image.save(out, format='PNG')
    return out.getvalue()


def normalize_result(result):
    details = copy.deepcopy(result.details)
    objects = []
    candidates = details.get('objects', details.get('detections'))
    if candidates is None:
        selected = result.state.get('selected_ids', [])
        unknown = result.state.get('unknown_ids', [])
        candidates = [{**row, 'verification': {'status': 'unknown' if row['object_id'] in unknown else 'match'}}
                      for row in result.state.get('objects', []) if row.get('object_id') in selected + unknown]
    for i, row in enumerate(candidates, 1):
        verification = row.get('verification') or {}
        state = verification.get('status', 'match')
        objects.append({'object_id': row.get('object_id', i), 'label': row['label'], 'bbox': list(row['bbox']),
                        'status': {'match': 'satisfied', 'no_match': 'not_satisfied'}.get(state, 'unknown'),
                        'source': row.get('source', row.get('sources', 'model')),
                        'evidence': verification, 'score': row.get('score', row.get('confidence'))})
    return {'schema_version': 2, 'message': result.message, 'objects': objects,
            'persons': (details.get('spatial_report') or {}).get('person_results', []),
            'vehicles': (details.get('traffic_report') or {}).get('vehicle_results', []),
            'traffic_report': details.get('traffic_report'),
            'raw_details': details,
            'capabilities': {'helmet': True, 'vest': True, 'workwear_styles': False}}


def validate_person_review(persons):
    from src.workwear_labels import STYLES
    if not isinstance(persons, list) or len(persons) > 500:
        raise ValueError('人员复核应为最多 500 行的列表。')
    ids = set()
    for person in persons:
        if not isinstance(person, dict) or set(person) != {'person_id', 'helmet_status', 'vest_status', 'workwear_status', 'workwear_style'}:
            raise ValueError('人员复核字段不完整。')
        identity = str(person['person_id']).strip()
        if not identity or identity in ids:
            raise ValueError('人员编号不能为空或重复。')
        ids.add(identity)
        if any(person[k] not in ('present', 'absent', 'unknown') for k in ('helmet_status', 'vest_status', 'workwear_status')) or person['workwear_style'] not in STYLES:
            raise ValueError('穿戴状态或工作服款式无效。')


class ImageWorkspace:
    def __init__(self, directory, api=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.api = api
        self.tasks = {}
        self.states = {}
        self.stop_event = threading.Event()
        self.execution_lock = threading.Lock()
        self.active = False

    def enqueue(self, files, scene='general', query='', profile=None, small_objects=False):
        if self.active:
            raise ValueError('请等待当前批次结束。')
        if scene not in ('general', 'construction', 'traffic'):
            raise ValueError('未知场景。')
        if not 1 <= len(files) <= 20 or sum(len(content) for _, content in files) > 200 * 1024**2:
            raise ValueError('每批 1～20 张图片，总输入不超过 200 MB。')
        if scene == 'general' and (not isinstance(query, str) or not query.strip() or len(query) > 1000):
            raise ValueError('请填写不超过 1000 字的完整识别指令。')
        profile = validate_profile(profile or DEFAULT_PROFILE)
        if type(small_objects) is not bool:
            raise ValueError('小目标增强开关应为布尔值。')
        batch = uuid4().hex
        ids = []
        for filename, content in files:
            identity = uuid4().hex
            folder = self.directory / identity
            folder.mkdir()
            task = {'schema_version': 2, 'id': identity, 'batch_id': batch, 'filename': Path(filename).name,
                    'scene': scene, 'query': query, 'profile': copy.deepcopy(profile), 'created_at': now(),
                    'status': 'queued', 'elapsed_seconds': 0, 'error': None, 'result': None,
                    'reviews': [], 'manifest': run_manifest(), 'small_objects': small_objects}
            try:
                content = normalized_image(content)
                (folder / 'original.png').write_bytes(content)
                task['image_sha256'] = hashlib.sha256(content).hexdigest()
            except Exception as error:
                task.update(status='failed', error=str(error), input_error=True)
            self.tasks[identity] = task
            ids.append(identity)
        return ids

    def cancel(self):
        self.stop_event.set()

    def execute(self, ids, retry=False):
        if not self.execution_lock.acquire(blocking=False):
            raise ValueError('已有批次执行中。')
        self.active = True
        self.stop_event.clear()
        try:
            for identity in ids:
                task = self.tasks[identity]
                if retry and task['status'] == 'failed' and not task.get('input_error'):
                    task.update(status='queued', error=None)
                if task['status'] != 'queued':
                    continue
                if self.stop_event.is_set():
                    task['status'] = 'cancelled'
                    yield identity
                    continue
                task['status'] = 'running'
                yield identity
                started = time.monotonic()
                try:
                    with MODEL_LOCK:
                        if self.api is None:
                            from src.recognition_api import RecognitionAPI
                            self.api = RecognitionAPI()
                        p = task['profile']
                        token = OUTPUT_ROOT.set(self.directory / identity / 'backend')
                        try:
                            result = self.api.run(task['scene'], str(self.directory / identity / 'original.png'),
                                                  task['query'], copy.deepcopy(self.states.get(identity, {})),
                                                  p['threshold'], p['text_threshold'], p['use_ppe'],
                                                  **({'small_objects': True} if task.get('small_objects', False) else {}))
                        finally:
                            OUTPUT_ROOT.reset(token)
                    report = normalize_result(result)
                    if task['scene'] == 'construction':
                        report['decision'] = apply_profile(p, report['persons'])
                    elif task['scene'] == 'traffic':
                        tr = report.get('traffic_report') or {}
                        viol = int(tr.get('violation_count', 0))
                        unc = int(tr.get('uncertain_count', 0))
                        total = int(tr.get('total_vehicles', 0))
                        if viol > 0:
                            report['decision'] = {'status': 'not_satisfied', 'reason': f'检出 {viol} 辆违规车辆。'}
                        elif unc > 0 or total == 0:
                            report['decision'] = {'status': 'unknown', 'reason': '存在待复核车辆或未检出明确车辆。'}
                        else:
                            report['decision'] = {'status': 'satisfied', 'reason': f'共检出 {total} 辆车，未见明显违规。'}
                    else:
                        report['decision'] = {'status': 'unknown' if not report['objects'] or any(o['status'] == 'unknown' for o in report['objects']) else 'satisfied',
                                              'reason': '识别任务完成；不表示现场完整性或安全合规。'}
                    self.states[identity] = copy.deepcopy(result.state)
                    task.update(status='success', result=report, error=None)
                    result.picture.save(self.directory / identity / 'result.png')
                except Exception as error:
                    task.update(status='failed', error=str(error), result=None)
                    self.states.pop(identity, None)
                finally:
                    task['elapsed_seconds'] = round(time.monotonic() - started, 3)
                yield identity
        finally:
            self.active = False
            self.execution_lock.release()

    def followup(self, identity, query, profile=None):
        old = self.tasks[identity]
        if old['scene'] != 'general' or old['status'] != 'success':
            raise ValueError('请选择成功的通用图片结果继续追问。')
        if identity not in self.states:
            raise ValueError('此历史记录未保留活动对话，请先用完整指令重新识别，再继续追问。')
        if profile is not None and profile != old['profile']:
            raise ValueError('配置已改变，请先重新识别所选图片，避免沿用旧判断。')
        content = (self.directory / identity / 'original.png').read_bytes()
        ids = self.enqueue([(old['filename'], content)], 'general', query, profile or old['profile'], old.get('small_objects', False))
        if (profile is None or profile == old['profile']) and identity in self.states:
            self.states[ids[0]] = copy.deepcopy(self.states[identity])
        self.tasks[ids[0]]['parent_id'] = identity
        return ids

    def review(self, identity, boxes, persons, note=''):
        task = self.tasks[identity]
        if task['status'] != 'success':
            raise ValueError('仅成功任务可以复核。')
        with Image.open(self.directory / identity / 'original.png') as im:
            validate_boxes(boxes, im.size)
        validate_person_review(persons)
        task['reviews'].append({'version': len(task['reviews'])+1, 'created_at': now(), 'boxes': copy.deepcopy(boxes),
                                'persons': copy.deepcopy(persons), 'note': str(note)[:2000], 'provenance': 'user_review',
                                'decision': apply_profile(task['profile'], persons, True) if task['scene'] == 'construction' else None})

    def render(self, identity, view='result', label='', status='all'):
        image = Image.open(self.directory / identity / 'original.png').convert('RGB')
        if view == 'original':
            return image
        task = self.tasks[identity]
        rows = (task.get('result') or {}).get('objects', [])
        if view == 'review' and task['reviews']:
            rows = [{**b, 'object_id': i, 'status': 'satisfied'} for i, b in enumerate(task['reviews'][-1]['boxes'], 1)]
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default(size=14)
        for row in rows:
            if label and label.lower() not in row['label'].lower() or status != 'all' and row['status'] != status:
                continue
            color = {'satisfied': '#16a765', 'not_satisfied': '#e03d3d', 'unknown': '#e0a020'}[row['status']]
            draw.rectangle(row['bbox'], outline=color, width=2)
            if (row['bbox'][2] - row['bbox'][0]) >= 68 and (row['bbox'][3] - row['bbox'][1]) >= 56:
                text = f"#{row['object_id']} {row['label']}"[:25]
                draw.text((row['bbox'][0], max(0, row['bbox'][1]-17)), text, font=font, fill=color, stroke_width=1, stroke_fill='black')
        return image

    def table(self, ids=None):
        return [[t['id'], t['filename'], STATUS_TEXT[t['status']],
                 STATUS_TEXT.get((t.get('result') or {}).get('decision', {}).get('status'), '—'), t['elapsed_seconds'], t['error'] or '']
                for t in (self.tasks[i] for i in (ids if ids is not None else self.tasks))]
