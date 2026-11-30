"""UI-neutral operations for local and notebook image workbenches."""
import copy
import json
import tempfile
from pathlib import Path
from uuid import uuid4
from src.image_workspace import ImageWorkspace, STATUS_TEXT
from src.workspace_store import WorkspaceStore
from src.site_profiles import DEFAULT_PROFILE, load_profile, validate_profile


class ImageWorkbench:
    def __init__(self, root=None, api=None):
        self.temporary = tempfile.TemporaryDirectory(prefix='openvision-images-')
        self.workspace = ImageWorkspace(self.temporary.name, api)
        self.root = Path(root or Path(__file__).resolve().parents[1]/'.runtime/image_workbench')
        self.store = WorkspaceStore(self.root/'records')
        self.profiles_path = self.root/'profiles'
        self.profiles_path.mkdir(parents=True, exist_ok=True)
        self.ids = []

    def __deepcopy__(self, memo):
        # Gradio session factory creates one controller per session.
        return ImageWorkbench(self.root)

    def close(self):
        self.workspace.cancel()
        if not self.workspace.active:
            self.temporary.cleanup()

    def profile(self, name, checks, styles, threshold=.3, text_threshold=.25, use_ppe=True):
        return validate_profile(dict(version=2, name=name, checks=list(checks), allowed_styles=list(styles),
                                     threshold=float(threshold), text_threshold=float(text_threshold), use_ppe=bool(use_ppe)))

    def save_profile(self, profile):
        value = validate_profile(profile)
        # Save by name; copying is explicitly performed by choosing another name.
        import hashlib
        key = hashlib.sha256(value['name'].encode()).hexdigest()
        path = self.profiles_path/(key+'.json')
        temp = self.profiles_path/(key+'.'+uuid4().hex+'.tmp')
        temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
        temp.replace(path)
        return str(path)

    def profiles(self):
        return {p.name: load_profile(p.read_text(encoding='utf-8')) for p in self.profiles_path.glob('*.json')}

    def import_profile(self, path):
        if Path(path).stat().st_size > 80000:
            raise ValueError('配置文件过大。')
        profile = load_profile(Path(path).read_text(encoding='utf-8-sig'))
        self.save_profile(profile)
        return profile

    def enqueue(self, files, scene, query, profile, small_objects=False):
        self.ids = self.workspace.enqueue(files, scene, query, profile, small_objects)
        return self.ids

    def details(self, identity):
        task = self.workspace.tasks[identity]
        result = task.get('result') or {}
        boxes = [{'label': o['label'], 'bbox': o['bbox']} for o in result.get('objects', []) if o['status'] != 'not_satisfied']
        if task['reviews']:
            boxes = task['reviews'][-1]['boxes']
        box_rows = [[b['label'], *b['bbox']] for b in boxes]
        people = result.get('persons', [])
        if task['reviews']:
            people = task['reviews'][-1]['persons']
        person_rows = [[str(p['person_id']), p.get('helmet_status', 'unknown'), p.get('vest_status', 'unknown'), p.get('workwear_status', 'unknown'), p.get('workwear_style', 'unknown')] for p in people]
        return task, box_rows, person_rows

    def review(self, identity, box_rows, person_rows, note):
        if hasattr(box_rows, 'values'):
            box_rows = box_rows.values.tolist()
        if hasattr(person_rows, 'values'):
            person_rows = person_rows.values.tolist()
        boxes = [{'label': str(row[0]), 'bbox': [float(v) for v in row[1:5]]} for row in (box_rows or []) if row[0] not in ('', None)]
        persons = [dict(zip(('person_id', 'helmet_status', 'vest_status', 'workwear_status', 'workwear_style'), row)) for row in (person_rows or []) if row[0] not in ('', None)]
        self.workspace.review(identity, boxes, persons, note)

    def choices(self):
        return [(f"{self.workspace.tasks[i]['filename']} · {STATUS_TEXT[self.workspace.tasks[i]['status']]} · {i[:8]}", i) for i in self.ids]

    def rerun(self, identity, scene, query, profile):
        if identity not in self.workspace.tasks:
            raise ValueError('请选择需要重新识别的图片。')
        task = self.workspace.tasks[identity]
        return self.enqueue([(task['filename'], (self.workspace.directory/identity/'original.png').read_bytes())], scene, query, profile, task.get('small_objects', False))

    def summary(self):
        from collections import Counter
        counts = Counter(self.workspace.tasks[i]['status'] for i in self.ids)
        unknown = sum((self.workspace.tasks[i].get('result') or {}).get('decision', {}).get('status') == 'unknown' for i in self.ids)
        return f"成功 {counts['success']}，失败 {counts['failed']}，待复核 {unknown}，取消 {counts['cancelled']}。"

    def history(self, scene='all', date='', decision='all'):
        return [(f"{r['created_at'][:19]} · {r['filename']} · {STATUS_TEXT[r['result']['decision']['status']]} · {r['id'][:8]}", r['id']) for r in self.store.records(scene, date, decision)]

    def export(self, ids):
        return self.store.export(ids, Path(self.temporary.name)/('project-'+uuid4().hex+'.zip'))

    def open_history(self, identity):
        if self.workspace.active:
            raise ValueError('请等待当前批次结束。')
        identity = self.store.load(self.workspace, identity)
        self.ids = [identity]
        return identity
