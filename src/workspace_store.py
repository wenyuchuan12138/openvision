"""Explicit, portable workspace storage. Never extracts arbitrary ZIP paths."""
import copy
import hashlib
import io
import json
import re
import shutil
import threading
import zipfile
from pathlib import Path
from uuid import uuid4
from PIL import Image
from src.site_profiles import validate_profile

STORE_LOCK = threading.RLock()
FILES = {'record.json', 'original.png', 'result.png'}


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch('[a-f0-9]{32}', value):
        raise ValueError('记录编号无效。')
    return value


def encoded(record):
    return json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False).encode('utf-8')


class WorkspaceStore:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def records(self, scene='all', date='', decision='all'):
        result = []
        with STORE_LOCK:
            for path in sorted(self.root.glob('*/record.json')):
                row = json.loads(path.read_text(encoding='utf-8'))
                if scene != 'all' and row['scene'] != scene or date and not row['created_at'].startswith(date):
                    continue
                status = row['result']['decision']['status']
                if decision != 'all' and status != decision:
                    continue
                result.append(row)
        return result

    def _validate(self, record, original, result):
        identifier(record['id'])
        if record.get('schema_version') != 2 or record.get('status') != 'success' or record.get('scene') not in ('general', 'construction'):
            raise ValueError('不支持的记录版本或状态。')
        if not isinstance(record.get('query'), str) or len(record['query']) > 1000 or not isinstance(record.get('created_at'), str):
            raise ValueError('记录缺少查询或日期。')
        if not isinstance(record.get('filename'), str) or not isinstance(record.get('reviews'), list) or not isinstance(record.get('manifest'), dict):
            raise ValueError('记录结构不完整。')
        report = record.get('result')
        if not isinstance(report, dict) or not isinstance(report.get('objects'), list) or not isinstance(report.get('persons'), list) or report.get('decision', {}).get('status') not in ('satisfied', 'not_satisfied', 'unknown'):
            raise ValueError('识别结果结构不完整。')
        validate_profile(record['profile'])
        if hashlib.sha256(original).hexdigest() != record.get('image_sha256'):
            raise ValueError('原图校验失败。')
        from src.evaluation import validate_boxes
        size = None
        for content in (original, result):
            if len(content) > 100 * 1024**2:
                raise ValueError('记录图片过大。')
            with Image.open(io.BytesIO(content)) as image:
                if image.width * image.height > 25_000_000:
                    raise ValueError('记录图片像素过大。')
                image.load()
                if size is None:
                    size = image.size
        validate_boxes([{'label': o['label'], 'bbox': o['bbox']} for o in report['objects']], size)
        ids = set()
        for obj in report['objects']:
            if obj.get('status') not in ('satisfied', 'not_satisfied', 'unknown') or not isinstance(obj.get('object_id'), (int, str)):
                raise ValueError('目标状态或编号无效。')
            if str(obj['object_id']) in ids or 'source' not in obj or 'evidence' not in obj:
                raise ValueError('目标编号重复或缺少依据。')
            ids.add(str(obj['object_id']))
        if len(record['reviews']) > 1000:
            raise ValueError('复核版本过多。')
        for review in record['reviews']:
            validate_boxes(review['boxes'], size)
            if not isinstance(review.get('persons'), list) or not isinstance(review.get('note'), str):
                raise ValueError('复核结构不完整。')
            from src.image_workspace import validate_person_review
            validate_person_review(review['persons'])
        if len(encoded(record)) > 5*1024**2:
            raise ValueError('结果记录超过 5 MB。')

    def save(self, workspace, identity):
        record = copy.deepcopy(workspace.tasks[identity])
        folder = workspace.directory / identifier(identity)
        if record['status'] != 'success':
            raise ValueError('只有成功任务可保存；失败原因留在任务列表。')
        original, result = (folder/'original.png').read_bytes(), (folder/'result.png').read_bytes()
        self._validate(record, original, result)
        payload = encoded(record)
        with STORE_LOCK:
            target = self.root/identity
            target.mkdir(exist_ok=True)
            (target/'original.png').write_bytes(original)
            (target/'result.png').write_bytes(result)
            temporary = target/'record.tmp'
            temporary.write_bytes(payload)
            temporary.replace(target/'record.json')
        return identity

    def load(self, workspace, identity):
        identifier(identity)
        with STORE_LOCK:
            folder = self.root/identity
            record = json.loads((folder/'record.json').read_bytes())
            original, result = (folder/'original.png').read_bytes(), (folder/'result.png').read_bytes()
            self._validate(record, original, result)
            # Do not overwrite an unsaved revision in the live workspace.
            target_id = identity if identity not in workspace.tasks else uuid4().hex
            if target_id != identity:
                record.update(id=target_id, imported_from=identity)
            target = workspace.directory/target_id
            target.mkdir(exist_ok=True)
            (target/'original.png').write_bytes(original)
            (target/'result.png').write_bytes(result)
            workspace.tasks[target_id] = record
        return target_id

    def delete(self, identities):
        with STORE_LOCK:
            for identity in identities:
                target = (self.root/identifier(identity)).resolve()
                if target.parent != self.root:
                    raise ValueError('非法记录路径。')
                if target.exists():
                    shutil.rmtree(target)

    def export(self, identities, destination):
        if not 1 <= len(identities) <= 100:
            raise ValueError('每次导出 1～100 条记录。')
        with STORE_LOCK:
            paths = [self.root/identifier(i)/n for i in dict.fromkeys(identities) for n in FILES]
            if sum(p.stat().st_size for p in paths) > 512*1024**2:
                raise ValueError('所选记录超过 512 MB，请分批导出。')
        with STORE_LOCK, zipfile.ZipFile(destination, 'w', zipfile.ZIP_DEFLATED) as bundle:
            for identity in dict.fromkeys(identities):
                identifier(identity)
                for name in sorted(FILES):
                    bundle.write(self.root/identity/name, identity+'/'+name)
        return str(destination)

    def import_zip(self, path):
        if Path(path).stat().st_size > 512 * 1024**2:
            raise ValueError('项目包不得超过 512 MB。')
        prepared = []
        with zipfile.ZipFile(path) as bundle:
            infos = bundle.infolist()
            if not 3 <= len(infos) <= 300 or len({i.filename for i in infos}) != len(infos) or sum(i.file_size for i in infos) > 512 * 1024**2:
                raise ValueError('项目包文件数、重复文件或解压大小不合规。')
            groups = {}
            for info in infos:
                parts = info.filename.split('/')
                if len(parts) != 2 or parts[1] not in FILES or info.flag_bits & 1:
                    raise ValueError('项目包含非法路径或额外文件。')
                identifier(parts[0])
                limit = 5*1024**2 if parts[1] == 'record.json' else 100*1024**2
                if info.file_size > limit:
                    raise ValueError('项目包单文件过大。')
                groups.setdefault(parts[0], set()).add(parts[1])
            for identity, names in groups.items():
                if names != FILES:
                    raise ValueError('项目记录不完整。')
                content = {name: bundle.read(identity+'/'+name) for name in FILES}
                record = json.loads(content['record.json'])
                if record.get('id') != identity:
                    raise ValueError('目录和记录编号不符。')
                self._validate(record, content['original.png'], content['result.png'])
                prepared.append((record, content))
        imported, duplicates = [], 0
        with STORE_LOCK:
            for record, content in prepared:
                identity = record['id']
                old = self.root/identity/'record.json'
                if old.exists():
                    same = json.loads(old.read_bytes()) == record and all((self.root/identity/n).read_bytes() == content[n] for n in ('original.png', 'result.png'))
                    if same:
                        duplicates += 1
                        continue
                    # Re-importing an already renamed conflict is also idempotent.
                    matches = []
                    for candidate in self.records():
                        if candidate.get('imported_from') == identity:
                            normalized = {k: v for k, v in candidate.items() if k != 'imported_from'}
                            normalized['id'] = identity
                            if normalized == record and all((self.root/candidate['id']/n).read_bytes() == content[n] for n in ('original.png', 'result.png')):
                                matches.append(candidate)
                    if matches:
                        duplicates += 1
                        continue
                    identity = uuid4().hex
                    record.update(imported_from=record['id'], id=identity)
                folder = self.root/identity
                folder.mkdir()
                for name in ('original.png', 'result.png'):
                    (folder/name).write_bytes(content[name])
                (folder/'record.json').write_bytes(encoded(record))
                imported.append(identity)
        return {'imported': imported, 'duplicates': duplicates}
