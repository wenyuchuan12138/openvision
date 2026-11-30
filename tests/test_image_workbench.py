import copy
import io
import json
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from PIL import Image
from src.recognition_api import RecognitionResult
from src.image_workspace import ImageWorkspace, normalized_image
from src.image_workbench import ImageWorkbench
from src.site_profiles import DEFAULT_PROFILE, apply_profile, load_profile
from src.workspace_store import WorkspaceStore


def content():
    out = io.BytesIO()
    Image.new('RGB', (80, 60), 'white').save(out, 'PNG')
    return out.getvalue()


class FakeAPI:
    def __init__(self):
        self.calls = []
        self.fail = False

    def run(self, scene, image, query, state, *parameters):
        self.calls.append((scene, query, copy.deepcopy(state), parameters))
        if self.fail:
            raise RuntimeError('simulated inference failure')
        return RecognitionResult(Image.open(image).convert('RGB'), 'done',
            {'objects': [{'object_id': 1, 'label': 'person', 'bbox': [1, 1, 40, 50],
                          'verification': {'status': 'match'}}],
             'spatial_report': {'person_results': [{'person_id': 1, 'helmet_status': 'present', 'vest_status': 'unknown'}]}},
             {'objects': [1], 'history': ['query']}, scene=scene)


class WorkbenchTests(unittest.TestCase):
    def test_small_object_option_is_saved_and_inherited(self):
        seen=[]
        original=self.api.run
        def run(*args, **kwargs):
            seen.append(kwargs.get('small_objects',False))
            return original(*args)
        self.api.run=run
        ids=self.c.enqueue([('a.png',content())],'general','people',DEFAULT_PROFILE,small_objects=True)
        list(self.c.workspace.execute(ids))
        self.assertEqual(self.c.workspace.tasks[ids[0]]['status'],'success')
        self.c.store.save(self.c.workspace,ids[0])
        records=self.c.store.records()
        self.assertTrue(records[0]['small_objects'])
        follow=self.c.workspace.followup(ids[0],'count')
        list(self.c.workspace.execute(follow))
        self.assertEqual(seen,[True,True])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.api = FakeAPI()
        self.c = ImageWorkbench(self.root/'saved', self.api)

    def tearDown(self):
        self.c.close()
        self.temp.cleanup()

    def run_one(self, scene='general', profile=None):
        ids = self.c.enqueue([('a.png', content())], scene, 'people', profile or DEFAULT_PROFILE)
        list(self.c.workspace.execute(ids))
        return ids[0]

    def test_batch_bad_image_isolated_and_save_explicit(self):
        ids = self.c.enqueue([('a.png', content()), ('bad', b'bad'), ('b.png', content())], 'general', 'people', DEFAULT_PROFILE)
        list(self.c.workspace.execute(ids))
        self.assertEqual([self.c.workspace.tasks[i]['status'] for i in ids], ['success', 'failed', 'success'])
        self.assertEqual(self.c.store.records(), [])
        self.assertTrue(all(call[2] == {} for call in self.api.calls))
        self.assertIn('失败 1', self.c.summary())
        self.c.store.save(self.c.workspace, ids[0])
        self.assertEqual(len(self.c.store.records()), 1)

    def test_cancel_finishes_current_and_cancels_remaining(self):
        ids = self.c.enqueue([('a', content()), ('b', content())], 'general', 'people', DEFAULT_PROFILE)
        gen = self.c.workspace.execute(ids)
        next(gen)
        self.c.workspace.cancel()
        list(gen)
        self.assertEqual([self.c.workspace.tasks[i]['status'] for i in ids], ['success', 'cancelled'])
        self.assertEqual(len(self.api.calls), 1)

    def test_retry_failed_only_does_not_repeat_success(self):
        first = self.run_one()
        self.api.fail = True
        second = self.run_one()
        self.api.fail = False
        list(self.c.workspace.execute([first, second], retry=True))
        self.assertEqual(len(self.api.calls), 3)
        self.assertEqual(self.c.workspace.tasks[second]['status'], 'success')

    def test_snapshot_followup_and_changed_config(self):
        p = copy.deepcopy(DEFAULT_PROFILE)
        identity = self.run_one(profile=p)
        p['checks'].append('workwear')
        self.assertNotIn('workwear', self.c.workspace.tasks[identity]['profile']['checks'])
        ids = self.c.workspace.followup(identity, 'count')
        list(self.c.workspace.execute(ids))
        self.assertEqual(self.api.calls[-1][2]['objects'], [1])
        with self.assertRaises(ValueError):
            self.c.workspace.followup(identity, 'count', p)
        ids = self.c.rerun(identity, 'construction', '', p)
        list(self.c.workspace.execute(ids))
        self.assertEqual(self.api.calls[-1][2], {})
        self.assertEqual(self.c.workspace.tasks[ids[0]]['result']['decision']['status'], 'unknown')

    def test_import_export_review_and_collision(self):
        identity = self.run_one('construction')
        original = copy.deepcopy(self.c.workspace.tasks[identity]['result'])
        self.c.review(identity, [['worker', 2, 2, 50, 55]], [['1', 'present', 'present', 'present', 'vest']], 'checked')
        self.assertEqual(self.c.workspace.tasks[identity]['result'], original)
        self.assertEqual(self.c.workspace.tasks[identity]['reviews'][0]['decision']['status'], 'satisfied')
        self.c.store.save(self.c.workspace, identity)
        archive = self.c.export([identity])
        target = WorkspaceStore(self.root/'restored')
        self.assertEqual(target.import_zip(archive)['imported'], [identity])
        self.assertEqual(target.import_zip(archive)['duplicates'], 1)
        record = target.records()[0]
        self.assertEqual(record, self.c.store.records()[0])
        self.c.review(identity, [['worker', 2, 2, 50, 55]], [], 'revision2')
        self.c.store.save(self.c.workspace, identity)
        conflict = self.c.export([identity])
        result = target.import_zip(conflict)
        self.assertEqual(len(result['imported']), 1)
        self.assertNotEqual(result['imported'][0], identity)
        self.assertEqual(target.import_zip(conflict)['duplicates'], 1)
        new_workspace = ImageWorkspace(self.root/'new', self.api)
        restored = target.load(new_workspace, identity)
        self.assertEqual(new_workspace.tasks[restored]['reviews'][0]['note'], 'checked')
        with self.assertRaises(ValueError):
            new_workspace.followup(restored, 'count')
        target.delete([identity])
        self.assertEqual(len(target.records()), 1)

    def test_zip_paths_and_missing_files_rejected_before_writes(self):
        for names in [('a'*32+'/record.json', '../original.png', 'x/result.png'), ('a'*32+'/record.json',)*3]:
            archive = self.root/'bad.zip'
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                with zipfile.ZipFile(archive, 'w') as z:
                    for name in names:
                        z.writestr(name, '{}')
            with self.assertRaises(ValueError):
                self.c.store.import_zip(archive)
            self.assertEqual(self.c.store.records(), [])

    def test_invalid_import_state_and_checksum_rejected(self):
        identity = self.run_one()
        self.c.store.save(self.c.workspace, identity)
        archive = self.c.export([identity])
        with zipfile.ZipFile(archive) as z:
            files = {n: z.read(n) for n in z.namelist()}
        for corruption in ('status', 'hash'):
            values = dict(files)
            record = json.loads(values[identity+'/record.json'])
            if corruption == 'status':
                record['result']['objects'][0]['status'] = 'invalid'
            else:
                record['image_sha256'] = 'wrong'
            values[identity+'/record.json'] = json.dumps(record).encode()
            bad = self.root/(corruption+'.zip')
            with zipfile.ZipFile(bad, 'w') as z:
                for name, payload in values.items():
                    z.writestr(name, payload)
            with self.assertRaises(ValueError):
                WorkspaceStore(self.root/'clean').import_zip(bad)

    def test_site_migration_and_unsupported_clothing(self):
        legacy = {'version': 1, 'name': 'old', 'rules': [{'name': 'hat', 'query': '检查安全帽', 'min': 1, 'max': None, 'kind': 'helmet'}]}
        p = load_profile(json.dumps(legacy))
        self.assertEqual(p['checks'], ['helmet'])
        self.assertEqual(apply_profile(p, [])['status'], 'unknown')
        p['checks'] = ['workwear']
        people = [{'workwear_status': 'present', 'workwear_style': 'vest'}]
        self.assertEqual(apply_profile(p, people)['status'], 'unknown')
        self.assertEqual(apply_profile(p, people, True)['status'], 'satisfied')
        legacy['rules'][0] = {'name': 'count', 'query': 'people', 'min': 1, 'max': None}
        with self.assertRaises(ValueError):
            load_profile(json.dumps(legacy))

    def test_limits_and_review_validation(self):
        with self.assertRaises(ValueError):
            self.c.enqueue([('a', content())]*21, 'general', 'people', DEFAULT_PROFILE)
        identity = self.run_one()
        with self.assertRaises(ValueError):
            self.c.review(identity, [['x', 0, 0, 90, 50]], [], '')
        with self.assertRaises(ValueError):
            self.c.review(identity, [], [['1', 'invalid', 'unknown', 'unknown', 'vest']], '')

    def test_profiles_roundtrip_copy_and_history_filters(self):
        p = copy.deepcopy(DEFAULT_PROFILE)
        path = self.c.save_profile(p)
        self.assertEqual(self.c.import_profile(path), p)
        p['name'] = 'second'
        self.c.save_profile(p)
        self.assertEqual(len(self.c.profiles()), 2)
        identity = self.run_one('construction')
        self.c.store.save(self.c.workspace, identity)
        self.assertEqual(len(self.c.history('construction', '', 'unknown')), 1)
        self.assertEqual(self.c.history('general'), [])

    def test_model_lock_serializes_distinct_sessions(self):
        from src.execution_context import MODEL_LOCK
        ids = self.c.enqueue([('a', content())], 'general', 'people', DEFAULT_PROFILE)
        entered = threading.Event()
        def worker():
            entered.set()
            list(self.c.workspace.execute(ids))
        with MODEL_LOCK:
            thread = threading.Thread(target=worker)
            thread.start(); self.assertTrue(entered.wait(2))
            self.assertEqual(self.api.calls, [])
        thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(len(self.api.calls), 1)


if __name__ == '__main__':
    unittest.main()
