"""Real cached model regression through the new workspace, including restore."""
import os
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['YOLO_AUTOINSTALL'] = 'false'
import json
from pathlib import Path
import torch
torch.set_num_threads(8)
from src.image_workbench import ImageWorkbench
from src.site_profiles import DEFAULT_PROFILE
from src.workspace_store import WorkspaceStore


def main():
    root = Path(__file__).resolve().parent
    output = root/'outputs/image_workbench_acceptance'
    output.mkdir(parents=True, exist_ok=True)
    c = ImageWorkbench(output/'saved')
    results = []
    cases = [('cats', root/'data/evaluation_general/cats.png', 'general', '框出所有猫', 2),
             ('remotes', root/'data/evaluation_general/cats.png', 'general', '框出遥控器', 2),
             ('people', root/'data/images/test.jpg', 'general', '框出所有人', 6)]
    for name, path, scene, query, expected in cases:
        c.enqueue([(path.name, path.read_bytes())], scene, query, DEFAULT_PROFILE)
        list(c.workspace.execute(c.ids))
        task = c.workspace.tasks[c.ids[0]]
        assert task['status'] == 'success', task['error']
        assert task['result']['raw_details']['matched_count'] == expected
        c.workspace.render(task['id']).save(output/(name+'.png'))
        c.store.save(c.workspace, task['id'])
        results.append({'case': name, 'count': expected, 'status': task['status']})
        if name == 'cats':
            c.ids = c.workspace.followup(task['id'], '只保留左边的')
            list(c.workspace.execute(c.ids))
            follow = c.workspace.tasks[c.ids[0]]
            assert follow['status'] == 'success', follow['error']
            assert follow['result']['raw_details']['matched_count'] == 1
        print(name, 'PASSED', flush=True)
    before = set((root/'outputs/runs').glob('*'))
    path = root/'data/images/test.jpg'
    c.enqueue([(path.name, path.read_bytes())], 'construction', '', {**DEFAULT_PROFILE, 'checks': ['helmet', 'vest', 'workwear']})
    list(c.workspace.execute(c.ids))
    task = c.workspace.tasks[c.ids[0]]
    assert task['status'] == 'success', task['error']
    people = task['result']['persons']
    counts = (len(people), sum(p['helmet_status'] == 'present' for p in people), sum(p['vest_status'] == 'present' for p in people))
    assert counts == (6, 4, 3), counts
    assert task['result']['decision']['checks'][-1]['status'] == 'unknown'
    assert set((root/'outputs/runs').glob('*')) == before, 'temporary task leaked into legacy permanent outputs'
    c.workspace.render(task['id']).save(output/'construction.png')
    c.store.save(c.workspace, task['id'])
    ids = [r['id'] for r in c.store.records()]
    bundle = c.store.export(ids, output/'project.zip')
    restored = WorkspaceStore(output/'restored')
    imported = restored.import_zip(bundle)
    assert len(imported['imported']) == len(ids)
    assert restored.import_zip(bundle)['duplicates'] == len(ids)
    report = {'general': results, 'construction_counts': counts, 'restored_records': len(ids),
              'real_models': True, 'cloud_gpu_tested': False, 'scope': 'structure regression, not new model accuracy'}
    (output/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    c.close()
    print('WORKBENCH REAL MODEL REGRESSION PASSED', flush=True)


if __name__ == '__main__':
    main()
