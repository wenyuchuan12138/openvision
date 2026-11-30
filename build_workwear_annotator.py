"""Build a standalone local garment annotator; no image upload or server needed."""
import argparse
import base64
import json
from pathlib import Path


def build(manifest, root, output):
    data = json.loads(Path(manifest).read_text(encoding='utf-8-sig'))
    root = Path(root).resolve()
    selected = [s for s in data['samples'] if s['review_status'] == 'approved']
    if not selected:
        raise ValueError('no approved samples')
    for row in selected:
        path = (root / row['path']).resolve()
        if not path.is_relative_to(root):
            raise ValueError('image outside root')
        row['preview'] = 'data:image/jpeg;base64,' + base64.b64encode(path.read_bytes()).decode()
    template = Path(__file__).with_name('deployment').joinpath('workwear_annotator.html').read_text(encoding='utf-8')
    payload = json.dumps(selected, ensure_ascii=False).replace('<', '\\u003c')
    Path(output).write_text(template.replace('__SAMPLES__', payload), encoding='utf-8')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('manifest')
    p.add_argument('--root', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    build(a.manifest, a.root, a.output)
