"""Cached real models on a short synthetic clip, not field tracking accuracy."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parent
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['YOLO_AUTOINSTALL'] = 'false'
os.environ['YOLO_CONFIG_DIR'] = str(ROOT/'.runtime/yolo')
import json
import shutil
import cv2
import torch
torch.set_num_threads(8)
from src.video_workspace import VideoWorkspace
from src.site_profiles import DEFAULT_PROFILE


def main():
    output = ROOT/'outputs/video_workbench_acceptance'
    output.mkdir(parents=True, exist_ok=True)
    frame = cv2.imread(str(ROOT/'data/images/test.jpg'))
    h, w = frame.shape[:2]
    clip = output/'synthetic.avi'
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*'MJPG'), 10, (w, h))
    assert writer.isOpened()
    for _ in range(30):
        writer.write(frame)
    writer.release()
    c = VideoWorkspace(output/'saved')
    c.start(clip, {**DEFAULT_PROFILE, 'checks': ['helmet', 'vest', 'workwear']}, tracking_fps=5, evidence_fps=1, max_seconds=3)
    c.worker.join()
    r = c.snapshot()
    assert r['status'] == 'success', r['error']
    assert r['tracking_calls'] == 15 and len(r['frames']) == 3
    assert all(p['decision']['checks']['workwear'] == 'unknown' for f in r['frames'] for p in f['persons'])
    assert r['frames'][0]['persons'], 'No real tracked people'
    c.review(0, r['frames'][0]['persons'][0]['track_id'], 'unknown', '合成静态片段，仅验证结构。')
    identity = c.save()
    archive = c.export(identity)
    shutil.copyfile(archive, output/'project.zip')
    restored = VideoWorkspace(output/'restored')
    restored.import_project(archive)
    restored.load(identity)
    assert restored.record['reviews'] == c.record['reviews']
    assert restored.record['events'] == c.record['events']
    shutil.copyfile(c.frame_path(2), output/'keyframe.png')
    report = {'real_models': True, 'synthetic_static_video': True, 'cloud_gpu_tested': False,
              'tracking_calls': r['tracking_calls'], 'keyframes': len(r['frames']),
              'tracked_people_per_keyframe': [len(f['persons']) for f in r['frames']],
              'elapsed_seconds': r['elapsed_seconds'], 'tracking_frames_per_wall_second': r['processing_fps'],
              'restored_reviews': len(restored.record['reviews']),
              'note': '不是实际工地视频精度、身份稳定性或实时性能验收。'}
    (output/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    c.close(); restored.close()
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
