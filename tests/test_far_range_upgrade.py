import base64
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import torch
from PIL import Image

from src.camera_construction import build_live_construction_boxes
from src.camera_detector import CameraDetector, gate_small_candidates
from src.camera_workbench import (
    FAR_TRANSFER_LABEL,
    CameraSession,
    build_camera_workbench,
    decode_camera_frame,
    unpack_camera_payload,
)
from src.far_ppe_trainer import check_promotion_gate, prepare_far_ppe_dataset, remap_yolo_label_lines
from src.local_verifier import build_distant_context_windows, refine_with_local_ppe
from src.spatial_analyzer import analyze_person_safety_by_spatial_relation as analyze


def _jpeg_data_url(size):
    buf = io.BytesIO()
    Image.new('RGB', size, (90, 110, 130)).save(buf, format='JPEG', quality=85)
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')


class FarRangeUpgradeTests(unittest.TestCase):
    def test_far_transfer_and_roi_payload_limits(self):
        import gradio as gr
        import html
        with gr.Blocks():
            callbacks = build_camera_workbench()
        session = CameraSession()
        session.detector = SimpleNamespace(
            supports_far_range=True,
            predict_targets=lambda image, targets, conf, far_range=False: [
                {'label': 'person', 'bbox': [1200, 400, 1230, 510], 'score': 0.82}
            ] if far_range else [],
        )
        session.configure('人')
        packet = json.dumps({
            'epoch': 'far-1',
            'seq': 1,
            'captured_ms': 1000,
            'roi': [0.25, 0.20, 0.75, 0.80],
            'image': _jpeg_data_url((1600, 900)),
        })
        out, msg = callbacks['received'](session, packet, 0.25, FAR_TRANSFER_LABEL)
        decoded = json.loads(html.unescape(out.split('>', 1)[1].rsplit('<', 1)[0]))
        self.assertEqual((decoded['width'], decoded['height']), (1600, 900))
        self.assertEqual(decoded['roi'], [0.25, 0.20, 0.75, 0.80])
        self.assertEqual(len(decoded['boxes']), 1)
        self.assertIn('最小框 30×110 px', msg)
        with self.assertRaises(ValueError):
            unpack_camera_payload(json.dumps({
                'epoch': 'bad', 'seq': 1, 'captured_ms': 1, 'roi': [0.8, 0.2, 0.3, 0.9], 'image': 'x'
            }))
        # Default 960x720 limit remains enforced when max_size is not widened.
        with self.assertRaises(ValueError):
            decode_camera_frame(_jpeg_data_url((1280, 720)))
        self.assertEqual(decode_camera_frame(_jpeg_data_url((1600, 900)), max_size=(1920, 1080)).size, (1600, 900))

    def test_resolution_guardrail_prevents_false_absence_on_tiny_distant_person(self):
        # 30px tall distant person (head ~14x14 or 8x10) without helmet match -> distance_or_resolution_insufficient
        tiny_person = {'label': 'person', 'bbox': [500, 300, 510, 330], 'score': 0.75}
        fake_negative = {1: {'helmet': {'status': 'absent', 'visible': True, 'explicit_negative': True}}}
        report = analyze([tiny_person], [], fake_negative)
        p0 = report['person_results'][0]
        self.assertEqual(p0['helmet_status'], 'unknown')
        self.assertEqual(p0['helmet_reason'], 'distance_or_resolution_insufficient')
        self.assertEqual(report['missing_helmet_person_count'], 0)
        self.assertIn('像素过小·待复核', p0['risks'][0])
        boxes = build_live_construction_boxes({'detections': [tiny_person], 'spatial_report': report})
        self.assertEqual(boxes[0]['state'], 'uncertain')
        self.assertIn('像素过小待复核', boxes[0]['label'])

    def test_distant_context_windows_group_nearby_workers_and_confirm_ppe(self):
        persons = [
            {'label': 'person', 'bbox': [600, 400, 626, 490], 'score': 0.8},
            {'label': 'person', 'bbox': [650, 405, 676, 495], 'score': 0.8},
            {'label': 'person', 'bbox': [100, 100, 260, 560], 'score': 0.9},  # near worker -> not in distant window
        ]
        windows = build_distant_context_windows(persons, (1920, 1080), window_size=352)
        self.assertEqual(len(windows), 1)
        self.assertEqual(sorted(windows[0]['person_indices']), [0, 1])

        wx1, wy1, _, _ = windows[0]['crop_box']
        class ContextPPE:
            calls = []
            def predict(self, image, conf=0.3):
                self.calls.append(image.size)
                if image.size == (352, 352):
                    return [
                        {'label': 'helmet', 'bbox': [605 - wx1, 396 - wy1, 622 - wx1, 414 - wy1], 'score': 0.72, 'source': 'FarPPE'},
                        {'label': 'safety vest', 'bbox': [602 - wx1, 422 - wy1, 624 - wx1, 462 - wy1], 'score': 0.76, 'source': 'FarPPE'},
                        {'label': 'head', 'bbox': [655 - wx1, 398 - wy1, 672 - wx1, 416 - wy1], 'score': 0.81, 'source': 'FarPPE'},
                    ]
                return []

        ppe = ContextPPE()
        refined, verification, audit = refine_with_local_ppe(
            Image.new('RGB', (1920, 1080)), persons[:2], [], ppe, threshold=0.25, far_range=True
        )
        # Only 1 full-frame + 1 shared 352x352 context crop (instead of 2 tiny stretched crops)
        self.assertEqual(ppe.calls, [(1920, 1080), (352, 352)])
        self.assertEqual(len(audit['context_windows']), 1)
        report = analyze(refined, [], verification)
        self.assertEqual(report['worn_helmet_count'], 1)
        self.assertEqual(report['worn_vest_count'], 1)
        self.assertEqual(report['missing_helmet_person_count'], 1)

    def test_camera_detector_round_robin_tiles_and_small_candidate_gate(self):
        # Single weak sub-threshold detection is blocked; dual-model or temporal agreement passes.
        weak_g = [{'label': 'cup', 'bbox': [100, 100, 118, 122], 'score': 0.21}]
        gated, mem = gate_small_candidates(weak_g, [], conf=0.25)
        self.assertEqual(gated, [])
        gated2, _ = gate_small_candidates(weak_g, [], conf=0.25, previous_candidates=mem)
        self.assertEqual(len(gated2), 1)

        # Round-robin tile cursor advances across HD image regions.
        class DummyProc:
            def tokenizer(self, text, **kw):
                import re
                spans = [(0, 0)] + [m.span() for m in re.finditer(r'\w+|\.', text)] + [(0, 0)]
                return {'input_ids': list(range(len(spans))), 'offset_mapping': spans}
            def __call__(self, images, text, **kw):
                class Inp(dict):
                    def to(self, d): return self
                return Inp(text=text, size=images.size)

        seen_sizes = []
        class DummyModel:
            def __call__(self, text, size):
                seen_sizes.append(size)
                logits = torch.full((1, 1, 256), -20.)
                return SimpleNamespace(logits=logits, pred_boxes=torch.tensor([[[.5, .5, .1, .1]]]))

        det = CameraDetector(SimpleNamespace(model=DummyModel(), processor=DummyProc(), device='cpu'))
        big = Image.new('RGB', (1600, 900))
        det.predict_targets(big, ['cup'], 0.25, far_range=True, tiles_per_step=2)
        self.assertIn((1600, 900), seen_sizes)
        self.assertIn((640, 640), seen_sizes)
        self.assertGreater(det._tile_cursor, 0)

    def test_far_ppe_dataset_remap_and_promotion_gate(self):
        remapped = remap_yolo_label_lines([
            '6 0.5 0.5 0.2 0.6',   # Person -> 0
            '0 0.5 0.2 0.08 0.08',  # helmet -> 1
            '2 0.5 0.45 0.16 0.22',  # vest -> 2
            '7 0.3 0.2 0.08 0.08',  # no_helmet -> 3 (head)
            '4 0.5 0.2 0.05 0.05',  # goggles -> ignored
        ])
        self.assertEqual([line.split()[0] for line in remapped], ['0', '1', '2', '3'])

        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / 'raw'
            for split in ('train', 'val', 'test'):
                (raw / 'images' / split).mkdir(parents=True)
                (raw / 'labels' / split).mkdir(parents=True)
                Image.new('RGB', (800, 600), (140, 140, 140)).save(raw / 'images' / split / 's1.jpg')
                (raw / 'labels' / split / 's1.txt').write_text('6 0.5 0.5 0.2 0.6\n0 0.5 0.22 0.08 0.10\n', encoding='utf-8')
            yaml_path, manifest = prepare_far_ppe_dataset(raw, Path(tmp) / 'out', augment_distant_train=True, distant_every=1)
            self.assertTrue(yaml_path.is_file())
            self.assertEqual(manifest['counts']['train'], 1)
            self.assertEqual(manifest['counts']['distant_train_tiles'], 1)
            # Val and test never receive synthetic distant copies
            self.assertEqual(len(list((Path(tmp) / 'out/images/val').glob('*'))), 1)

        base = {'20m': {'sample_count': 10, 'unmatched_predictions': 4, 'height_bins': {
            'far_12_24': {'matched': 2, 'total': 10}, 'mid_far_24_48': {'matched': 3, 'total': 10},
            'medium_48_96': {'matched': 8, 'total': 10}, 'near_ge_96': {'matched': 9, 'total': 10},
        }}}
        good = {'20m': {'sample_count': 10, 'unmatched_predictions': 5, 'height_bins': {
            'far_12_24': {'matched': 6, 'total': 10}, 'mid_far_24_48': {'matched': 7, 'total': 10},
            'medium_48_96': {'matched': 8, 'total': 10}, 'near_ge_96': {'matched': 9, 'total': 10},
        }}}
        bad_fp = {'20m': {'sample_count': 10, 'unmatched_predictions': 15, 'height_bins': good['20m']['height_bins']}}
        self.assertTrue(check_promotion_gate(base, good)['passed'])
        self.assertFalse(check_promotion_gate(base, bad_fp)['passed'])

    def test_single_person_box_merging_and_hover_preview_without_text_clutter(self):
        from src.interactive_preview import interactive_boxes_html
        from src.visualizer import draw_detections

        detections = [
            {'label': 'person', 'bbox': [100, 100, 124, 152], 'score': 0.88},
            {'label': 'helmet', 'bbox': [106, 98, 118, 110], 'score': 0.81},
            {'label': 'safety vest', 'bbox': [103, 115, 121, 136], 'score': 0.84},
        ]
        report = analyze(detections)
        boxes = build_live_construction_boxes({'detections': detections, 'spatial_report': report})
        # Matched helmet & vest are merged into the single person box instead of 3 stacked boxes.
        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0]['state'], 'compliant')
        self.assertIn('安全帽：已佩戴', boxes[0]['detail'])
        self.assertIn('反光背心：已佩戴', boxes[0]['detail'])

        # Small box (<68x56) draws border at (100, 100) without dark #17212B text banner above it.
        canvas = Image.new('RGB', (300, 300), (255, 255, 255))
        rendered = draw_detections(canvas, detections, spatial_report=report)
        self.assertNotEqual(rendered.getpixel((100, 100)), (255, 255, 255))
        self.assertEqual(rendered.getpixel((104, 88)), (255, 255, 255))

        preview = interactive_boxes_html(canvas, boxes, title='远距测试', crop_region=(80, 80, 200, 200))
        self.assertIn('ovp-tip', preview)
        self.assertIn('ovp-zoom-chk', preview)
        self.assertNotIn(':focus .ovp-tip', preview)  # Tooltip hides immediately when mouse leaves
        self.assertIn('安全帽：已佩戴', preview)
        self.assertIn('24×52 px', preview)

    def test_studio_adaptive_web_stage_and_full_frame_focus_zone(self):
        from src.camera_workbench import FOCUS_ZONES
        from src.recognition_api import RecognitionResult
        from src.site_profiles import DEFAULT_PROFILE
        from src.studio import Studio

        self.assertEqual(FOCUS_ZONES['全画面远距增强（1:1 原画全幅）'], [0.0, 0.0, 1.0, 1.0])

        class StubAPI:
            def run(self, scene, image, query='', state=None, *args, **kwargs):
                return RecognitionResult(
                    Image.open(image).convert('RGB'),
                    '识别完成',
                    {'objects': [{'object_id': 1, 'label': 'person', 'bbox': [5, 6, 35, 76], 'score': 0.91}]},
                    scene=scene,
                )

        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / 'site.png'
            Image.new('RGB', (120, 90), (200, 210, 220)).save(img_path)
            studio = Studio(Path(tmp) / 'store', StubAPI())
            studio.upload([img_path])
            studio.start('general', '框出所有人', DEFAULT_PROFILE)
            studio.worker.join(10)
            studio.select(None)
            stage_result = studio.web_stage('result')
            stage_orig = studio.web_stage('original')
            self.assertIn('ovp-zoom-chk', stage_result)
            self.assertIn('#1 person', stage_result)
            self.assertIn('30×70 px', stage_result)
            self.assertNotIn('ovp-box"', stage_orig)
            studio.close()


if __name__ == '__main__':
    unittest.main()
