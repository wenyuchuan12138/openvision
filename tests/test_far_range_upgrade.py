import base64
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import torch
from PIL import Image

from src.camera_construction import build_live_construction_boxes, project_focus_construction_boxes
from src.camera_detector import CameraDetector, gate_small_candidates, magnify_focus_crop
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
    def test_bent_worker_vest_geometry_accepts_foreshortened_torso(self):
        from src.safety_geometry import equipment_cost

        person = [100, 260, 420, 600]
        torso = [108, 297, 380, 428]
        vest = [116, 282, 353, 533]
        self.assertLess(equipment_cost(person, vest, torso, "vest"), 2)
        self.assertGreaterEqual(equipment_cost(person, [60, 282, 353, 533], torso, "vest"), 2)
        self.assertGreaterEqual(equipment_cost(person, [103, 263, 399, 569], torso, "vest"), 2)

    def test_vest_absence_only_uses_reliable_torso_without_positive_evidence(self):
        from src.vest_absence import add_vest_absence_evidence

        image = Image.new("RGB", (400, 300))
        person = {"bbox": [100, 40, 180, 220]}
        region = {"body": [110, 90, 170, 155], "body_reliable": True}
        audits = [{"person_id": i, "regions": {**region, "body_reliable": i != 3}}
                  for i in (1, 2, 3)]
        verification = {
            1: {"vest": {"status": "unknown", "reason": "no_local_vest_confirmation"}},
            2: {"vest": {"status": "present", "reason": "specialist_detection"}},
            3: {"vest": {"status": "unknown", "reason": "no_local_vest_confirmation"}},
        }

        def score(crops):
            self.assertEqual([crop.size for crop in crops], [(60, 65)])
            return [.9]

        add_vest_absence_evidence(image, [person] * 3, audits, verification, score)
        self.assertEqual([verification[i]["vest"]["status"] for i in (1, 2, 3)],
                         ["absent", "present", "unknown"])
        self.assertTrue(verification[1]["vest"]["explicit_negative"])

    def test_full_frame_helmet_fallback_preserves_local_bare_head_evidence(self):
        image = Image.new("RGB", (400, 300))
        persons = [{"label": "person", "bbox": [100, 100, 150, 220], "score": .9}]

        class PPE:
            def __init__(self, bare_head):
                self.bare_head = bare_head

            def predict(self, crop, conf):
                if crop is image:
                    return [{"label": "helmet", "bbox": [110, 102, 140, 123], "score": .8}]
                if self.bare_head:
                    return [{"label": "head", "bbox": [13, 17, 43, 38], "score": .8}]
                return []

        for bare_head, expected in ((False, "present"), (True, "absent")):
            detections, verification, _ = refine_with_local_ppe(
                image, persons, [], PPE(bare_head), far_range=True)
            report = analyze(detections, [], verification)
            self.assertEqual(report["person_results"][0]["helmet_status"], expected)

    def test_pose_recheck_projects_keypoints_and_rejects_ambiguous_owner(self):
        from src.pose_detector import refine_distant_poses

        image = Image.new("RGB", (800, 600))
        worker = {"bbox": [380, 250, 420, 350]}
        points = [[0, 0] for _ in range(17)]
        for index, point in {5: [244, 223], 6: [268, 223],
                             11: [246, 261], 12: [266, 261]}.items():
            points[index] = point
        tile_pose = {"bbox": [236, 206, 276, 306], "label": "person", "score": .9,
                     "keypoints": points, "keypoint_scores": [.9] * 17}
        rescued = refine_distant_poses(image, [worker], [], lambda _: [tile_pose])
        self.assertEqual(rescued[0]["bbox"], worker["bbox"])
        self.assertEqual(rescued[0]["keypoints"][5], [388, 267])
        self.assertEqual(rescued[0]["keypoints"][0], [0, 0])
        self.assertEqual(refine_distant_poses(image, [worker, dict(worker)], [],
                                              lambda _: [tile_pose]), [])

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
            '5 0.5 0.5 0.2 0.6',   # Person -> 0
            '0 0.5 0.2 0.08 0.08',  # helmet -> 1
            '2 0.5 0.45 0.16 0.22',  # vest -> 2
            '6 0.3 0.2 0.08 0.08',  # no_helmet -> 3 (head)
            '7 0.3 0.2 0.08 0.08',  # no_goggle -> ignored
            '4 0.5 0.2 0.05 0.05',  # goggles -> ignored
        ])
        self.assertEqual([line.split()[0] for line in remapped], ['0', '1', '2', '3'])

        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / 'raw'
            for split in ('train', 'val', 'test'):
                (raw / 'images' / split).mkdir(parents=True)
                (raw / 'labels' / split).mkdir(parents=True)
                Image.new('RGB', (800, 600), (140, 140, 140)).save(raw / 'images' / split / 's1.jpg')
                (raw / 'labels' / split / 's1.txt').write_text('5 0.5 0.5 0.2 0.6\n0 0.5 0.22 0.08 0.10\n', encoding='utf-8')
            (raw / 'data.yaml').write_text(
                'names: {0: helmet, 2: vest, 5: Person, 6: no_helmet, 7: no_goggle}', encoding='utf-8')
            yaml_path, manifest = prepare_far_ppe_dataset(raw, Path(tmp) / 'out', augment_distant_train=True, distant_every=1)
            self.assertTrue(yaml_path.is_file())
            self.assertEqual(manifest['source_class_map'], {0: 1, 2: 2, 5: 0, 6: 3})
            self.assertEqual(manifest['counts']['train'], 1)
            self.assertEqual(manifest['counts']['distant_train_tiles'], 1)
            # Val and test never receive synthetic distant copies
            self.assertEqual(len(list((Path(tmp) / 'out/images/val').glob('*'))), 1)

        base = {'20m': {'sample_count': 10, 'unmatched_predictions': 4, 'height_bins': {
            'far_12_24': {'matched': 2, 'total': 10}, 'mid_far_24_48': {'matched': 3, 'total': 10},
            'medium_48_96': {'matched': 8, 'total': 10}, 'near_ge_96': {'matched': 9, 'total': 10},
        }}}
        self.assertFalse(check_promotion_gate({}, {})["passed"])
        self.assertFalse(check_promotion_gate(base, {})["passed"])
        good = {'20m': {'sample_count': 10, 'unmatched_predictions': 5, 'height_bins': {
            'far_12_24': {'matched': 6, 'total': 10}, 'mid_far_24_48': {'matched': 7, 'total': 10},
            'medium_48_96': {'matched': 8, 'total': 10}, 'near_ge_96': {'matched': 9, 'total': 10},
        }}}
        bad_fp = {'20m': {'sample_count': 10, 'unmatched_predictions': 15, 'height_bins': good['20m']['height_bins']}}
        self.assertTrue(check_promotion_gate(base, good)['passed'])
        self.assertFalse(check_promotion_gate(base, bad_fp)['passed'])
        base['20m']['by_label'] = {'helmet': {'matched': 6, 'total': 10}}
        good['20m']['by_label'] = {'helmet': {'matched': 5, 'total': 10}}
        report = check_promotion_gate(base, good)
        self.assertFalse(report['passed'])
        self.assertIn('label_recall_regressed (helmet', report['reasons'][-1])
        good['20m']['by_label'] = base['20m']['by_label']
        for result in (base, good):
            result['20m']['by_label_height'] = {'helmet': {'far_12_24': {'matched': 2, 'total': 5}}}
        report = check_promotion_gate(base, good)
        self.assertIn('small_helmet_recall_not_improved (2 <= 2)', report['reasons'])
        good['20m']['by_label_height']['helmet']['far_12_24']['matched'] = 3
        self.assertTrue(check_promotion_gate(base, good)['passed'])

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

    def test_studio_adaptive_web_stage_and_focus_strength_ui(self):
        from src.focus_enhancer import FOCUS_STRENGTH_CHOICES
        from src.recognition_api import RecognitionResult
        from src.site_profiles import DEFAULT_PROFILE
        from src.studio import Studio
        import gradio as gr

        self.assertEqual([v for _, v in FOCUS_STRENGTH_CHOICES], ['standard', 'sr_sahi', 'ultra_sr'])
        with gr.Blocks() as cam_ui:
            build_camera_workbench()
        config_dump = json.dumps(cam_ui.config, ensure_ascii=False, default=str)
        self.assertNotIn('远距关注区域', config_dump)
        self.assertNotIn('ov-camera-device', config_dump)
        self.assertNotIn('ov-blank-alert', config_dump)
        self.assertIn('框选区域强度识别', config_dump)
        self.assertIn('开启摄像头', config_dump)
        self.assertIn('ov-pip-btn', config_dump)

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

    def test_swin2sr_super_resolution_and_sahi_greedy_nmm(self):
        from unittest.mock import patch
        from src.focus_enhancer import Swin2SRUpscaler, calculate_ios, enhance_focus_crop, greedy_nmm, sahi_slice_regions

        # 1) SAHI GreedyNMM (IOS) merges split slice fragments without swallowing distinct neighbors
        split_boxes = [
            {'label': 'person', 'bbox': [100.0, 100.0, 118.0, 145.0], 'score': 0.82},
            {'label': 'person', 'bbox': [106.0, 112.0, 124.0, 152.0], 'score': 0.71},  # overlapping seam fragment (IOS > 0.5)
            {'label': 'person', 'bbox': [148.0, 102.0, 168.0, 150.0], 'score': 0.79},  # separate nearby person
        ]
        self.assertGreater(calculate_ios(split_boxes[0]['bbox'], split_boxes[1]['bbox']), 0.5)
        merged_nmm = greedy_nmm(split_boxes, match_threshold=0.5, match_metric='IOS')
        self.assertEqual(len(merged_nmm), 2)
        healed = next(b for b in merged_nmm if b['bbox'][0] < 130)
        self.assertEqual(healed['bbox'], [100.0, 100.0, 124.0, 152.0])

        slices = sahi_slice_regions(1152, 864, slice_size=384, overlap_ratio=0.35, max_slices=20)
        self.assertGreater(len(slices), 4)
        self.assertLessEqual(len(slices), 20)

        # 2) Swin2SRUpscaler trims window_size=8 right/bottom padding for 0-pixel coordinate drift
        upscaler = Swin2SRUpscaler()
        upscaler.device = 'cpu'
        upscaler.processor = lambda img, return_tensors='pt': SimpleNamespace(
            size=img.size, to=lambda dev: {'w': img.width, 'h': img.height}
        )
        upscaler.model = lambda w, h: SimpleNamespace(
            # Simulate Swin2SR padding odd (163, 105) -> (168, 112) * 2 = (336, 224)
            reconstruction=torch.full((1, 3, ((h + 7) // 8) * 16, ((w + 7) // 8) * 16), 0.5)
        )
        sr_out = upscaler.upscale_2x(Image.new('RGB', (163, 105), (90, 100, 110)))
        self.assertEqual(sr_out.size, (326, 210))

        # 4x two-pass neural SR on tiny 100x80 distant box -> target 400x320
        sr_ultra, cfg_u, used_sr = enhance_focus_crop(
            Image.new('RGB', (100, 80), (70, 80, 90)), boost='ultra_sr', upscaler=upscaler
        )
        self.assertTrue(used_sr)
        self.assertEqual(sr_ultra.size, (400, 320))
        self.assertIn('4×超分+SAHI密切片', cfg_u['method_tag'])

        # 3) Classical CLAHE + Unsharp fallback when SR is disabled/offline, plus CameraDetector projection
        with patch.dict('os.environ', {'OPENVISION_DISABLE_SR': '1'}):
            mag_std, _ = magnify_focus_crop(Image.new('RGB', (160, 120), (80, 90, 100)), 'standard')
            self.assertEqual(mag_std.size, (320, 240))  # 2.0x

            det = CameraDetector.__new__(CameraDetector)
            det.image_size = 800
            det.default_classes = ('person', 'cup')
            det.use_fast = False
            det._tile_cursor = 0
            det._recent_subthreshold = []
            det._recent_key = None

            seen_sizes = []
            def stub_grounded(img, targets, conf, shortest_edge=None, longest_edge=1333):
                seen_sizes.append(img.size)
                if img.size == (1000, 500):
                    return [{'label': 'person', 'bbox': [80.0, 120.0, 220.0, 460.0], 'score': 0.91}]
                # 200x100 -> 800x400 at 4.0x ultra_sr, lowered conf
                if img.size == (800, 400) and conf < 0.20:
                    return [{'label': 'person', 'bbox': [400.0, 160.0, 480.0, 360.0], 'score': 0.18}]
                return []

            det._grounded_targets = stub_grounded
            found = det.predict_targets(
                Image.new('RGB', (1000, 500)), ['person'], conf=0.30, far_range=False,
                focus_box=[0.60, 0.20, 0.80, 0.40],
                focus_image=Image.new('RGB', (200, 100)),
                focus_boost='ultra_sr',
            )
            # Full frame (1000, 500) is NOT inferred at all; ONLY the cropped region is recognized!
            self.assertNotIn((1000, 500), seen_sizes)
            self.assertEqual(len(found), 1)
            distant = found[0]
            # Projected: ox=600 + [400..480]*(200/800)=[700..720], oy=100 + [160..360]*(100/400)=[140..190]
            self.assertEqual([round(v, 1) for v in distant['bbox']], [700.0, 140.0, 720.0, 190.0])
            self.assertIn('框选强度识别', distant.get('detail', ''))

    def test_custom_focus_construction_crop_only_and_payload_validation(self):
        import gradio as gr
        import html

        # 1) Construction crop-only mode projects ONLY workers detected inside the cropped region
        focus_boxes = [
            {
                'bbox': [200.0, 100.0, 240.0, 200.0],
                'label': '人员#1 · 穿戴齐全',
                'detail': '安全帽：已佩戴 ｜ 反光背心：已佩戴',
                'score': 0.86,
                'state': 'compliant',
            },
            {
                'bbox': [440.0, 110.0, 470.0, 190.0],
                'label': '人员#2 · 未戴安全帽',
                'detail': '安全帽：未佩戴 ｜ 反光背心：已佩戴',
                'score': 0.81,
                'state': 'violation',
            },
        ]
        projected = project_focus_construction_boxes(
            focus_boxes, [0.60, 0.20, 0.90, 0.50], (1000, 500), (600, 300), 'Swin2SR超分+SAHI切片'
        )
        self.assertEqual(len(projected), 2)
        self.assertEqual(projected[0]['label'], '人员#1 · 穿戴齐全')
        self.assertEqual(projected[0]['bbox'], [700.0, 150.0, 720.0, 200.0])
        self.assertIn('框选强度识别（Swin2SR超分+SAHI切片）', projected[0]['detail'])
        self.assertEqual(projected[1]['label'], '人员#2 · 未戴安全帽')
        self.assertEqual(projected[1]['bbox'], [820.0, 155.0, 835.0, 195.0])

        # 2) Payload validation and received() integration (crop-only status & boxes)
        with self.assertRaises(ValueError):
            unpack_camera_payload(json.dumps({
                'epoch': 'e1', 'seq': 1, 'captured_ms': 10,
                'focus_box': [0.5, 0.5, 0.51, 0.52], 'image': 'x',
            }))
        with self.assertRaises(ValueError):
            unpack_camera_payload(json.dumps({
                'epoch': 'e1', 'seq': 1, 'captured_ms': 10,
                'focus_box': [0.5, 0.4, 0.7, 0.6], 'focus_boost': 'invalid', 'image': 'x',
            }))

        captured_kwargs = {}
        def stub_predict(image, targets, conf, far_range=False, **kwargs):
            captured_kwargs.update(kwargs)
            return [{'label': 'person', 'bbox': [900, 260, 916, 302], 'score': 0.84, 'detail': '框选强度识别（Swin2SR超分+SAHI切片）'}]

        with gr.Blocks():
            callbacks = build_camera_workbench()
        session = CameraSession()
        session.detector = SimpleNamespace(supports_far_range=True, predict_targets=stub_predict)
        session.configure('人')
        packet = json.dumps({
            'epoch': 'focus-sr-1',
            'seq': 2,
            'captured_ms': 2000,
            'focus_box': [0.60, 0.30, 0.78, 0.52],
            'focus_boost': 'sr_sahi',
            'focus_image': _jpeg_data_url((230, 158)),
            'image': _jpeg_data_url((1280, 720)),
        })
        out, msg = callbacks['received'](session, packet, 0.25, FAR_TRANSFER_LABEL)
        decoded = json.loads(html.unescape(out.split('>', 1)[1].rsplit('<', 1)[0]))
        self.assertEqual(captured_kwargs['focus_box'], [0.6, 0.3, 0.78, 0.52])
        self.assertEqual(captured_kwargs['focus_boost'], 'sr_sahi')
        self.assertEqual(captured_kwargs['focus_image'].size, (230, 158))
        self.assertIn('仅框选区域强度识别（Swin2SR超分+SAHI切片）', msg)
        self.assertIn('框选区内：1 个目标', msg)
        self.assertEqual(decoded['boxes'][0]['detail'], '框选强度识别（Swin2SR超分+SAHI切片）')

    def test_door_handle_electric_meter_vocab_context_halo_and_supervision_video(self):
        from unittest.mock import patch
        import cv2
        import numpy as np
        from src.camera_vocabulary import camera_plan, prompts_for
        from src.recognition_api import RecognitionResult
        from src.site_profiles import DEFAULT_PROFILE
        from src.studio import Studio
        from src.supervision_video import H264PreviewWriter, SupervisionBoxSmoother, SupervisionVideoAnnotator

        # 1) Fine-grained architectural & electrical nouns + compound head nouns resolve cleanly
        self.assertEqual(camera_plan('门把手').targets, ['door handle'])
        self.assertEqual(camera_plan('防盗门把手').targets, ['door handle'])
        self.assertEqual(camera_plan('电表').targets, ['electric meter'])
        self.assertEqual(camera_plan('智能电表').targets, ['electric meter'])
        self.assertEqual(camera_plan('配电箱').targets, ['electrical box'])
        all_prompts = prompts_for(['__all__'], ('person', 'cup'))
        self.assertIn('door handle', all_prompts)
        self.assertIn('electric meter', all_prompts)
        self.assertIn('electrical box', all_prompts)

        # 2) Context-halo pass rescues tight focus crops that need surrounding door/wall context
        with patch.dict('os.environ', {'OPENVISION_DISABLE_SR': '1'}):
            det = CameraDetector.__new__(CameraDetector)
            det.image_size = 800
            det.default_classes = ('person', 'cup')
            det.use_fast = False
            det._tile_cursor = 0
            det._recent_subthreshold = []
            det._recent_key = None

            call_count = {'n': 0}
            def context_only_grounded(img, targets, conf, shortest_edge=None, longest_edge=1333):
                call_count['n'] += 1
                # Tight crop (call #1) misses; wider context-halo crop (call #2) sees door + handle!
                if call_count['n'] == 2:
                    cx, cy = img.width * 0.5, img.height * 0.5
                    return [{'label': 'door handle', 'bbox': [cx - 20, cy - 25, cx + 20, cy + 25], 'score': 0.29}]
                return []

            det._grounded_targets = context_only_grounded
            found = det.predict_targets(
                Image.new('RGB', (1000, 600), (140, 120, 100)),
                ['door handle'], conf=0.25, far_range=False,
                focus_box=[0.20, 0.55, 0.30, 0.75],
                focus_image=Image.new('RGB', (100, 120), (140, 120, 100)),
                focus_boost='sr_sahi',
            )
            self.assertEqual(len(found), 1)
            self.assertEqual(found[0]['label'], 'door handle')
            self.assertIn('+上下文', found[0]['detail'])

        # 3) Supervision smoother, trace/corner annotator, and playable H264 preview video in Studio
        smoother = SupervisionBoxSmoother(length=3)
        t1 = smoother.smooth_tracks([{'track_id': '1:1', 'bbox': [100.0, 100.0, 160.0, 220.0], 'score': 0.9}])
        t2 = smoother.smooth_tracks([{'track_id': '1:1', 'bbox': [106.0, 100.0, 166.0, 220.0], 'score': 0.9}])
        # Smoothed coordinate sits between 100 and 106 instead of raw jump
        self.assertGreater(t2[0]['bbox'][0], 100.5)
        self.assertLess(t2[0]['bbox'][0], 105.5)

        annotator = SupervisionVideoAnnotator(trace_length=10)
        rendered = annotator.annotate_pil(
            Image.new('RGB', (320, 240), (40, 50, 60)),
            [{'bbox': [80.0, 50.0, 160.0, 200.0], 'track_id': '1:1', 'status': 'not_satisfied', 'display_label': '#1:1 不符合'}],
            show_traces=True,
        )
        self.assertEqual(rendered.size, (320, 240))

        with tempfile.TemporaryDirectory() as tmp:
            vid_path = Path(tmp) / 'site.avi'
            wr = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*'MJPG'), 10.0, (240, 180))
            for i in range(20):
                fr = np.full((180, 240, 3), 90, dtype=np.uint8)
                cv2.rectangle(fr, (40 + i, 30), (100 + i, 150), (200, 190, 180), -1)
                wr.write(fr)
            wr.release()

            class VideoStubAPI:
                def run(self, scene, path, **kwargs):
                    return RecognitionResult(
                        Image.open(path).convert('RGB'), 'ok',
                        {'spatial_report': {'person_results': [{
                            'person_bbox': [42, 30, 102, 150],
                            'helmet_status': 'present', 'vest_status': 'present',
                        }]}},
                        scene=scene,
                    )

            studio = Studio(Path(tmp) / 'store', VideoStubAPI())
            studio.video.detector = lambda img: [{'label': 'person', 'bbox': [42.0, 30.0, 102.0, 150.0], 'score': 0.92}]
            studio.upload([vid_path])
            studio.start('construction', '', DEFAULT_PROFILE, fps=5, evidence_fps=1, seconds=5)
            studio.video.worker.join(20)
            studio.select(None)
            preview_mp4 = studio.video.preview_video_path()
            self.assertIsNotNone(preview_mp4)
            self.assertTrue(Path(preview_mp4).is_file())
            from app import demo
            players = [component for component in demo.config['components']
                       if component['type'] == 'video' and component['props'].get('label') == '完整标注视频（含全部目标）']
            self.assertEqual(len(players), 1)
            self.assertIn('ovp-stage', studio.web_stage('result'))
            studio.close()


if __name__ == '__main__':
    unittest.main()
