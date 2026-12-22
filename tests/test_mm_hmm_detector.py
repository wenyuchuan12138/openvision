"""Unit tests for V2 Route 2.5 MM-Grounding-DINO (Neural-HMM + s1-POMDP) integration."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from src.camera_detector import CameraDetector
from src.detector import GroundingDINODetector, load_neural_hmm, parse_text_prompt
from src.execution_context import VIDEO_FAST_DETECT
from src.mm_hmm import ActiveWBFResult, DEFAULT_HMM_WEIGHTS_PATH, DecoderTrajectory


class Route25MMGroundingDinoTest(unittest.TestCase):
    def test_parse_text_prompt(self):
        self.assertEqual(parse_text_prompt("person. safety_vest. Person."), ["person", "safety vest"])
        self.assertEqual(parse_text_prompt(["cat", "remote control", "cat"]), ["cat", "remote control"])
        self.assertEqual(parse_text_prompt(""), [])

    def test_load_trained_neural_hmm_checkpoint(self):
        self.assertTrue(DEFAULT_HMM_WEIGHTS_PATH.is_file())
        hmm = load_neural_hmm(device="cpu")
        n_params = sum(p.numel() for p in hmm.parameters())
        self.assertEqual(n_params, 42960)
        beta = float(hmm.get_cal_beta().item())
        self.assertAlmostEqual(beta, 0.2191, places=3)

        # Synthetic 6-layer decoder trajectory forward pass
        B, L, Q, T, D = 1, 6, 12, 8, 256
        traj = DecoderTrajectory(
            layer_logits=torch.randn(B, L, Q, T),
            layer_boxes=torch.rand(B, L, Q, 4).clamp(0.05, 0.95),
            layer_hidden_states=torch.randn(B, L, Q, D),
            init_reference_points=torch.rand(B, Q, 4).clamp(0.05, 0.95),
            text_token_mask=torch.ones(B, T, dtype=torch.bool),
        )
        out = hmm(traj)
        self.assertEqual(tuple(out.state_posteriors.shape), (B, L, Q, 3))
        self.assertEqual(tuple(out.smoothed_posteriors.shape), (B, L, Q, 3))
        self.assertEqual(tuple(out.stabilized_boxes.shape), (B, Q, 4))
        self.assertTrue(torch.allclose(out.state_posteriors.sum(dim=-1), torch.ones(B, L, Q), atol=1e-4))
        self.assertTrue(torch.allclose(out.transition_matrix.sum(dim=-1), torch.ones(3), atol=1e-4))

    def test_predict_image_routes_between_pomdp_and_fast_video_mode(self):
        det = object.__new__(GroundingDINODetector)
        det.enable_pomdp = True
        calls = []

        class FakePOMDP:
            def detect(self, image, text_labels, max_per_image=100):
                calls.append(("pomdp", tuple(text_labels)))
                return ActiveWBFResult(
                    boxes_xyxy_norm=np.array([[0.1, 0.2, 0.5, 0.8]], dtype=np.float32),
                    scores=np.array([0.75], dtype=np.float32),
                    class_ids=np.array([0], dtype=np.int64),
                    evidence_weights_W=np.array([0.85], dtype=np.float32),
                    macro_rois=[],
                    num_views_run=2,
                )

        def fake_fast(image, labels, threshold=0.30, **kwargs):
            calls.append(("fast", tuple(labels)))
            return [{"label": labels[0], "score": 0.62, "bbox": [10.0, 20.0, 50.0, 80.0]}]

        det.pomdp_detector = FakePOMDP()
        det.predict_fast_hmm = fake_fast
        img = Image.new("RGB", (100, 100))

        # Static image -> Route 2.5 POMDP
        res_static = det.predict_image(img, "person. helmet.", threshold=0.30)
        self.assertEqual(calls[-1], ("pomdp", ("person", "helmet")))
        self.assertEqual(len(res_static), 1)
        self.assertEqual(res_static[0]["label"], "person")
        self.assertEqual(res_static[0]["bbox"], [10.0, 20.0, 50.0, 80.0])

        # Video fast context -> 1x Pure Neural-HMM
        token = VIDEO_FAST_DETECT.set(True)
        try:
            res_video = det.predict_image(img, "person. helmet.", threshold=0.30)
        finally:
            VIDEO_FAST_DETECT.reset(token)
        self.assertEqual(calls[-1], ("fast", ("person", "helmet")))
        self.assertEqual(len(res_video), 1)
        self.assertAlmostEqual(res_video[0]["score"], 0.62)

    def test_camera_detector_uses_fast_hmm_when_available(self):
        seen = []

        class FakeTokenizer:
            def __call__(self, text, return_offsets_mapping=False):
                tokens = text.split()
                if return_offsets_mapping:
                    offsets, pos = [], 0
                    for tok in tokens:
                        idx = text.find(tok, pos)
                        offsets.append((idx, idx + len(tok)))
                        pos = idx + len(tok)
                    return {"offset_mapping": offsets}
                return {"input_ids": list(range(len(tokens) + 2))}

        class FakeHMMDetector:
            device = "cpu"
            model = object()
            processor = SimpleNamespace(tokenizer=FakeTokenizer())
            neural_hmm = object()

            def predict_fast_hmm(self, image, labels, threshold=0.30, shortest_edge=None, longest_edge=1333):
                seen.append((tuple(labels), threshold, shortest_edge, longest_edge))
                return [
                    {"label": "cup", "score": 0.72, "bbox": [10.0, 15.0, 60.0, 90.0]},
                    {"label": "person", "score": 0.90, "bbox": [0.0, 0.0, 100.0, 100.0]},
                ]

        cam = CameraDetector(detector=FakeHMMDetector(), use_fast=False)
        img = Image.new("RGB", (200, 200))
        out = cam._grounded_targets(img, ["cup"], conf=0.35, compete_default=False)
        self.assertTrue(seen)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["label"], "cup")
        self.assertAlmostEqual(out[0]["score"], 0.72)

    def test_interactive_preview_trims_uniform_letterbox_and_scales_adaptively(self):
        from src.interactive_preview import detect_uniform_letterbox, interactive_boxes_html

        # Simulated far20m image: solid gray canvas with colorful photo in the center
        canvas = Image.new("RGB", (400, 400), (114, 114, 114))
        rng = np.random.default_rng(7)
        photo = Image.fromarray(rng.integers(20, 240, size=(160, 220, 3), dtype=np.uint8))
        canvas.paste(photo, (90, 120))

        crop = detect_uniform_letterbox(canvas)
        self.assertIsNotNone(crop)
        x1, y1, x2, y2 = crop
        self.assertTrue(88 <= x1 <= 92 and 118 <= y1 <= 122)
        self.assertTrue(308 <= x2 <= 312 and 278 <= y2 <= 282)

        # Normal textured photo must NOT be cropped
        normal = Image.fromarray(rng.integers(20, 240, size=(240, 320, 3), dtype=np.uint8))
        self.assertIsNone(detect_uniform_letterbox(normal))

        rendered = interactive_boxes_html(
            canvas,
            [{"bbox": [110, 140, 160, 220], "label": "人员#1", "state": "compliant"}],
            show_legend=False,
        )
        self.assertIn(".ovp-zoom-chk {display:none!important", rendered)
        self.assertIn("width:min(100%,calc(74vh *", rendered)

    def test_standing_worker_vest_and_helmet_confirmed_by_local_recheck(self):
        from src.local_verifier import refine_with_local_ppe
        from src.spatial_analyzer import analyze_person_safety_by_spatial_relation as analyze

        class EmptySpecialist:
            def predict(self, image, conf, **kwargs):
                return []

        class LocalV2Recheck:
            def predict(self, image, prompt, threshold, text_threshold, small_objects):
                w, h = image.size
                return [
                    {"label": "safety vest", "bbox": [w * 0.18, h * 0.28, w * 0.82, h * 0.65], "score": 0.78},
                    {"label": "hard hat", "bbox": [w * 0.25, h * 0.04, w * 0.75, h * 0.22], "score": 0.81},
                ], image

        # Standing worker (width=70 < 0.72 * height=220) who previously never got local vest recheck
        standing = {"label": "person", "bbox": [100, 50, 170, 270], "score": 0.92}
        refined, verification, _ = refine_with_local_ppe(
            Image.new("RGB", (400, 350)),
            [standing],
            [],
            EmptySpecialist(),
            vest_detector=LocalV2Recheck,
        )
        report = analyze(refined, [], verification)
        self.assertEqual(report["worn_helmet_count"], 1)
        self.assertEqual(report["worn_vest_count"], 1)
        self.assertEqual(report["person_results"][0]["helmet_status"], "present")
        self.assertEqual(report["person_results"][0]["vest_status"], "present")


if __name__ == "__main__":
    unittest.main()
