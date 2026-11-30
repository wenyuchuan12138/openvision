import re
import unittest
from types import SimpleNamespace
import torch
from PIL import Image
from src.camera_detector import CameraDetector, merge_detections
from src.camera_vocabulary import prompts_for


class Processor:
    def tokenizer(self, text, **kwargs):
        spans = [(0, 0)] + [m.span() for m in re.finditer(r'\w+|\.', text)] + [(0, 0)]
        return dict(input_ids=list(range(len(spans))), offset_mapping=spans)

    def __call__(self, images, text, **kwargs):
        class Inputs(dict):
            def to(self, device):
                return self
        return Inputs(text=text)


class Model:
    emit = 'headset'
    confidence = .8

    def __call__(self, text):
        logits = torch.full((1, 2, 256), -20.)
        start = text.find(self.emit)
        if start >= 0:
            for i, (a, b) in enumerate(Processor().tokenizer(text)['offset_mapping']):
                if b > start and a < start+len(self.emit):
                    logits[0, 0, i] = torch.logit(torch.tensor(self.confidence))
        return SimpleNamespace(logits=logits, pred_boxes=torch.tensor([[[.5, .5, .6, .6], [.5, .5, .2, .2]]]))


class GroundedCameraTests(unittest.TestCase):
    def setUp(self):
        self.model = Model()
        self.detector = CameraDetector(SimpleNamespace(model=self.model, processor=Processor(), device='cpu'))
        self.image = Image.new('RGB', (100, 50))

    def test_exact_phrase_label_retarget_and_threshold(self):
        found = self.detector.predict_targets(self.image, ['headphones'], .25)
        self.assertEqual([d['label'] for d in found], ['headphones'])
        self.assertAlmostEqual(found[0]['bbox'][0], 20, places=4)
        self.assertEqual(self.detector.predict_targets(self.image, ['pen'], .25), [])
        self.model.emit = 'person'
        self.assertEqual(self.detector.predict_targets(self.image, ['headphones'], .25), [],
                         'Competing context categories must not become requested detections')
        self.model.emit = 'computer mouse'
        self.assertEqual(self.detector.predict_targets(self.image, ['mouse'], .25)[0]['label'], 'mouse')
        self.model.confidence = .1
        self.assertEqual(self.detector.predict_targets(self.image, ['mouse'], .25), [])

    def test_all_labels_survive_token_bounding(self):
        labels = tuple(prompts_for(['__all__'], self.detector.default_classes))
        batches = self.detector._batches(labels)
        self.assertEqual([label for group, _, _ in batches for label in group], list(labels))
        for group, text, spans in batches:
            self.assertLessEqual(len(self.detector.processor.tokenizer(text)['input_ids']), 200)
            self.assertTrue(all(spans))
        with self.assertRaises(ValueError):
            self.detector._batches(('word '*210,))

    def test_unlisted_noun_uses_same_model_path(self):
        self.model.emit = 'stapler'
        self.assertEqual(self.detector.predict_targets(self.image, ['stapler'], .25)[0]['label'], 'stapler')

    def test_supplementation_is_category_independent(self):
        primary = [dict(label='mouse',bbox=[0,0,20,20],score=.6)]
        supplementary = [dict(label='cup',bbox=[0,0,20,20],score=.9),
                         dict(label='chair',bbox=[30,30,60,60],score=.8),
                         dict(label='chair',bbox=[31,31,61,61],score=.7)]
        self.assertEqual([d['label'] for d in merge_detections(primary,supplementary)],['mouse','chair'])
        self.assertEqual(primary,[dict(label='mouse',bbox=[0,0,20,20],score=.6)])
