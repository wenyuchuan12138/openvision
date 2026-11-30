import unittest
from src.camera_vocabulary import camera_plan, prompts_for, canonical_label


class VocabularyTests(unittest.TestCase):
    def test_cups_and_tools_are_nouns_not_conditions(self):
        self.assertEqual(camera_plan('请持续识别杯子和笔').targets, ['cup', 'pen'])
        self.assertEqual(camera_plan('安全帽、扳手').targets, ['helmet', 'wrench'])
        self.assertEqual(camera_plan('实时识别所有物体').targets, ['__all__'])
        self.assertIn('thermos', prompts_for(['cup']))
        self.assertNotIn('vase', prompts_for(['cup']))
        self.assertEqual(camera_plan('红色杯子').attributes, ['red'])
        with self.assertRaises(ValueError):
            camera_plan('没有戴安全帽的人')

    def test_general_nouns_mixed_languages_and_specific_labels(self):
        for query, targets in [('钥匙、钱包',['key','wallet']), ('螺丝刀, hammer',['screwdriver','hammer']),
                               ('眼镜和手机',['eyeglasses','cell phone']), ('desk lamp',['desk lamp']),
                               ('baseball bat',['baseball bat']), ('computer mouse',['computer mouse'])]:
            self.assertEqual(camera_plan(query).targets, targets)
        self.assertEqual(canonical_label('mug',['cup','mug']),'mug')
        self.assertEqual(canonical_label('thermos',['cup']),'cup')
        self.assertEqual(camera_plan('红色杯子').attributes,['red'])
