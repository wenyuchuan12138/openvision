import unittest
from src.workwear_evaluation import evaluate_crops


class CropEvaluationTests(unittest.TestCase):
    def test_unknown_and_missing_cannot_inflate_recall(self):
        truth = [dict(id='a', workwear='present', visible_region='sleeve'),
                 dict(id='b', workwear='present'), dict(id='c', workwear='absent'),
                 dict(id='d', workwear='unknown')]
        report = evaluate_crops(truth, {'a': 'present', 'c': 'present', 'd': 'present'})
        overall = report['groups']['overall']
        self.assertEqual(overall['precision'], .5)
        self.assertEqual(overall['recall'], .5)
        self.assertEqual(overall['evaluated'], 3)
        self.assertEqual(overall['unknown_rate'], 1/3)
        self.assertEqual(report['groups']['region:sleeve']['recall'], 1)

    def test_invalid_ids_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_crops([dict(id='a', workwear='present')], {'b': 'present'})
        with self.assertRaises(ValueError):
            evaluate_crops([dict(id='a', workwear='present')]*2, {})

    def test_no_ground_truth_is_not_perfect_score(self):
        report = evaluate_crops([dict(id='a', workwear='unknown')], {})
        self.assertIsNone(report['groups']['overall']['recall'])


if __name__ == '__main__':
    unittest.main()
