import unittest
from PIL import Image
from src.far_range_benchmark import (
    evaluate_by_pixel_height,
    expected_pixel_height,
    height_bin_name,
    pixels_per_meter,
    simulate_distance_frame,
)


class FarRangeBenchmarkTests(unittest.TestCase):
    def test_optical_projection_20m_720p_vs_1080p(self):
        ppm_720 = pixels_per_meter(20.0, width_px=1280, hfov_deg=70.0)
        ppm_1080 = pixels_per_meter(20.0, width_px=1920, hfov_deg=70.0)
        self.assertAlmostEqual(ppm_1080 / ppm_720, 1.5, places=4)
        helmet_720 = expected_pixel_height('helmet', 20.0, width_px=1280, hfov_deg=70.0)
        helmet_1080 = expected_pixel_height('helmet', 20.0, width_px=1920, hfov_deg=70.0)
        person_1080 = expected_pixel_height('person', 20.0, width_px=1920, hfov_deg=70.0)
        self.assertTrue(9.0 <= helmet_720 <= 12.5)
        self.assertTrue(14.0 <= helmet_1080 <= 18.5)
        self.assertTrue(105.0 <= person_1080 <= 130.0)

    def test_simulate_distance_projects_person_to_expected_height(self):
        img = Image.new('RGB', (400, 600), (200, 200, 200))
        refs = [
            {'label': 'person', 'bbox': [100, 50, 220, 550]},
            {'label': 'helmet', 'bbox': [135, 45, 185, 115]},
        ]
        canvas, projected, meta = simulate_distance_frame(img, refs, 20.0, canvas_size=(1920, 1080))
        self.assertEqual(canvas.size, (1920, 1080))
        self.assertEqual(len(projected), 2)
        person_h = projected[0]['bbox'][3] - projected[0]['bbox'][1]
        self.assertAlmostEqual(person_h, expected_pixel_height('person', 20.0, 1920), delta=2.0)
        self.assertEqual(projected[1]['bin'], height_bin_name(projected[1]['height_px']))
        self.assertGreater(meta['scale'], 0)

    def test_height_binned_evaluation_and_false_positives(self):
        samples = [
            {
                'references': [
                    {'label': 'helmet', 'bbox': [10, 10, 20, 20]},    # 10px -> tiny_lt_12 (miss)
                    {'label': 'helmet', 'bbox': [50, 50, 68, 68]},    # 18px -> far_12_24 (hit)
                    {'label': 'person', 'bbox': [100, 100, 135, 210]},  # 110px -> near_ge_96 (hit)
                ],
                'predictions': [
                    {'label': 'helmet', 'bbox': [51, 50, 68, 68], 'score': 0.8},
                    {'label': 'person', 'bbox': [100, 102, 135, 210], 'score': 0.9},
                    {'label': 'helmet', 'bbox': [300, 300, 320, 320], 'score': 0.4},  # FP
                ],
                'latency_ms': 120.0,
            }
        ]
        summary = evaluate_by_pixel_height(samples)
        self.assertEqual(summary['matched_total'], 2)
        self.assertEqual(summary['reference_total'], 3)
        self.assertEqual(summary['unmatched_predictions'], 1)
        self.assertEqual(summary['height_bins']['tiny_lt_12']['recall'], 0.0)
        self.assertEqual(summary['height_bins']['far_12_24']['recall'], 1.0)
        self.assertEqual(summary['height_bins']['near_ge_96']['recall'], 1.0)


if __name__ == '__main__':
    unittest.main()
