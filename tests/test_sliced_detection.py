import unittest
from PIL import Image
from src.sliced_detection import sliced_predict, tile_regions, resolve_prompt_label, merge_slice_detections


class SlicedDetectionTests(unittest.TestCase):
    def test_crop_cannot_replace_existing_full_scene_object(self):
        original = dict(label='chair', score=.4, bbox=[10, 10, 90, 90])
        fragment = dict(label='chair', score=.9, bbox=[20, 20, 60, 60])
        found = merge_slice_detections([fragment], primary=[original])
        self.assertEqual(found, [original])

    def test_contained_duplicate_and_adjacent_objects(self):
        boxes = [dict(label='phone', score=.9, bbox=[10, 10, 30, 40]),
                 dict(label='phone', score=.7, bbox=[12, 12, 20, 25]),
                 dict(label='phone', score=.8, bbox=[28, 10, 48, 40]),
                 dict(label='hand', score=.8, bbox=[10, 10, 30, 40])]
        found = merge_slice_detections(boxes)
        self.assertEqual(len(found), 3)
        self.assertEqual(sum(d['label']=='phone' for d in found), 2)

    def test_label_resolution_requires_unique_whole_words(self):
        self.assertEqual(resolve_prompt_label('phone', 'cell phone. person.'), 'cell phone')
        self.assertEqual(resolve_prompt_label('car', 'red car. blue car.'), 'car')
        self.assertEqual(resolve_prompt_label('phone', 'headphones.'), 'phone')
        self.assertEqual(resolve_prompt_label('car', 'car. toy car.'), 'car')
        self.assertEqual(resolve_prompt_label('', 'cell phone.'), '')

    def test_actual_crop_coordinates_and_duplicate_merge(self):
        image = Image.new('RGB', (160, 100))
        for x in range(65, 75):
            for y in range(35, 45):
                image.putpixel((x, y), (255, 0, 0))
        calls = []
        def detect(crop):
            calls.append(crop.size)
            if crop.width > 100:  # Simulate a tiny target missed in full view.
                return []
            points = [(x, y) for y in range(crop.height) for x in range(crop.width)
                      if crop.getpixel((x, y)) == (255, 0, 0)]
            if not points:
                return []
            xs, ys = zip(*points)
            return [dict(label='object', score=.8,
                         bbox=[min(xs), min(ys), max(xs)+1, max(ys)+1])]
        found = sliced_predict(image, detect, size=100)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]['bbox'], [65, 35, 75, 45])
        self.assertEqual(calls, [(160, 100), (100, 100), (100, 100)])

    def test_internal_fragments_are_filtered_but_full_context_kept(self):
        def detect(image):
            return [dict(label='object', score=.8, bbox=[0, 10, image.width, 50])]
        found = sliced_predict(Image.new('RGB', (160, 100)), detect, size=100)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]['bbox'], [0, 10, 160, 50])

    def test_small_input_runs_once_and_budget_fails_before_inference(self):
        calls = []
        def detect(image):
            calls.append(image.size)
            return []
        sliced_predict(Image.new('RGB', (80, 60)), detect, size=100)
        self.assertEqual(calls, [(80, 60)])
        with self.assertRaises(ValueError):
            sliced_predict(Image.new('RGB', (2000, 1000)), detect, size=100)
        self.assertEqual(calls, [(80, 60)])

    def test_regions_cover_all_edges_without_gaps(self):
        regions = tile_regions(1919, 1081)
        for y in range(1081):
            intervals = sorted((x1, x2) for x1, y1, x2, y2 in regions if y1 <= y < y2)
            end = 0
            for start, stop in intervals:
                self.assertLessEqual(start, end)
                end = max(end, stop)
            self.assertEqual(end, 1919)


if __name__ == '__main__':
    unittest.main()
