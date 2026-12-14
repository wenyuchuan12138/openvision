import tempfile
import unittest
import zipfile
from pathlib import Path

from PIL import Image

from src.review_samples import collect_sample, export_samples, load_sample
from src.studio import Studio
from src.video_search import search_video


class EvidenceTests(unittest.TestCase):
    def test_query(self):
        car = dict(label="car", track_id="1:3")
        frames = [dict(time=t, objects=[car]) for t in (1, 10, 30, 31)]
        summary, choices = search_video(dict(id="v", frames=frames), "第10秒到30秒有几辆汽车？")
        self.assertEqual([key for _, key in choices], ["v|1|1:3", "v|2|1:3"])
        self.assertIn("1 条轨迹", summary)
        with self.assertRaises(ValueError):
            search_video(dict(id="v", frames=frames), "蓝色汽车")

    def test_construction(self):
        frames = [dict(time=i, persons=[dict(track_id="1:1", decision=dict(checks={"helmet": value}))])
                  for i, value in enumerate(["unknown", "not_satisfied", "satisfied"])]
        _, choices = search_video(dict(id="v", frames=frames), "找出没有戴安全帽的人")
        self.assertEqual([key for _, key in choices], ["v|1|1:1"])

    def test_sample(self):
        with tempfile.TemporaryDirectory() as root:
            ctrl = Studio(Path(root))
            try:
                ctrl.kind = "video"
                ctrl.selected = "0"
                folder = ctrl.video.directory / "v"
                folder.mkdir()
                Image.new("RGB", (100, 100)).save(folder / "a.png")
                frame = dict(time=1, original="a.png", persons=[dict(bbox=[0, 0, 100, 100])])
                ctrl.video.record = dict(id="v", frames=[frame])
                _, rows, key, _ = load_sample(ctrl)
                collect_sample(ctrl, key, rows)
                collect_sample(ctrl, key, [["安全帽", 0, 0, 50, 50]])
                with zipfile.ZipFile(export_samples(ctrl)) as archive:
                    labels = [n for n in archive.namelist() if n.endswith(".txt") and n.startswith("labels/")]
                    self.assertEqual(len(labels), 1)
                    self.assertEqual(archive.read(labels[0]), b"1 0.25 0.25 0.5 0.5\n")
                with self.assertRaises(ValueError):
                    collect_sample(ctrl, key, [["cat", -1, 0, 5, 5]])
            finally:
                ctrl.close()
