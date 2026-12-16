"""Run after Colab model setup with %run tests/colab_video_language.py."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from PIL import Image, ImageOps

from src.video_search import search_video


def check_motion():
    frames = [dict(time=i, persons=[
        dict(track_id="1:1", bbox=[x, 0, x+20, 40]),
        dict(track_id="1:2", bbox=[90-x, 0, 110-x, 40])])
        for i, x in enumerate([10, 25, 40, 25, 10])]
    record = dict(id="motion", frames=frames)
    video = SimpleNamespace(record=record, active=False)
    for question, track in [("帮我跟住往右走的那个师傅", "1:1"), ("盯住向左移动的工人", "1:2"),
                            ("跟住先往左走然后掉头往右走的工人", "1:2"),
                            ("找出先往右走再往左走的工人", "1:1"),
                            ("帮我找出起初朝右，后来折回来的工人", "1:1")]:
        summary, hits = search_video(record, question, video=video)
        print(question, summary, hits, flush=True)
        if [key for _, key in hits] != [f"motion|{i}|{track}" for i in range(5)]:
            raise AssertionError(question)


def main():
    check_motion()
    source = Path("data/evaluation_general/zidane.jpg")
    # Fixed boxes isolate language and visual verification from detector errors.
    frames = []
    with TemporaryDirectory() as directory, Image.open(source) as image:
        for second in range(2):
            (ImageOps.mirror(image) if second else image).save(Path(directory) / f"{second}.png")
            objects = []
            for track, (x, y, right, bottom) in enumerate(
                    [(135, 200, 701, 720), (749, 39, 1145, 720)], 1):
                if second:
                    x, right = image.width - right, image.width - x
                objects.append(dict(track_id=f"1:{track}", label="person", bbox=[x, y, right, bottom]))
            frames.append(dict(time=second, objects=objects))
        record = dict(id="probe", scene="general", frames=frames)
        video = SimpleNamespace(record=record, active=False,
                                frame_path=lambda index, original: Path(directory) / f"{index}.png")
        failed = []
        for question, expected in [
            ("帮我盯住左边那个穿黑西装的人", ["probe|0|1:1", "probe|1|1:1"]),
            ("跟住所有穿黑西装的人", ["probe|0|1:1", "probe|0|1:2", "probe|1|1:1", "probe|1|1:2"]),
            ("每一帧只看画面左边那个人", ["probe|0|1:1|1.0|左", "probe|1|1:2|inf|左"]),
            ("找一下穿红色外套的人", []),
        ]:
            try:
                summary, hits = search_video(record, question, video=video, selected_track="1:2")
                actual = [key for _, key in hits]
                print(question, summary, actual, flush=True)
                if actual != expected:
                    failed.append(question)
            except ValueError as error:
                print(question, error, flush=True)
                failed.append(question)
        if failed:
            raise AssertionError(failed)
        print("视觉检索验收通过")


if __name__ == "__main__":
    main()
