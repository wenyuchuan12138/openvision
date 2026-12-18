"""Run after Colab model setup with %run tests/colab_video_language.py."""
from pathlib import Path
from functools import partial
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from PIL import Image, ImageOps

from src.video_search import search_video


def no_image(index, original):
    raise ValueError(f"纯轨迹条件意外请求视觉复核，关键帧 {index}")


def check_case(video, question, expected, selected_track=None, *, results=None, previous=(), uncertain=None):
    if not hasattr(video, "frame_path"):
        video.frame_path = no_image
    row = dict(question=question, selected=selected_track, expected=expected, passed=False)
    if previous:
        row["previous"] = list(previous)
    if results is not None:
        results.append(row)
    try:
        summary, hits = search_video(video.record, question, video=video, selected_track=selected_track,
                                     previous=previous)
    except ValueError as error:
        row["error"] = str(error)
        print("未通过", question, error, flush=True)
        return False
    actual = [key for _, key in hits]
    passed = actual == expected
    if uncertain is not None:
        row["expected_uncertain"] = uncertain
        passed = passed and (f"{uncertain} 个候选无法确认" in summary if uncertain else "个候选无法确认" not in summary)
    row.update(actual=actual, passed=passed, summary=summary)
    print("通过" if passed else "未通过", question, summary, actual, flush=True)
    if not passed:
        print("预期", expected, flush=True)
    return passed


def check_motion(failed=None, check=check_case):
    standalone = failed is None
    if standalone:
        failed = []
    frames = [dict(time=i, persons=[
        dict(track_id="1:1", bbox=[x, 0, x+20, 40]),
        dict(track_id="1:2", bbox=[90-x, 0, 110-x, 40])])
        for i, x in enumerate([10, 25, 40, 25, 10])]
    record = dict(id="motion", frames=frames)
    video = SimpleNamespace(record=record, active=False)
    ordered = SimpleNamespace(active=False, record=dict(id="order", frames=[
        dict(time=i, persons=[dict(track_id=f"1:{n}", bbox=[x, 0, x+10, 40])
                              for n, x in enumerate(xs, 1)])
        for i, xs in enumerate([(0, 20, 60), (0, 60, 20)])]))
    for question, expected in [
        ("每一帧看看谁跟他挨得最近", ["order|0|1:2|1.0", "order|1|1:3"]),
        ("谁跟他挨得最近就一直跟着谁", ["order|0|1:2", "order|1|1:2"]),
        ("这些工人里哪个离他最远，每一帧都看一下", ["order|0|1:3|1.0", "order|1|1:2"]),
        ("这些工人里哪个离他最远，帮我跟住", ["order|0|1:3", "order|1|1:3"]),
    ]:
        if not check(ordered, question, expected, selected_track="1:1"):
            failed.append(question)
    for question, track in [("帮我跟住往右走的那个师傅", "1:1"), ("盯住向左移动的工人", "1:2"),
                            ("跟住先往左走然后掉头往右走的工人", "1:2"),
                            ("找出先往右走再往左走的工人", "1:1"),
                            ("帮我找出起初朝右，后来折回来的工人", "1:1")]:
        if not check(video, question, [f"motion|{i}|{track}" for i in range(5)]):
            failed.append(question)
    if standalone and failed:
        raise AssertionError(failed)


def main(results=None):
    failed = []
    check = partial(check_case, results=results)
    check_motion(failed, check)
    frames = [dict(time=i, objects=[
        dict(track_id="1:1", label="person", bbox=[x, 0, x+10, 40]),
        dict(track_id="1:2", label="excavator", bbox=[80, 0, 120, 60])])
        for i, x in enumerate([10, 30, 60, 60, 40, 10, 10])]
    video = SimpleNamespace(record=dict(id="pair", scene="general", frames=frames), active=False)
    for question, expected in [
        ("找出靠近挖掘机后又离开的工人", [f"pair|{i}|1:1|6.0" for i in range(6)]),
        ("跟住走近挖掘机又走开的师傅", [f"pair|{i}|1:1" for i in range(7)]),
    ]:
        if not check(video, question, expected):
            failed.append(question)
    frames = []
    for i in range(5):
        people = []
        for n, state in enumerate(("satisfied" if i < 2 else "not_satisfied",
                                    "not_satisfied" if i < 2 else "satisfied",
                                    "not_satisfied",
                                    "satisfied" if i < 2 else "unknown"), 1):
            people.append(dict(track_id=f"1:{n}", decision={"checks": {"helmet": state}}))
        frames.append(dict(time=i, persons=people))
    video = SimpleNamespace(record=dict(id="ppe", frames=frames), active=False)
    for question, expected in [
        ("帮我找一下中途摘掉安全帽的工人", ["ppe|2|1:1|4.0", "ppe|3|1:1|4.0"]),
        ("跟住后来戴上安全帽的那个师傅", [f"ppe|{i}|1:2" for i in range(2, 5)]),
    ]:
        if not check(video, question, expected):
            failed.append(question)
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
        for question, expected in [
            ("帮我盯住左边那个穿黑西装的人", ["probe|0|1:1", "probe|1|1:1"]),
            ("跟住所有穿黑西装的人", ["probe|0|1:1", "probe|0|1:2", "probe|1|1:1", "probe|1|1:2"]),
            ("每一帧只看画面左边那个人", ["probe|0|1:1|1.0|左", "probe|1|1:2|inf|左"]),
            ("找一下穿红色外套的人", []),
            ("穿红色外套的人里，谁离他最近？", []),
            ("穿黑西装的人里，谁离他最近？", ["probe|0|1:1", "probe|1|1:1"]),
            ("只看他右边穿黑西装的人", ["probe|1|1:1"]),
            ("穿黑西装的人里，在他右边的是谁？", ["probe|1|1:1"]),
            ("穿红色外套的人当中谁站在他左侧", []),
        ]:
            if not check(video, question, expected, selected_track="1:2"):
                failed.append(question)
        # Both people wear black. Constrain by identity, time and position before
        # visual review so a correct outfit alone cannot pass the test.
        limited = ["probe|0|1:2|0.75"]
        pair = [f"probe|{i}|1:{n}" for i in range(2) for n in (1, 2)]
        for question, previous, expected in [
            ("这些人里，只看穿黑西装的人", limited, limited),
            ("他们中，只看穿红色外套的人", limited, []),
            ("刚才那几个人里，帮我盯住左边那个穿黑西装的人", pair, pair[::2]),
            ("这些人里，只看穿黑西装的人", pair[1::2], pair[1::2]),
        ]:
            if not check(video, question, expected, previous=previous):
                failed.append(question)
        # The beige coat obscures the hands. The other person holds a small
        # item, but its identity is not sufficiently clear to assert a phone.
        people = [dict(track_id="1:1", label="person", bbox=[48, 395, 246, 905]),
                  dict(track_id="1:2", label="person", bbox=[218, 401, 349, 862])]
        bus = SimpleNamespace(active=False, frame_path=lambda index, original: source.with_name("bus.jpg"),
                              record=dict(id="bus", scene="general", frames=[dict(time=0, objects=people)]))
        for question, expected, previous in [
            ("只看拿着东西的人", ["bus|0|1:2"], ()),
            ("这些人里，只看没拿东西的人", [], ("bus|0|1:1",)),
        ]:
            if not check(bus, question, expected, previous=previous, uncertain=1):
                failed.append(question)
        if failed:
            raise AssertionError(failed)
        print("视觉检索验收通过")


if __name__ == "__main__":
    main()
