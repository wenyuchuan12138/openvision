"""Frozen paraphrases with known trajectory IDs; run after Colab model setup."""
from functools import partial
from pathlib import Path
import runpy
from types import SimpleNamespace


def main(rows):
    check = partial(runpy.run_path(str(Path(__file__).with_name("colab_video_language.py")))["check_case"],
                    results=rows, selected_track="1:1")
    frames = []
    for i, xs in enumerate(((0, 20, 70), (0, 70, 20), (0, 70, 20))):
        people = []
        for n, x in enumerate(xs, 1):
            helmet = ("unknown", "not_satisfied", "satisfied")[n-1]
            vest = "satisfied" if n < 3 else "not_satisfied"
            people.append(dict(track_id=f"1:{n}", bbox=[x, 0, x+10, 30],
                               decision=dict(checks=dict(helmet=helmet, vest=vest))))
        frames.append(dict(time=i, persons=people))
    video = SimpleNamespace(record=dict(id="talk", scene="construction", frames=frames), active=False)
    for question, ids in [
        ("帮忙瞅瞅，哪个师傅安全帽没戴，反光背心倒是穿了", "222"),
        ("反光马甲穿着呢，可头上没戴安全帽的有谁呀", "222"),
        ("把戴了安全帽但身上没穿反光马甲的那位圈出来", "333"),
        ("头盔戴没戴还说不准，但背心确定穿了的是哪个", "111"),
        ("安全帽跟反光背心两样都穿戴齐了的工人有吗", ""),
        ("我想看看，谁跟他隔得最远，画面一变就重新选", "322"),
        ("一开始离他最近的那位，后面就一直盯着这个人", "222"),
        ("每一帧都挑个离他最近的师傅出来", "233"),
        ("他旁边的工人里离他最远的那个，后面一直跟拍", "333"),
        ("我刚选的这位，反光背心到底穿没穿，找出他穿着背心的时段", "111"),
    ]:
        expected = []
        for i, identity in enumerate(ids):
            end = next((j for j in range(i+1, len(ids)) if ids[j] != identity), None)
            expected.append(f"talk|{i}|1:{identity}" + (f"|{end}.0" if end else ""))
        check(video, question, expected)
    return all(r["passed"] for r in rows) and len(rows) == 10
