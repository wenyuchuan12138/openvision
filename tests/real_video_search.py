"""Exercise Studio's actual callbacks. Run with %run tests/real_video_search.py <clip>."""
import json
import shutil
import sys
from pathlib import Path

import av
import gradio as gr

from src.studio import Studio, DEFAULT_PROFILE
from src.studio_web import build_studio


def main(source):
    with gr.Blocks() as demo:
        build_studio()
    callbacks = {fn.fn.__name__: fn.fn for fn in demo.fns.values() if fn.fn}
    studio = Studio()
    try:
        studio.upload([source])
        studio.start("general", "框出所有人", DEFAULT_PROFILE)
        studio.video.worker.join()
        record = studio.video.snapshot()
        if record["status"] != "success":
            raise RuntimeError(record["error"])
        folder = Path("outputs") / "language_replay" / record["id"]
        folder.mkdir(parents=True)
        print("输出目录", folder.resolve(), "关键帧", len(record["frames"]), flush=True)
        job = studio.video.directory / record["id"]
        shutil.copyfile(job / "tracks.jsonl", folder / "tracks.jsonl")
        (folder / "record.json").write_text(json.dumps(record, ensure_ascii=False), encoding="utf8")
        cases = [
            ("segment", "只看在画面中向左移动的工人"),
            ("follow", "跟住所有在画面中向左移动的工人"),
        ]
        for name, question in cases:
            result = callbacks["search_frames"](studio, question, "result")
            print(question, result[0], flush=True)
            keys = studio.video_matches
            report = dict(question=question, summary=result[0], matches=keys)
            if keys:
                replay = callbacks["focus_track"](studio, keys[0], True)
                path = shutil.copyfile(replay["value"], folder / f"{name}.mp4")
                with av.open(str(path)) as video:
                    report["decoded"] = sum(1 for _ in video.decode(video=0))
                print(name, keys[0], keys[-1], report["decoded"], flush=True)
            (folder / f"{name}.json").write_text(json.dumps(report, ensure_ascii=False), encoding="utf8")
        return folder
    finally:
        studio.close()


if __name__ == "__main__":
    output_folder = main(Path(sys.argv[1]))
