"""Replay a downloaded report from repo root: python tests/language_replay.py REPORT.json."""
from copy import copy, deepcopy
from threading import get_ident
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.vision_language import QwenVisionLanguage
from src import model_providers


def fingerprint(instruction, payload, image):
    views = image if isinstance(image, list) else [image] if image is not None else []
    pixels = [(view.mode, view.size, sha256(view.tobytes()).hexdigest()) for view in views]
    return sha256(json.dumps([instruction, payload, pixels], ensure_ascii=False).encode()).hexdigest()


def run_suite(data, *, model=None, recorded=None):
    """Replays never use live inference or accept changed prompts, images or call order."""
    if (model is None) == (recorded is None):
        raise ValueError("需要指定一个在线模型或一份离线记录。")
    replay = recorded is not None
    if replay:
        if not recorded.get("calls"):
            raise ValueError("旧报告缺少模型回答，不能用于离线复测。")
        model = object.__new__(QwenVisionLanguage)
    # Never record a concurrent web user's requests in an acceptance report.
    owner = get_ident()
    provider = model_providers.get_vlm
    probe = copy(model)
    calls = data["calls"] = []
    rows = data["cases"] = []
    data.update(passed=False, mode="replay" if replay else "inference")

    def capture(instruction, payload, image=None):
        key = fingerprint(instruction, payload, image)
        if replay:
            index = len(calls)
            if (index >= len(recorded["calls"]) or recorded["calls"][index]["input"] != key
                    or recorded["calls"][index]["case"] != len(rows)):
                raise AssertionError(f"第 {index+1} 次模型输入已变化，需重新推理。")
            answer = deepcopy(recorded["calls"][index]["answer"])
        else:
            answer = model.generate(instruction, payload, image)
        # The compiler mutates plan dictionaries after generation.
        calls.append(dict(input=key, case=len(rows), answer=deepcopy(answer)))
        return answer

    probe.generate = capture
    with patch.object(model_providers, "get_vlm", lambda: probe if get_ident() == owner else provider()):
        talk_ok = runpy.run_path("tests/colab_paraphrases.py")["main"](rows)
        runpy.run_path("tests/colab_video_language.py")["main"](rows)
    if replay and len(calls) != len(recorded["calls"]):
        raise AssertionError("模型调用次数已变化，需重新推理。")
    data["passed"] = bool(calls) and talk_ok and len(rows) == 38 and all(r["passed"] for r in rows)
    if not data["passed"]:
        raise AssertionError("口语复测未全部通过，请查看报告中的失败项。")


if __name__ == "__main__":
    report = Path(sys.argv[1])
    run_suite({}, recorded=json.loads(report.read_text(encoding="utf8")))
    print("离线复测通过，已复用保存的回答，未运行模型。")
