"""Search sampled evidence without inferring across gaps or camera cuts."""
import re

from src.query_plan import ALIASES
from src.video_reports import KINDS


def seconds_value(value):
    if value[0].isdigit():
        return float(value)
    digits = "零一二三四五六七八九"
    value = value.replace("两", "二")
    if "十" in value:
        tens, units = value.split("十")
        return 10 * digits.index(tens or "一") + digits.index(units or "零")
    return digits.index(value)


NUMBER = r"(?:\d+(?:\.\d+)?|[一二两三四五六七八九]?十[一二三四五六七八九]?|[零一二两三四五六七八九])"
INTERVAL = re.compile(rf"第?({NUMBER})\s*秒?\s*(?:到|至|-)\s*第?({NUMBER})\s*秒")


def search_video(record, question, *, video=None, selected_track=None):
    frames = (record or {}).get("frames", [])
    if not frames:
        raise ValueError("当前视频还没有可检索的关键帧。")
    text = re.sub(r"[，。？?！!]", "", question.strip().lower())
    reference = re.search(r"刚才(?:选中|选|看到|说)?的?(?:那|这)(?:一)?(?:个|位|辆)(?:人|工人|师傅|车|目标)?|刚才的目标|选中的目标", text)
    if reference:
        if not selected_track:
            raise ValueError("请先在匹配时点或复核区选择具体轨迹，再继续追问。")
        text = text[:reference.start()] + selected_track + text[reference.end():]
        question = text
    start, end = 0, float("inf")
    interval = INTERVAL.search(text)
    if interval and interval.start() and text[interval.start()-1] in "百千万分":
        interval = None
    if interval:
        start, end = map(seconds_value, interval.groups())
        if start > end:
            raise ValueError("开始时间应早于结束时间。")
        text = text[:interval.start()] + text[interval.end():]
    text = re.sub(r"^(?:请|帮我|继续|跟着|盯住|追踪|跟踪|搜索|寻找|找出|查找|统计|视频中|视频里|一共|出现了|有|多少|几|所有(?!物体)|辆|个|名|只|的)+", "", text.strip())
    text = re.sub(r"(?:什么时候出现|在哪里|有多少人|有多少个|有几辆|有多少辆|有几个|数量)$", "", text.strip()).strip()
    missing = re.fullmatch(r"(?:没有|未|没)(?:佩戴|穿戴|穿|戴)(安全帽|反光背心|背心|工作服)(?:的)?(?:人员|人|工人)?", text)
    track = re.fullmatch(r"(?:轨迹|编号)?\s*[t#]?\s*(\d+)\s*[:：]\s*(\d+)", text)
    track_id = f"{track[1]}:{track[2]}" if track else None
    check = None
    if missing:
        check = {"安全帽": "helmet", "背心": "vest", "反光背心": "vest", "工作服": "workwear"}[missing[1]]
        if not any(check in p.get("decision", {}).get("checks", {}) for f in frames for p in f.get("persons", [])):
            raise ValueError("关键帧缺少该项穿戴检查，请在工地模式启用对应检查。")
    target = ALIASES.get(text, text)
    labels = {obj["label"].lower() for frame in frames for obj in frame.get("objects", [])}
    if not track_id and not check and text not in ALIASES and target not in labels and target not in ALIASES.values() and text != "所有物体":
        if video is None:
            raise ValueError("请使用已识别的类别或穿戴条件，可加时间范围。")
        from src.model_providers import get_vlm
        from src.execution_context import MODEL_LOCK
        from src.video_language import conversational_hits

        with MODEL_LOCK:
            model = get_vlm()
        if model is None:
            raise ValueError("口语和外观检索需要在 Colab 第 3 步启用视觉模型。")
        def original(index):
            if video.active or (video.record or {}).get("id") != record["id"]:
                raise ValueError("视频已切换，请重新查询。")
            return video.frame_path(index, original=True)

        source = None
        if record.get("source_sha256"):
            source = next((video.directory / record["id"]).glob("source.*"), None)
        hits, sampled, explanation, end, continuous = conversational_hits(
            record, question, model, original, selected_track, (start, end) if interval else None, source)
        return format_hits(record, hits, sampled, explanation, end, continuous)
    hits = []
    sampled = 0
    for index, frame in enumerate(frames):
        if not start <= frame["time"] <= end:
            continue
        sampled += 1
        for obj in frame.get("objects", frame.get("persons", [])):
            label = obj.get("label", "person").lower()
            if track_id:
                if str(obj["track_id"]) != track_id:
                    continue
            elif check:
                if obj.get("decision", {}).get("checks", {}).get(check) != "not_satisfied":
                    continue
                label = "疑似缺少" + KINDS[check]
            elif text != "所有物体" and ALIASES.get(label, label) != target:
                continue
            hits.append((index, frame["time"], str(obj["track_id"]), label))
    return format_hits(record, hits, sampled, end=end, continuous=bool(check))


def format_hits(record, hits, sampled, explanation="", end=None, continuous=False):
    if not sampled:
        raise ValueError("所选时间范围没有保存的关键帧。")
    count = len({hit[2] for hit in hits})
    summary = f"检索了 {sampled} 个关键帧，匹配 {len({h[0] for h in hits})} 帧、{count} 条轨迹。轨迹可能断开或换号，仅统计已保存的模型结果。"
    if hits:
        summary += f" 首次匹配 {hits[0][1]:.2f} 秒，最后匹配 {hits[-1][1]:.2f} 秒。"
    if explanation:
        summary += " " + explanation
    limit = float(end) if end is not None else float("inf")
    if limit != float("inf"):
        summary += f" 回放最晚截止 {limit:g} 秒。"
    if continuous and hits:
        summary += " 每段回放到首个不再匹配或无法确认的关键帧前为止。"
    # Walk backwards so every hit inherits the end of its own uninterrupted run.
    runs = {}
    choices = []
    frames = record["frames"]
    for index, time, track, label in reversed(hits):
        stop = limit
        if continuous and index + 1 < len(frames):
            following, cutoff = runs.get(track, (None, None))
            stop = cutoff if following == index + 1 else min(limit, float(frames[index + 1]["time"]))
        runs[track] = index, stop
        suffix = "" if stop == float("inf") else f"|{stop}"
        choices.append((f"{time:.2f} 秒 · {label} · 轨迹 {track}", f"{record['id']}|{index}|{track}{suffix}"))
    choices.reverse()
    return summary, choices


def render_track(video, hit):
    """Render one recorded ID from the selected observation, preserving gaps and PTS."""
    import json
    from uuid import uuid4
    import cv2
    from src.supervision_video import H264PreviewWriter

    record = video.record
    if not hit or not record or video.active or not hit.startswith(record['id'] + '|'):
        raise ValueError('请先查询并选择当前视频中的目标。')
    _, index, track, *limits = hit.split('|')
    end = float(limits[0]) if limits else None
    frame = record['frames'][int(index)]
    if not any(str(obj['track_id']) == track for obj in frame.get('objects', frame.get('persons', []))):
        raise ValueError('所选轨迹已失效，请重新查询。')
    folder = video.directory / record['id']
    source = next(folder.glob('source.*'), None)
    timeline = folder / 'tracks.jsonl'
    if not source or not timeline.exists():
        raise ValueError('历史项目缺少逐帧轨迹，请重新上传原视频识别。')
    capture = cv2.VideoCapture(str(source))
    output = folder / (uuid4().hex + '.mp4')
    writer = H264PreviewWriter(output, fps=capture.get(cv2.CAP_PROP_FPS) or 25,
                               max_side=1920 if record['settings']['small_objects'] else 960)
    start = frame['time']
    found = False
    try:
        try:
            with timeline.open(encoding='utf8') as stream:
                for line in stream:
                    timestamp, boxes = json.loads(line)
                    if end is not None and timestamp >= end and timestamp > start:
                        break
                    if not capture.grab():
                        raise ValueError('原视频读取中断，请重新上传。')
                    if timestamp < start:
                        continue
                    ok, pixels = capture.retrieve()
                    if not ok:
                        raise ValueError('原视频解码失败。')
                    if track in boxes:
                        found = True
                        height, width = pixels.shape[:2]
                        x, y, right, bottom = [round(v * scale) for v, scale in
                                              zip(boxes[track], (width, height, width, height))]
                        cv2.rectangle(pixels, (x, y), (right, bottom), (35, 235, 175), 3)
                        cv2.putText(pixels, '#' + track, (x, max(22, y-5)),
                                    cv2.FONT_HERSHEY_SIMPLEX, .7, (35, 235, 175), 2)
                    writer.write_bgr(pixels, timestamp - start)
        finally:
            capture.release()
            duration = None
            if end is not None and end > start and writer.duration_seconds > end - start:
                duration = end - start
            writer.close(end_time=duration)
        if not found or video.record is not record:
            raise ValueError('当前视频中没有可播放的对应轨迹。')
        return str(output)
    except Exception:
        output.unlink(missing_ok=True)
        raise
