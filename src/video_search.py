"""Search sampled evidence without inferring across gaps or camera cuts."""
import json
import re

from src.query_plan import ALIASES, TrackSelectionRequired
from src.camera_vocabulary import NOUNS, COMMON_CLASSES, ALL_OBJECT_EXTRAS


def missing_category(record, question):
    """Only offer a fresh detection run for an identifiable, absent object class."""
    noun = re.sub(r"^(?:请|帮我|寻找|找出|查找|识别|检测|搜索|追踪|跟踪)+", "",
                  question.strip().lower().rstrip("。？！!?")).strip()
    target = NOUNS.get(noun, noun)
    if noun not in NOUNS and target not in (*COMMON_CLASSES, *ALL_OBJECT_EXTRAS, *NOUNS.values()):
        return None
    for frame in record["frames"]:
        for obj in frame.get("objects", frame.get("persons", [])):
            label = obj.get("label", "person").lower()
            if NOUNS.get(label, label) == target:
                return None
    return target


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
TIME = rf"第?(?:({NUMBER})\s*分(?:钟)?\s*)?({NUMBER})\s*"
INTERVAL = re.compile(TIME + r"(?:秒(半)?)?\s*(?:到|至|-)\s*" + TIME + r"秒(半)?")


def timestamp(minutes, seconds, half):
    value = seconds_value(seconds)
    if (minutes and value >= 60) or (half and "." in seconds):
        raise ValueError("请明确时间，例如一分三秒到一分五秒半。")
    return (60 * seconds_value(minutes) if minutes else 0) + value + (0.5 if half else 0)


def recovery_request(text, selected_track):
    """Bind the subject and maximum interruption before general video search."""
    text = re.sub(r"[\s,、]", "", text)
    if not re.search(r"找回|接着找|重新找", text):
        return None
    limit = re.compile(rf"(?:最多断(?:开)?|(?:间隔|空档|中断|断开)(?:最多|不超过|别超过))({NUMBER})秒(半)?")
    gaps = list(limit.finditer(text))
    if len(gaps) > 1:
        raise ValueError("请只指定一个最长中断时间。")
    gap = timestamp(None, *gaps[0].groups()) if gaps else 6
    if gap <= 0:
        raise ValueError("最长中断时间应大于零。")
    text = limit.sub("", text)
    subject = r"(?:轨迹|编号)?\d+[:：]\d+|他|她|它|刚才那个人|刚才那个目标"
    context = r"(?:(?:被)?(?:遮挡|挡住|换号|跟丢)(?:了|之后|后)?)?"
    action = r"(?:重新|再)?(?:找回(?:来|一下)?|接着找|重新找)"
    match = re.fullmatch(rf"(?:请|麻烦)?(?:帮我)?{context}(?:帮我)?(?:{action}({subject})|把({subject}){action})[吧啊]?", text)
    if not match:
        if gaps or re.search(r"找回|接着找", text):
            raise ValueError("无法完整确认找回条件，请指定轨迹和可选的最长间隔，例如“找回轨迹1:3，最多断两秒”。")
        return None
    ref = match[1] or match[2]
    number = re.search(r"\d+[:：]\d+", ref)
    first = number[0].replace("：", ":") if number else selected_track
    if not first:
        raise TrackSelectionRequired("请先选择要找回的轨迹。")
    return first, gap


def linked_tracks(record, video, first, second, *, review=False):
    """Replay disjoint tracks in one shot, distinguishing suggestions from confirmed links."""
    if first.split(":")[0] != second.split(":")[0] or first == second:
        raise ValueError("请指定同一镜头内前后两个不同的轨迹号。")
    if not video or video.active:
        raise ValueError("请打开已完成识别的视频再接续轨迹。")
    timeline = video.directory / record["id"] / "tracks.jsonl"
    if not timeline.is_file():
        raise ValueError("缺少逐帧轨迹，无法核对换号时间。")
    starts, ends = {}, {}
    with timeline.open(encoding="utf8") as stream:
        for line in stream:
            time, boxes = json.loads(line)
            for track in (first, second):
                if track in boxes:
                    starts.setdefault(track, time)
                    ends[track] = time
    if len(starts) != 2 or ends[first] >= starts[second]:
        raise ValueError("轨迹缺失、重叠或顺序不符，无法接续。")
    labels = set()
    hits = []
    for i, frame in enumerate(record["frames"]):
        for obj in frame.get("objects", frame.get("persons", [])):
            track = str(obj["track_id"])
            if track in starts and not obj.get("pending_confirmation"):
                label = obj.get("label", "person").lower()
                labels.add(ALIASES.get(label, label))
                hits.append((i, frame["time"], track, label))
    if len(labels) != 1 or len({h[2] for h in hits}) != 2:
        raise ValueError("两段轨迹需有同类别的已确认关键帧。")
    summary, options = format_hits(record, hits, len(record["frames"]))
    if review:
        summary += f" 待复核候选 {first} → {second}，位置和多帧颜色相似，无法确认是同一目标。"
    else:
        summary += f" 按指定编号接续 {first} → {second}，身份由你确认。"
    summary += " 点击「回放全部匹配目标」，空档不补框。"
    return summary, [(label, key + f"|inf|join|{starts[key.split('|')[2]]}") for label, key in options]


def narrow_group(record, text, previous, video):
    """Resolve a plural reference against prior hits, retaining their playback limits."""
    from src.video_language import ranked_candidate
    group = re.match(r"(?:请|帮我|麻烦)*(?:从|在)?(?:刚才|上次|上一轮|前面)?(?:找到的|选出的|匹配的)?"
                     r"(?:[这那](?:几[个位名]?|些)|他们|她们|它们)(工人|师傅|人|目标)?(?:当中|里面|里|中)", text)
    if not group:
        return None
    request = text[group.end():].lstrip("，, ").strip()
    rank = re.fullmatch(r"(?:帮我|给我|就|再)*(?:只看|只要|选出|跟住|跟着|追踪|盯住|跟踪)?"
                        r"(?:最?([左右])(?:边|侧)?|从([左右])(?:边|侧)?数?第([一二两三四五六七八九十]|[1-9]\d?))"
                        r"的?那?[个位名]?的?(工人|师傅|人|目标)?", request)
    if not request or not previous:
        raise TrackSelectionRequired("请先查询多个目标，再说“刚才那几个人里，跟住最左边那个”，或直接选择轨迹。")
    people = any(noun and noun != "目标" for noun in (group[1], rank and rank[4]))
    pool = {}
    for key in previous:
        identity, index, track, *limits = key.split("|")
        if identity != record["id"] or len(limits) > 2:
            raise TrackSelectionRequired("请在当前视频的匹配时点中选定一条轨迹后继续。")
        pool.setdefault(int(index), {})[track] = key
    if not rank:
        # Filter before planning, motion analysis and visual verification. Keep
        # frame indices intact so crops and timestamps still refer to the source.
        frames, limits, sides = [], {}, set()
        for i, frame in enumerate(record["frames"]):
            field = "objects" if "objects" in frame else "persons"
            selected = []
            for obj in frame.get(field, []):
                track = str(obj["track_id"])
                key = pool.get(i, {}).get(track)
                if not key or (people and obj.get("label", "person").lower() != "person"):
                    continue
                parts = key.split("|")
                sides.add(parts[4] if len(parts) == 5 else None)
                limits[i, track] = float(parts[3]) if len(parts) >= 4 else float("inf")
                selected.append(obj)
            frames.append({**frame, field: selected})
        if not limits:
            raise TrackSelectionRequired("请在上一轮匹配时点中选定轨迹后再查询。")
        if len(sides) != 1 or not sides <= {None, "左", "右"}:
            raise TrackSelectionRequired("上一轮位置条件不一致，请先选择一条轨迹。")
        scoped = dict(record, frames=frames, prior_limits=limits, prior_side=sides.pop())
        try:
            summary, options = search_video(scoped, request, video=video)
        except ValueError as error:
            raise TrackSelectionRequired(str(error)) from error
        region = f"回放仍限画面{scoped['prior_side']}半区。" if scoped["prior_side"] else ""
        return "仅在上一轮匹配的目标和时段内筛选。" + region + summary, options
    direction = rank[1] or rank[2]
    n = (rank[3] or "一").replace("两", "二")
    position = int(n) if n.isdigit() else "零一二三四五六七八九十".index(n)
    for i in sorted(pool):
        frame = record["frames"][i]
        candidates = [o for o in frame.get("objects", frame.get("persons", []))
                      if str(o["track_id"]) in pool[i] and not o.get("pending_confirmation")
                      and (not people or o.get("label", "person").lower() == "person")]
        if len(candidates) < max(2, position):
            continue
        if rank[1] and "最" not in rank[0] and len(candidates) > 2:
            raise TrackSelectionRequired("有多个候选，请说明最左、最右或从哪边数第几个。")
        try:
            chosen = ranked_candidate(candidates, direction, position)
        except ValueError as error:
            raise TrackSelectionRequired(str(error)) from error
        track = str(chosen["track_id"])
        choices = [(f"{record['frames'][j]['time']:.2f} 秒 · 轨迹 {track}", pool[j][track])
                   for j in sorted(pool) if j >= i and track in pool[j]]
        return (f"在上一轮首次满足人数的关键帧（{frame['time']:.2f} 秒），从{direction}数第{position}个"
                f"是轨迹 {track}。仅保留该轨迹从此处开始的原匹配时段。", choices)
    raise TrackSelectionRequired("上一轮没有足够的目标同时出现，无法按左右排序。请在匹配时点中选择轨迹。")


CONTINUE_TRACK = re.compile(
    r"(?:请|帮我|麻烦你|从这里|从这儿|从现在|从这帧|从这一帧|开始|继续|接着|一直|再)*"
    r"(?:跟着|跟住|跟拍|盯住|追踪|跟踪|跟|盯)(?:他|她|它|刚才那个(?:人)?|这位|这个人|那个人|选中的目标)"
    rf"(?:一直)?(?:(到(?:视频|片子)?(?:结束|最后|结尾|片尾)|到底)|({NUMBER})秒(半)?)?[吧啊]?"
)


def precise_start(record, video, track, start, end, hits):
    """Locate a confirmed track between sampled frames without inventing a box."""
    if not video or video.active or (hits and hits[0][1] == start):
        return None
    timeline = video.directory / record["id"] / "tracks.jsonl"
    if not timeline.is_file():
        return None
    cutoff = hits[0][1] if hits else end
    with timeline.open(encoding="utf8") as stream:
        for line in stream:
            time, boxes = json.loads(line)
            if time >= cutoff:
                break
            if time >= start and track in boxes:
                return time
    return None


def search_video(record, question, *, video=None, selected_track=None, previous=(), selected_index=None):
    frames = (record or {}).get("frames", [])
    if not frames:
        raise ValueError("当前视频还没有可检索的关键帧。")
    text = question.strip().rstrip("。？！!?")
    # With a reference selected directly on the frame, “这些工人” can refer
    # to the scene even before the first search.
    if previous or not (selected_track and text.startswith("这些")):
        narrowed = narrow_group(record, text, previous, video)
        if narrowed:
            return narrowed
    from src.video_language import normalize_follow
    question, excluded = normalize_follow(question, selected_track)
    if excluded:
        if not any(str(obj["track_id"]) == excluded for frame in frames
                   for obj in frame.get("objects", frame.get("persons", []))):
            raise TrackSelectionRequired("当前视频找不到要排除的轨迹，请重新选择。")
        record = dict(record, excluded_track=excluded)
        selected_track = excluded
    text = re.sub(r"[，。？?！!]", "", question.lower())
    number = r"(?:轨迹|编号)?(\d+[:：]\d+)"
    recover = recovery_request(text, selected_track)
    if recover:
        if record.get("prior_limits"):
            raise TrackSelectionRequired("请先选定一条轨迹再找回目标。")
        from src.video_handoff import suggest
        first, gap = recover
        if not video or video.active:
            raise ValueError("请先完成视频识别。")
        second = suggest(record, video.directory / record["id"], first, max_gap=gap)
        if second:
            summary, options = linked_tracks(record, video, first, second, review=True)
            return f"最长中断 {gap:g} 秒。{summary}", options
        return f"最长中断 {gap:g} 秒内没有找到唯一且证据充分的接续候选，保留原轨迹。", []
    link = re.fullmatch(r"(?:请|帮我)?(?:跟住|跟踪|追踪)?" + number
                        + r"(?:换号后|换号了|后来|然后)(?:接着|继续)?(?:跟住|跟踪|追踪|跟|变成)"
                        + number, re.sub(r"\s", "", text))
    if link:
        if record.get("prior_limits"):
            raise TrackSelectionRequired("请单独指定需要接续的两条轨迹。")
        return linked_tracks(record, video, *(n.replace("：", ":") for n in link.groups()))
    start, end = 0, float("inf")
    interval = INTERVAL.search(text)
    if interval and interval.start() and text[interval.start()-1] in "百千万分点.：:":
        raise ValueError("请用完整的分秒范围，例如一分三秒到一分五秒半。")
    if interval:
        if INTERVAL.search(text, interval.end()):
            raise ValueError("请每次指定一个连续时间范围。")
        start, end = timestamp(*interval.groups()[:3]), timestamp(*interval.groups()[3:])
        if start > end:
            raise ValueError("开始时间应早于结束时间。")
        prefix = text[:interval.start()].removesuffix("从")
        text = (prefix + text[interval.end():]).strip(" ,、")
        # Bind time once. The language model should only interpret the remaining conditions.
        question = text
    anchor = re.match(r"从" + TIME + r"秒(半)?(?:开始|起)?", text) if not interval else None
    instruction = text[anchor.end():] if anchor else text
    continuation = CONTINUE_TRACK.fullmatch(re.sub(r"[\s,]", "", instruction)) if not excluded else None
    if anchor and not continuation:
        start = timestamp(*anchor.groups())
        text = question = instruction
        interval = anchor
    precise = bool(anchor or interval)
    if continuation:
        if not selected_track:
            raise TrackSelectionRequired("请先在匹配时点或复核区选择具体轨迹，再继续追问。")
        if interval and any(continuation.groups()):
            raise TrackSelectionRequired("请指定一个时间范围，或从选中时点开始跟随。")
        if not interval:
            limits, starts = {}, {}
            for key in previous:
                identity, frame_no, track, *bounds = key.split("|")
                if identity == record["id"] and track == selected_track:
                    limits[int(frame_no)] = float(bounds[0]) if bounds else float("inf")
                    if bounds[1:2] == ["clip"]:
                        starts[int(frame_no)] = float(bounds[2])
            index = int(selected_index) if selected_index is not None else min(limits, default=0)
            if not 0 <= index < len(frames):
                raise TrackSelectionRequired("当前时点已失效，请重新选择轨迹。")
            start = timestamp(*anchor.groups()) if anchor else starts.get(index, frames[index]["time"])
            precise = bool(anchor or index in starts)
            if continuation[2]:
                duration = timestamp(None, continuation[2], continuation[3])
                if duration <= 0:
                    raise TrackSelectionRequired("跟随时长需要大于零秒。")
                end = start + duration
            elif not continuation[1] and not anchor:
                end = limits.get(index, end)
        text = question = selected_track
    from src.video_language import explicit_ppe, follow_intent, match_plan
    from src.video_proximity import distance_request
    distance = distance_request(text, selected_track)

    def interpret():
        from src.video_language import conversational_hits

        def original(index):
            if video.active or (video.record or {}).get("id") != record["id"]:
                raise ValueError("视频已切换，请重新查询。")
            return video.frame_path(index, original=True)

        source = None
        if video is not None and record.get("source_sha256"):
            source = next((video.directory / record["id"]).glob("source.*"), None)
        result = conversational_hits(
            record, question, original if video is not None else None, selected_track,
            (start, end) if interval else None, source, distance=distance)
        return format_hits(record, *result)

    if distance:
        return interpret()
    # Keep the original question for playback semantics and strip the mode
    # only from the literal equipment predicate.
    text = re.sub(r"^(?:请|帮我)?只看(?:已经|已)确认的?", "只看", text)
    text = re.sub(r"(?:不要|不用|别)回溯$", "", text)
    reference = re.search(r"刚才(?:选中|选|看到|说)?的?(?:那|这)(?:一)?(?:个|位|辆)(?:人|工人|师傅|车|目标)?|刚才的目标|选中的目标", text)
    if not reference:
        reference = re.fullmatch(r"(?:请|帮我|继续|接着|再)*(?:跟着|跟住|跟拍|盯住|追踪|跟踪)(?:他|她|它|刚才那个|这位|这个人|那个人)", text)
    if not reference:
        # Bind only the subject. In “找靠近他的人” the pronoun is a reference object.
        reference = re.match(r"(?:他|她|它|这位师傅|这个人|那个人)(?=什么时候|哪几秒|在哪|有没有|没|未|穿|戴|往|向|朝|安全帽|反光背心|工作服)", text)
    if reference:
        if not selected_track:
            raise TrackSelectionRequired("请先在匹配时点或复核区选择具体轨迹，再继续追问。")
        text = text[:reference.start()] + selected_track + text[reference.end():]
        question = text
    text = re.sub(r"^(?:请|帮我|继续|跟着|跟住|跟拍|只看|只显示|盯住|追踪|跟踪|搜索|寻找|找出|查找|统计|视频中|视频里|一共|出现了|有|多少|几|所有(?!物体)|全部|辆|个|名|只|的)+", "", text.strip())
    text = re.sub(r"(?:什么时候出现|在哪里|有多少人|有多少个|有几辆|有多少辆|有几个|数量)$", "", text.strip()).strip()
    subject = re.match(r"^(?:轨迹|编号)?(\d+)[:：](\d+)\s*(?:什么时候|哪几秒|在哪几秒)?", text)
    condition = text[subject.end():] if subject else text
    ppe = explicit_ppe(condition) if record.get("scene") != "general" else None
    track = re.fullmatch(r"(?:轨迹|编号)?\s*[t#]?\s*(\d+)\s*[:：]\s*(\d+)", text)
    track_id = f"{track[1]}:{track[2]}" if track else None
    target = NOUNS.get(text, text)
    labels = {obj["label"].lower() for frame in frames for obj in frame.get("objects", [])}
    if not track_id and not ppe and text not in NOUNS and target not in labels and target not in NOUNS.values() and text != "所有物体":
        if video is None:
            raise ValueError("请使用已识别的类别或穿戴条件，可加时间范围。")
        return interpret()
    if ppe or (not track_id and follow_intent(question)):
        plan = dict(target="person" if ppe else None if text == "所有物体" else target,
                    track=f"{subject[1]}:{subject[2]}" if subject else None,
                    start=start, end=end, **(ppe or {"checks": {}}),
                    follow=follow_intent(question), side=None, visual=None, motion=None)
        return format_hits(record, *match_plan(record, question, plan))
    hits = []
    sampled = 0
    for index, frame in enumerate(frames):
        if not start <= frame["time"] <= end:
            continue
        if record.get("prior_limits") and not frame.get("objects", frame.get("persons")):
            continue
        sampled += 1
        for obj in frame.get("objects", frame.get("persons", [])):
            if obj.get("pending_confirmation") or str(obj["track_id"]) == excluded:
                continue
            label = obj.get("label", "person").lower()
            if track_id:
                if str(obj["track_id"]) != track_id:
                    continue
            elif text != "所有物体" and NOUNS.get(label, label) != target:
                continue
            hits.append((index, frame["time"], str(obj["track_id"]), label))
    subject_name = f"轨迹 {track_id}" if track_id else text
    explanation = f"检索目标为{subject_name}。" if hits else f"所选时段没有可确认的{subject_name}记录。"
    if continuation and hits:
        explanation += f" 从 {start:.2f} 秒起按同一编号跟随，不自动接续换号目标。"
    if track_id and precise and track_id != excluded and not record.get("prior_limits"):
        at = precise_start(record, video, track_id, start, end, hits)
        if at is not None:
            # The dropdown still needs a real keyframe for review. Playback
            # uses the timeline timestamp, even for sub-second excerpts.
            references = [i for i, frame in enumerate(frames)
                          if any(str(o["track_id"]) == track_id and not o.get("pending_confirmation")
                                 for o in frame.get("objects", frame.get("persons", [])))]
            if references:
                idx = min(references, key=lambda i: abs(frames[i]["time"] - at))
                if hits and hits[0][0] == idx:
                    hits = hits[1:]
                choices = [(f"{at:.3f} 秒 · 轨迹 {track_id}", f"{record['id']}|{idx}|{track_id}|{end}|clip|{at}")]
                choices.extend(format_hits(record, hits, sampled, end=end)[1] if hits else [])
                limit = f"，截止 {end:g} 秒" if end < float("inf") else ""
                return (f"轨迹 {track_id} 从逐帧记录 {at:.3f} 秒开始回放{limit}。"
                        f"复核图取自附近的 {frames[idx]['time']:.3f} 秒关键帧。"), choices
    return format_hits(record, hits, sampled, explanation, end=end)


def format_hits(record, hits, sampled, explanation="", end=None, continuous=False, side=None, stops=None, distance_rules=None):
    prior = record.get("prior_limits")
    if prior:
        if distance_rules:
            raise TrackSelectionRequired("逐帧距离排序需要重新指定参照轨迹。")
        inherited = record.get("prior_side")
        if inherited and side and inherited != side:
            raise TrackSelectionRequired("两次指定的画面区域相反，请清除筛选后重新查询。")
        if not continuous:
            side = None  # A locked identity may cross the screen after selection.
        side = inherited or side
        continuous = True
        hits = [hit for hit in hits if (hit[0], hit[2]) in prior]
        cutoff = max(prior.values())
        if cutoff < float("inf"):
            end = min(end, cutoff) if end is not None else cutoff
    if not sampled:
        raise ValueError("所选时间范围没有保存的关键帧。")
    count = len({hit[2] for hit in hits})
    summary = f"检索了 {sampled} 个关键帧，回放涵盖 {len({h[0] for h in hits})} 个关键帧、{count} 条轨迹。轨迹可能断开或换号，仅统计已保存的模型结果。"
    if hits:
        summary += f" 首个回放关键帧 {hits[0][1]:.2f} 秒，末个回放关键帧 {hits[-1][1]:.2f} 秒。"
    if explanation:
        summary += " " + explanation
    if count == 1 and "锁定" in explanation and hits[-1][0] < len(record["frames"]) - 1 and end is None:
        summary += f" 可输入「找回轨迹{hits[0][2]}」复核换号候选。"
    limit = float(end) if end is not None else float("inf")
    if limit != float("inf"):
        summary += f" 回放最晚截止 {limit:g} 秒。"
    if hits and distance_rules and all(isinstance(rule[2], dict) for rule in distance_rules.values()):
        summary += " 全部回放覆盖查询时段，参照人重新出现时自动恢复排序。"
    elif continuous and hits:
        summary += " 每段回放到首个不再匹配或无法确认的关键帧前为止。"
        if stops:
            summary += " 画面轨迹提前折返或中断时会提前停止标框。"
    # Walk backwards so every hit inherits the end of its own uninterrupted run.
    runs = {}
    choices = []
    frames = record["frames"]
    for index, time, track, label in reversed(hits):
        stop = limit
        if continuous:
            following, cutoff = runs.get(track, (None, None))
            if following == index + 1:
                stop = cutoff
            elif index + 1 < len(frames):
                stop = min(limit, float(frames[index + 1]["time"]))
            if stops:
                stop = min(stop, stops.get((index, track), limit))
            if prior:
                stop = min(stop, prior[index, track])
        runs[track] = index, stop
        suffix = "" if stop == float("inf") else f"|{stop}"
        if continuous and side:
            suffix = f"|{stop}|{side}"
        if distance_rules and index in distance_rules:
            suffix = f"|{stop}|{side or ''}|" + json.dumps(distance_rules[index], ensure_ascii=False)
        choices.append((f"{time:.2f} 秒 · {label} · 轨迹 {track}", f"{record['id']}|{index}|{track}{suffix}"))
    choices.reverse()
    return summary, choices


def render_track(video, hit):
    """Render a selected track or all query matches, preserving gaps and PTS."""
    from src.video_proximity import by_distance
    from uuid import uuid4
    import cv2
    from src.supervision_video import H264PreviewWriter

    record = video.record
    if not hit or not record or video.active:
        raise ValueError('请先查询并选择当前视频中的目标。')
    schedule = {}
    full_distance = None
    interval = None
    end = 0
    for key in ([hit] if isinstance(hit, str) else hit):
        if not key.startswith(record['id'] + '|'):
            raise ValueError('请重新查询当前视频。')
        _, index, track, *limits = key.split('|')
        frame = record['frames'][int(index)]
        if not any(str(obj['track_id']) == track for obj in frame.get('objects', frame.get('persons', []))):
            raise ValueError('所选轨迹已失效，请重新查询。')
        stop = float(limits[0]) if limits else float('inf')
        side = limits[1] if len(limits) > 1 else None
        at = frame['time']
        if side in ("join", "clip"):
            if side == "clip" or not isinstance(hit, str):
                at = float(limits[2])
            side, distance = None, None
        else:
            distance = json.loads(limits[2]) if len(limits) > 2 else None
        if distance and isinstance(distance[2], dict):
            interval = distance[2]
            distance[2] = None
            # A single selection retains its keyframe run. Full playback has
            # one rule for the whole interval, even across missing keyframes.
            if not isinstance(hit, str):
                full_distance = interval, track, side, distance
        schedule.setdefault(at, {})[track] = (stop, side, distance)
        end = max(end, stop)
    if interval:
        if record.get("scene") != "construction":
            from src.video_language import ALIASES
            labels = {}
            for frame in record["frames"]:
                for obj in frame.get("objects", frame.get("persons", [])):
                    if not obj.get("pending_confirmation"):
                        label = obj.get("label", "person").lower()
                        labels.setdefault(str(obj["track_id"]), set()).add(ALIASES.get(label, label))
            distance[2] = [key for key, names in labels.items() if key != distance[0]
                           and (not interval["target"] or names == {interval["target"]})]
    if full_distance:
        interval, track, side, distance = full_distance
        end = float(interval["end"]) if interval["end"] is not None else float("inf")
        schedule = {interval["start"]: {track: (float("inf"), side, distance)}}
    changes = sorted(schedule.items(), reverse=True)
    start = changes[-1][0]
    active = {}
    folder = video.directory / record['id']
    source = next(folder.glob('source.*'), None)
    timeline = folder / 'tracks.jsonl'
    if not source or not timeline.exists():
        raise ValueError('历史项目缺少逐帧轨迹，请重新上传原视频识别。')
    capture = cv2.VideoCapture(str(source))
    output = folder / (uuid4().hex + '.mp4')
    writer = H264PreviewWriter(output, fps=capture.get(cv2.CAP_PROP_FPS) or 25,
                               max_side=1920 if record['settings']['small_objects'] else 960)
    found = False
    try:
        try:
            with timeline.open(encoding='utf8') as stream:
                for line in stream:
                    timestamp, boxes = json.loads(line)
                    # A target can first match exactly at the inclusive query endpoint.
                    if timestamp > end or (timestamp == end and not full_distance and timestamp not in schedule):
                        break
                    if not capture.grab():
                        raise ValueError('原视频读取中断，请重新上传。')
                    if timestamp < start:
                        continue
                    ok, pixels = capture.retrieve()
                    if not ok:
                        raise ValueError('原视频解码失败。')
                    while changes and changes[-1][0] <= timestamp:
                        _, additions = changes.pop()
                        active.update(additions)
                    active = {key: rule for key, rule in active.items()
                              if timestamp < rule[0] or key in schedule.get(timestamp, {})}
                    height, width = pixels.shape[:2]
                    for track, (_, side, distance) in active.items():
                        if distance:
                            anchor, order, pool = distance
                            objects = [dict(track_id=k, bbox=[v*s for v,s in zip(boxes[k], (width,height,width,height))])
                                       for k in (boxes if pool is None else [anchor, *pool]) if k in boxes
                                       and (not side or k == anchor or (boxes[k][0]+boxes[k][2] < 1) == (side == "左"))]
                            winner = by_distance({"objects": objects}, objects, anchor, order)
                            if not winner or (isinstance(hit, str) and winner[0]["track_id"] != track):
                                continue
                            track = winner[0]["track_id"]
                        if track not in boxes:
                            continue
                        if side and (boxes[track][0] + boxes[track][2] < 1) != (side == "左"):
                            continue
                        found = True
                        x, y, right, bottom = [round(v * scale) for v, scale in
                                              zip(boxes[track], (width, height, width, height))]
                        cv2.rectangle(pixels, (x, y), (right, bottom), (35, 235, 175), 3)
                        cv2.putText(pixels, '#' + track, (x, max(22, y-5)),
                                    cv2.FONT_HERSHEY_SIMPLEX, .7, (35, 235, 175), 2)
                    writer.write_bgr(pixels, timestamp - start)
        finally:
            capture.release()
            duration = None
            if end not in schedule and end > start and writer.duration_seconds > end - start:
                duration = end - start
            writer.close(end_time=duration)
        if not found or video.record is not record:
            raise ValueError('当前视频中没有可播放的对应轨迹。')
        return str(output)
    except Exception:
        output.unlink(missing_ok=True)
        raise
