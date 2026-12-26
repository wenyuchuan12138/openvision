"""One media inbox and one result selection for both workbench services."""
import copy
import threading
import zipfile
from pathlib import Path
from src.image_workbench import ImageWorkbench
from src.image_workspace import STATUS_TEXT
from src.site_profiles import DEFAULT_PROFILE, validate_profile
from src.video_workspace import VideoWorkspace
from src.video_presenter import frame_details, status as video_status, video_object_needs_review

VIDEO_SUFFIXES = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}


class Studio:
    def __init__(self, root=None, api=None):
        self.images = ImageWorkbench(Path(root)/'images' if root else None, api)
        self.video = VideoWorkspace(Path(root)/'video' if root else None, api)
        self.kind = 'image'
        self.paths = []
        self.video_paths = []
        self.active_video = None
        self.selected = None
        self.selected_track = None
        self.video_matches = ()
        self.matched_frames = None
        self.worker = None
        self.profile = copy.deepcopy(DEFAULT_PROFILE)
        self.error = ''
        self.lock = threading.RLock()
        self.closed = threading.Event()

    def __deepcopy__(self, memo):
        return Studio()

    @property
    def active(self):
        return bool(self.worker and self.worker.is_alive()) or self.video.active

    def selected_image_path(self):
        if self.kind != 'image' or self.active:
            raise ValueError('请先选中一张图片，并等待当前任务完成。')
        if self.selected:
            path = self.images.workspace.directory / self.selected / 'original.png'
        elif len(self.paths) == 1:
            path = Path(self.paths[0])
        else:
            raise ValueError('请上传一张图片，或从识别结果中选中一张图片。')
        if not path.is_file():
            raise ValueError('当前图片无法读取，请重新上传。')
        return str(path)

    def close(self):
        with self.lock:
            self.closed.set()
            self.cancel()
            self.images.close()
            self.video.close()

    def cancel(self):
        self.images.workspace.cancel()
        self.video.cancel()

    def set_video_matches(self, options=None):
        """None clears the filter. An empty query result must show no boxes."""
        self.video_matches = tuple(key for _, key in (options or ()))
        self.matched_frames = {} if options is not None else None
        self.selected_track = None
        for key in self.video_matches:
            _, index, track, *_ = key.split('|')
            self.matched_frames.setdefault(int(index), set()).add(track)

    def upload(self, paths):
        if self.active:
            raise ValueError('请先停止当前任务，再更换素材。')
        paths = [str(p) for p in (paths or [])]
        videos = [p for p in paths if Path(p).suffix.lower() in VIDEO_SUFFIXES]
        images = [p for p in paths if Path(p).suffix.lower() not in VIDEO_SUFFIXES]
        if videos and images:
            raise ValueError('请不要同时混传图片和视频；请分开上传。')
        if videos:
            if len(videos) > 10 or sum(Path(p).stat().st_size for p in videos) > 500*1024**2:
                raise ValueError('一次最多上传 10 个视频，总大小不超过 500 MB。')
            self.video_paths = videos
            self.active_video = videos[0]
            self.paths, self.selected, self.error = [self.active_video], None, ''
            self.set_video_matches()
            self.kind = 'video'
            self.images.ids = []
            self.video.record = None
            return self.kind
        if len(paths) > 20 or sum(Path(p).stat().st_size for p in paths) > 200*1024**2:
            raise ValueError('最多 20 张图片，总大小不超过 200 MB。')
        self.video_paths = []
        self.active_video = None
        self.paths, self.selected, self.error = paths, None, ''
        self.set_video_matches()
        self.kind = 'image'
        self.images.ids = []
        # Uploaded media is distinct from the previous video's completed result.
        self.video.record = None
        return self.kind

    def select_video_source(self, path):
        if self.active:
            raise ValueError('请先停止当前任务，再切换视频。')
        if path in self.video_paths:
            self.active_video = path
            self.paths = [path]
            self.selected = None
            self.error = ''
            self.set_video_matches()
            self.video.record = None
        return self.active_video

    def start(self, scene, query, profile, fps=5, evidence_fps=1, seconds=120, small_objects=False):
        with self.lock:
            if self.closed.is_set():
                raise ValueError('此会话已关闭，请刷新网页后重试。')
            if self.active:
                raise ValueError('任务正在执行，请等待或停止。')
            if not self.paths:
                raise ValueError('先将图片或视频拖入左侧素材区。')
            self.profile = validate_profile(profile)
            self.error = ''
            self.selected = None
            self.set_video_matches()
            if self.kind == 'video':
                self.video.start(self.paths[0], self.profile, fps, evidence_fps, seconds,
                                 small_objects=small_objects, scene=scene, query=query)
            else:
                self.images.enqueue([(Path(p).name, Path(p).read_bytes()) for p in self.paths], scene, query, self.profile, small_objects=small_objects)
                self._images_run()

    def _images_run(self, retry=False):
        def work():
            try:
                for _ in self.images.workspace.execute(self.images.ids, retry=retry):
                    pass
            except Exception as error:
                self.error = str(error)
        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def retry(self):
        if self.active or self.kind != 'image':
            raise ValueError('重试用于已结束的图片批次；视频可重新开始。')
        self._images_run(retry=True)

    def follow(self, query, profile=None):
        if self.active or self.kind != 'image' or not self.selected:
            raise ValueError('先选择一张完成的通用识别图片。')
        index = self.images.ids.index(self.selected)
        [child] = self.images.workspace.followup(self.selected, query, profile or self.profile)
        self.images.ids[index] = child
        self.select(child)
        self._images_run()

    def change_scene(self, scene):
        if not self.active and self.kind == 'image' and self.selected:
            task = self.images.workspace.tasks[self.selected]
            if task['scene'] != scene:
                self.images.ids = []
                self.selected = None
                return True
        return False

    def choices(self):
        if self.kind == 'image':
            return self.images.choices()
        r = self.video.snapshot()
        return [(f'{f["time"]:.2f} 秒 · 关键帧 {i+1}', str(i)) for i, f in enumerate((r or {}).get('frames', []))]

    def select(self, value):
        available = [i for _, i in self.choices()]
        chosen = value if value in available else available[0] if available else None
        if chosen != self.selected:
            self.selected_track = None
        self.selected = chosen
        return self.selected

    def select_track(self, track):
        if self.kind != 'video' or self.selected is None or self.active:
            raise ValueError('请等待视频完成后选择关键帧。')
        frame = self.video.record['frames'][int(self.selected)]
        if not any(item['track_id'] == track for item in frame.get('objects', frame.get('persons', []))):
            raise ValueError('当前关键帧没有该轨迹，请重新选择。')
        self.selected_track = track

    def move(self, offset):
        self.selected_track = None
        choices = [v for _, v in self.choices()]
        if not choices:
            self.selected = None
        else:
            index = choices.index(self.selected) if self.selected in choices else 0
            self.selected = choices[min(max(index+offset, 0), len(choices)-1)]
        return self.selected

    def progress(self):
        if self.error:
            return self.error
        stop = self.video.stop if self.kind == 'video' else self.images.workspace.stop_event
        if self.active and stop.is_set():
            return '正在停止，等待当前识别步骤结束。'
        if self.kind == 'video':
            return video_status(self.video)
        if self.images.ids:
            return ('正在识别 · ' if self.active else '处理结束 · ')+self.images.summary()
        return f'已选 {len(self.paths)} 张图片 · 点击开始识别' if self.paths else '拖入图片或视频，即可开始'

    def visible_tracks(self, index, view):
        if view == 'result':
            if self.selected_track:
                return {self.selected_track}
            if self.matched_frames is not None:
                return self.matched_frames.get(index, set())
        return None

    def result(self, view='result'):
        """picture, summary, human evidence, editable boxes/people, tracks, raw."""
        if self.selected is None:
            return None, '结果将在这里显示', [], [], [], [], None
        if self.kind == 'video':
            r = self.video.snapshot()
            index = int(self.selected)
            rows, events, tracks = frame_details(self.video, index)
            if r.get('scene') in ('general', 'traffic'):
                frame = r['frames'][index]
                picture = self.video.frame_path(index, view == 'original')
                if view == 'review':
                    from PIL import Image, ImageDraw
                    latest = {v['track_id']: v for v in r['reviews'] if v['frame_index'] == index}
                    picture = Image.open(self.video.frame_path(index, True)).convert('RGB')
                    draw = ImageDraw.Draw(picture)
                    for obj in frame.get('objects', []):
                        review = latest.get(obj['track_id'])
                        decision = review['decision'] if review else ('not_satisfied' if obj.get('status') == 'violation' else ('unknown' if video_object_needs_review(obj) or obj.get('status') == 'uncertain' else 'satisfied'))
                        color = {'unknown': 'orange', 'satisfied': 'lime', 'not_satisfied': 'red'}[decision]
                        draw.rectangle(obj['bbox'], outline=color, width=3)
                        draw.text(obj['bbox'][:2], 'T'+obj['track_id']+(' R' if review else ''), fill=color)
                objects = frame.get('objects', [])
                allowed = self.visible_tracks(index, view)
                if allowed is not None:
                    objects = [o for o in objects if str(o['track_id']) in allowed]
                if r.get('scene') == 'traffic':
                    viol = sum(o.get('status') == 'violation' for o in objects)
                    unc = sum(o.get('status') == 'uncertain' for o in objects)
                    t_rows = [
                        [f"T{o['track_id']}", o.get('label_zh', o['label']),
                         {'violation': '违规车辆', 'uncertain': '待复核', 'compliant': '未见明显违规'}.get(o.get('status'), '待复核'),
                         '视频跟踪', o.get('reason_summary', '')]
                        for o in objects
                    ]
                    return (picture,
                            f"{frame['time']:.2f} 秒 · 共 {len(objects)} 辆车 · 违规 {viol} 辆" + (f' · 待复核 {unc} 辆' if unc else ''),
                            t_rows, [], [], tracks, r)
                pending = sum(bool(video_object_needs_review(obj)) for obj in objects)
                count = f'{len(objects) - pending} 个匹配目标' + (f' · {pending} 个待复核' if pending else '')
                return (picture,
                        f"{frame['time']:.2f} 秒 · {count} · 原任务 {r.get('query', '')}",
                        rows, [], [], tracks, r)
            summary = f"{r['frames'][index]['time']:.2f} 秒 · 全帧 {len(rows)} 名人员 · {len(events)} 个疑似事件"
            allowed = self.visible_tracks(index, view)
            if allowed is not None:
                total = sum(str(p['track_id']) in allowed for p in r['frames'][index]['persons'])
                summary += f' · 当前筛选 {total} 人'
            picture = self.video.frame_path(index, view == 'original')
            if view == 'review':
                from PIL import Image, ImageDraw
                latest = {v['track_id']: v for v in r['reviews'] if v['frame_index'] == index}
                picture = Image.open(self.video.frame_path(index, True)).convert('RGB')
                draw = ImageDraw.Draw(picture)
                for person in r['frames'][index]['persons']:
                    review = latest.get(person['track_id'])
                    decision = review['decision'] if review else person['decision']['status']
                    color = {'unknown':'orange','satisfied':'lime','not_satisfied':'red'}[decision]
                    draw.rectangle(person['bbox'], outline=color, width=3)
                    draw.text(person['bbox'][:2], 'T'+person['track_id']+(' R' if review else ''), fill=color)
                summary += f' · 本帧 {len(latest)} 人已有人工复核（R）'
            return picture, summary, rows, [], [], tracks, r
        task, boxes, persons = self.images.details(self.selected)
        r = task.get('result') or {}
        rows = [[str(o['object_id']), o['label'], STATUS_TEXT[o['status']], str(o['source']),
                 '详细模型依据见完整记录'] for o in r.get('objects', [])]
        if task.get('scene') == 'traffic' and r.get('vehicles'):
            rows = [
                [f"V{v['vehicle_id']}", v.get('label_zh', v['label']),
                 {'violation': '违规车辆', 'uncertain': '待复核', 'compliant': '未见明显违规'}.get(v.get('status'), '待复核'),
                 '违规规则分析', v.get('reason_summary', '')]
                for v in r.get('vehicles', [])
            ]
        for p in r.get('persons', []):
            from src.video_presenter import OBSERVED
            rows.append(['P'+str(p['person_id']), '人员穿戴', '逐项检查', '装备关联',
                         '；'.join(name+'：'+OBSERVED.get(p.get(key+'_status'), '证据不足') for key, name in [('helmet', '安全帽'), ('vest', '背心')])])
        summary = task.get('error') or r.get('message', '')
        if r.get('decision'):
            summary = STATUS_TEXT[r['decision']['status']]+' · '+summary
        if task['reviews'] and task['reviews'][-1].get('decision'):
            summary = '人工复核：'+STATUS_TEXT[task['reviews'][-1]['decision']['status']]+'\n'+summary
        picture = None if task.get('input_error') else self.images.workspace.render(self.selected, view)
        return picture, summary, rows, boxes, persons, [], task

    def web_stage(self, view='result'):
        """Render an aspect-adaptive HTML stage (click to zoom/restore, hover box for tooltip)."""
        if self.selected is None:
            return ''
        from PIL import Image
        from src.interactive_preview import interactive_boxes_html
        from src.video_presenter import OBSERVED

        if self.kind == 'video':
            r = self.video.snapshot() or {}
            frames = r.get('frames') or []
            index = int(self.selected)
            if not (0 <= index < len(frames)):
                return ''
            orig_path = self.video.frame_path(index, True)
            if not orig_path:
                return ''
            with Image.open(orig_path) as src:
                image = src.convert('RGB').copy()
            if view == 'original':
                return interactive_boxes_html(image, [], show_legend=False)
            frame = frames[index]
            latest = ({v['track_id']: v for v in r.get('reviews', []) if v['frame_index'] == index}
                      if view == 'review' else {})
            boxes = []
            allowed = self.visible_tracks(index, view)
            if r.get('scene') == 'traffic':
                for obj in frame.get('objects', []):
                    if allowed is not None and str(obj['track_id']) not in allowed:
                        continue
                    rev = latest.get(obj['track_id'])
                    v_state = obj.get('status', 'compliant')
                    decision = rev['decision'] if rev else v_state
                    reasons = obj.get('violation_reasons') or []
                    tag = '/'.join(reasons) if decision in ('violation', 'not_satisfied') and reasons else (
                        '待复核' if decision in ('uncertain', 'unknown') else '正常'
                    )
                    boxes.append({
                        'bbox': obj['bbox'],
                        'label': f"轨迹 T{obj['track_id']} · {tag}" + ('（已复核）' if rev else ''),
                        'detail': f"车型：{obj.get('label_zh', obj['label'])} ｜ {obj.get('reason_summary', '正常')}",
                        'state': decision,
                    })
            elif r.get('scene') == 'general':
                for obj in frame.get('objects', []):
                    if allowed is not None and str(obj['track_id']) not in allowed:
                        continue
                    rev = latest.get(obj['track_id'])
                    decision = (rev['decision'] if rev else
                                ('unknown' if video_object_needs_review(obj) else 'satisfied'))
                    boxes.append({
                        'bbox': obj['bbox'],
                        'label': f"轨迹 T{obj['track_id']} · {obj['label']}" + ('（已复核）' if rev else ''),
                        'detail': f"状态：{STATUS_TEXT.get(decision, decision)}",
                        'state': decision,
                    })
            else:
                for p in frame.get('persons', []):
                    if allowed is not None and str(p['track_id']) not in allowed:
                        continue
                    rev = latest.get(p['track_id'])
                    decision = rev['decision'] if rev else p['decision']['status']
                    ev = p.get('evidence') or {}
                    detail = ' ｜ '.join(
                        f"{name}：{OBSERVED.get(ev.get(k+'_status'), '证据不足')}"
                        for k, name in (('helmet', '安全帽'), ('vest', '反光背心'))
                    )
                    boxes.append({
                        'bbox': p['bbox'],
                        'label': f"轨迹 T{p['track_id']} · {STATUS_TEXT.get(decision, decision)}" + ('（已复核）' if rev else ''),
                        'detail': detail,
                        'state': decision,
                    })
            return interactive_boxes_html(image, boxes, show_legend=False)

        task = self.images.workspace.tasks.get(self.selected) or {}
        if task.get('input_error'):
            return ''
        orig_file = self.images.workspace.directory / self.selected / 'original.png'
        if not orig_file.is_file():
            return ''
        with Image.open(orig_file) as src:
            image = src.convert('RGB').copy()
        if view == 'original':
            return interactive_boxes_html(image, [], show_legend=False)
        if view == 'review' and task.get('reviews'):
            rev = task['reviews'][-1]
            p_map = {str(p['person_id']): p for p in rev.get('persons') or []}
            boxes = []
            for idx, b in enumerate(rev.get('boxes') or [], 1):
                p_info = p_map.get(str(idx)) if b.get('label') == 'person' else None
                detail = (f"安全帽：{OBSERVED.get(p_info['helmet_status'], p_info['helmet_status'])} ｜ "
                          f"背心：{OBSERVED.get(p_info['vest_status'], p_info['vest_status'])}"
                          if p_info else '人工复核目标')
                boxes.append({
                    'bbox': b['bbox'],
                    'label': f"#{idx} {b['label']}（已复核）",
                    'detail': detail,
                    'state': 'satisfied',
                })
            return interactive_boxes_html(image, boxes, show_legend=False)

        r = task.get('result') or {}
        if task.get('scene') == 'traffic' and r.get('vehicles'):
            boxes = []
            for v in r.get('vehicles', []):
                v_state = v.get('status', 'compliant')
                reasons = v.get('violation_reasons') or []
                tag = '/'.join(reasons) if v_state == 'violation' and reasons else (
                    '待复核' if v_state == 'uncertain' else '正常'
                )
                boxes.append({
                    'bbox': v['bbox'],
                    'label': f"车辆#{v['vehicle_id']} · {tag}",
                    'detail': f"车型：{v.get('label_zh', v['label'])} ｜ {v.get('reason_summary', '正常')}",
                    'state': v_state,
                    'score': v.get('score'),
                })
        elif task.get('scene') == 'construction' and r.get('persons'):
            from src.camera_construction import build_live_construction_boxes
            boxes = build_live_construction_boxes({
                'detections': r.get('objects') or [],
                'spatial_report': {'person_results': r.get('persons') or []},
            })
        else:
            boxes = [
                {
                    'bbox': o['bbox'],
                    'label': f"#{o['object_id']} {o['label']}",
                    'detail': f"状态：{STATUS_TEXT.get(o.get('status'), '待复核')} ｜ 来源：{o.get('source', 'model')}",
                    'state': o.get('status', 'unknown'),
                    'score': o.get('score'),
                }
                for o in (r.get('objects') or [])
            ]
        return interactive_boxes_html(image, boxes, show_legend=False)

    def inspect_point(self, x, y):
        if self.selected is None:
            return ''
        if self.kind == 'video':
            rec = self.video.snapshot() or {}
            frames = rec.get('frames') or []
            idx = int(self.selected)
            if not (0 <= idx < len(frames)):
                return ''
            candidates = []
            for p in frames[idx].get('objects', frames[idx].get('persons', [])):
                bx = p['bbox']
                if bx[0] - 6 <= x <= bx[2] + 6 and bx[1] - 6 <= y <= bx[3] + 6:
                    area = max(1.0, (bx[2] - bx[0]) * (bx[3] - bx[1]))
                    st = (p.get('decision') or {}).get('status', 'unknown')
                    candidates.append((area, f"轨迹 {p['track_id']} · {STATUS_TEXT.get(st, st)}（{round(bx[2]-bx[0])}×{round(bx[3]-bx[1])} px）"))
            return min(candidates)[1] if candidates else '未点中目标框（请点击框内区域）'
        task = self.images.workspace.tasks.get(self.selected) or {}
        r = task.get('result') or {}
        persons_map = {p['person_id']: p for p in r.get('persons') or []}
        candidates = []
        for o in r.get('objects') or []:
            bx = o['bbox']
            if bx[0] - 6 <= x <= bx[2] + 6 and bx[1] - 6 <= y <= bx[3] + 6:
                area = max(1.0, (bx[2] - bx[0]) * (bx[3] - bx[1]))
                oid = o.get('object_id')
                p_info = persons_map.get(oid) if o.get('label') == 'person' else None
                extra = ''
                if p_info:
                    extra = f" ｜ 安全帽：{p_info.get('helmet_status')} · 背心：{p_info.get('vest_status')}"
                candidates.append((area, f"#{oid} {o['label']} · {STATUS_TEXT.get(o.get('status'), '')}{extra}（{round(bx[2]-bx[0])}×{round(bx[3]-bx[1])} px）"))
        return min(candidates)[1] if candidates else '未点中目标框（小目标已隐藏框边文字，点击任意框查看详情）'

    def review(self, boxes, persons, track, verdict, note):
        if self.active or self.selected is None:
            raise ValueError('请先等待任务结束并选择结果。')
        if self.kind == 'video':
            self.video.review(int(self.selected), track, verdict, note)
        else:
            self.images.review(self.selected, boxes, persons, note)
        return '复核已记录，请点击保存结果。'

    def save(self, all_images=False):
        if self.active or self.selected is None:
            raise ValueError('请等待任务结束并选择结果。')
        if self.kind == 'video':
            return 'v:'+self.video.save()
        ids = self.images.ids if all_images else [self.selected]
        saved = [self.images.store.save(self.images.workspace, i) for i in ids if self.images.workspace.tasks[i]['status'] == 'success']
        if not saved:
            raise ValueError('没有可保存的成功结果。')
        return 'i:'+saved[0]

    def history(self):
        return [('图片 · '+name, 'i:'+key) for name, key in self.images.history()] + [('视频 · '+name, 'v:'+key) for name, key in self.video.history()]

    def event_panel(self, rich=False):
        from src.video_reports import event_rows, event_choices, report_text, report_html
        record = self.video.snapshot() if self.kind == 'video' else None
        return event_rows(record), event_choices(record), (report_html(record) if rich else report_text(record))

    def open_event(self, identity):
        from src.video_reports import event_target
        if self.kind != 'video':
            raise ValueError('事件定位仅用于视频任务。')
        selected, track = event_target(self.video.snapshot(), identity)
        self.selected = selected
        self.selected_track = track
        return selected, track

    def export_report(self):
        import json
        from src.video_reports import runtime_report, event_rows, EVENT_HEADERS
        if self.kind != 'video' or not self.video.record or self.active:
            raise ValueError('请先完成或停止视频任务，再下载报告。')
        record = self.video.snapshot()
        report = runtime_report(record)
        report['event_headers'] = EVENT_HEADERS
        report['event_rows'] = event_rows(record)
        path = self.video.directory / ('report_' + record['id'] + '.json')
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        return str(path)

    def open(self, key):
        if self.active:
            raise ValueError('请先停止当前任务。')
        if not key:
            raise ValueError('请选择历史记录。')
        self.paths = []
        self.set_video_matches()
        if key.startswith('i:'):
            self.kind = 'image'
            self.selected = self.images.open_history(key[2:])
            self.profile = copy.deepcopy(self.images.workspace.tasks[self.selected]['profile'])
        else:
            self.kind = 'video'
            self.video.load(key[2:])
            self.profile = copy.deepcopy(self.video.record['profile'])
            self.select(None)

    def export(self, key=None):
        key = key or self.save()
        return self.images.export([key[2:]]) if key.startswith('i:') else self.video.export(key[2:])

    def restore(self, path):
        with zipfile.ZipFile(path) as z:
            video = 'record.json' in z.namelist()
        return self.video.import_project(path) if video else self.images.store.import_zip(path)
