"""Compact, responsive Gradio shell around the existing image/video services."""
from pathlib import Path

import gradio as gr
from src.studio import Studio
from src.site_profiles import DEFAULT_PROFILE
from src.image_workbench_web import CHECKS, STYLES
from src.video_workspace import TEXT
from src.video_reports import EVENT_HEADERS
from src.video_search import missing_category, render_track, search_video
from src.query_plan import FollowCancelled, TrackSelectionRequired
from src.review_samples import load_sample, collect_sample, export_samples

STUDIO_CSS = Path(__file__).with_name("workspace.css").read_text(encoding="utf-8")


class StudioBlocks(gr.Blocks):
    def launch(self, *args, **kwargs):
        kwargs.setdefault('css', STUDIO_CSS)
        kwargs.setdefault('theme', gr.themes.Base(primary_hue='teal', neutral_hue='slate', font=['Segoe UI', 'Microsoft YaHei', 'sans-serif']))
        kwargs.setdefault('footer_links', [])
        kwargs.setdefault('show_error', True)
        return super().launch(*args, **kwargs)


def build_studio():
    # Gradio deep-copies the default on first use. An early upload can arrive
    # before a callable State default has been initialized by the load event.
    c = gr.State(Studio(), time_to_live=3600, delete_callback=lambda x: x.close())
    stamp = gr.State('')
    with gr.Tab('图片与视频识别', id='studio'):
        with gr.Row(elem_id='studio-shell'):
            with gr.Column(scale=3, min_width=290, elem_id='studio-input'):
                gr.Markdown('### 素材与任务')
                files = gr.File(file_count='multiple', file_types=['image', '.mp4', '.avi', '.mov', '.mkv', '.webm'], type='filepath',
                                label='拖入图片或视频', elem_id='studio-upload')
                video_pick = gr.Dropdown([], label='当前分析视频（可切换）', visible=False, interactive=True)
                scene = gr.Radio([('通用识别', 'general'), ('工地检查', 'construction'), ('违规车辆', 'traffic')], value='general', label='识别用途', show_label=False)
                query = gr.Textbox(value='框出所有人', label='你想找什么？', show_label=False, placeholder='你想找什么？例如：框出所有猫', lines=1)
                hint = gr.Markdown('最多 20 张图片或 10 个视频 · 请勿混传', elem_classes='compact-note')
                with gr.Row():
                    run = gr.Button('开始识别', variant='primary', scale=3, min_width=100)
                    stop = gr.Button('停止', scale=1, min_width=60)
                progress = gr.Textbox(label='任务状态', show_label=False, lines=2, interactive=False, elem_id='studio-status')
                with gr.Accordion('识别设置', open=False):
                    with gr.Row():
                        threshold = gr.Slider(.1,.9,value=.3,step=.01,label='检测阈值')
                        text_threshold = gr.Slider(.1,.9,value=.25,step=.01,label='文本阈值')
                    with gr.Row():
                        name = gr.State('默认工地')
                        ppe = gr.Checkbox(value=True,label='专用装备复核')
                        small_objects = gr.Checkbox(value=False,label='小目标增强（实验）',info='使用原始分辨率分块检测，标注视频长边最高 1920 像素。处理耗时增加，新增框需复核。')
                    checks = gr.CheckboxGroup(CHECKS,value=['helmet','vest'],label='检查项')
                    styles = gr.CheckboxGroup(STYLES,value=DEFAULT_PROFILE['allowed_styles'],label='允许的工作服款式（当前模型需复核）')
                    with gr.Accordion('视频检测与复核', open=False, visible=False) as video_settings:
                        fps = gr.Slider(1,10,value=5,step=1,label='目标检测 / 秒')
                        efps = gr.Slider(.2,2,value=1,step=.2,label='复核留图 / 秒（工地含穿戴检查）')
                        seconds = gr.Slider(1,300,value=120,step=1,label='视频处理时长上限（秒）',
                                            info='视频超过上限时只处理开头。要导出整段，请将上限设为不少于原视频时长。')
                    reset = gr.Button('恢复默认')
                gr.HTML('<a class="ov-mobile-jump" href="#studio-main">查看结果与记录 ↓</a>')
            with gr.Column(scale=8, min_width=420, elem_id='studio-main'):
                with gr.Tabs(selected='result', elem_id='studio-tabs') as panels:
                    with gr.Tab('识别结果', id='result'):
                        with gr.Column(visible=False, elem_id='video-search') as search_panel:
                            with gr.Row():
                                search = gr.Textbox(label='视频检索与追踪', interactive=True, scale=4, min_width=160,
                                    placeholder='帮我盯住左边穿蓝衣服的师傅，或追踪 1:2')
                                find = gr.Button('查询并定位', variant='primary', min_width=110)
                                clear_search = gr.Button('清除筛选', min_width=90)
                            answer = gr.Markdown('识别完成后，输入目标或轨迹编号，按回车定位。')
                            hits = gr.Dropdown([], label='匹配时点 · 选择后跳转', interactive=True, visible=False)
                            with gr.Row():
                                replay_matches = gr.Button('回放全部匹配目标', visible=False, variant='primary')
                                focus = gr.Button('从所选时点回放该轨迹', visible=False)
                            focused = gr.Video(label='检索回放', interactive=False, visible=False)
                            rerun = gr.Button('用新目标重新识别原视频', visible=False)
                        playback = gr.Video(label='完整标注视频（含全部目标）', visible=False, interactive=False, buttons=[])
                        video_download = gr.DownloadButton('下载标注视频（MP4）', visible=False)
                        with gr.Accordion('图片查看', open=True) as frame_panel:
                            with gr.Row(elem_id='studio-result-nav'):
                                previous = gr.Button('←', min_width=42, scale=0)
                                selected = gr.Dropdown([], label='图片 / 视频关键帧', scale=6, show_label=False)
                                next_button = gr.Button('→', min_width=42, scale=0)
                            view = gr.Radio([('标注', 'result'), ('原图', 'original'), ('复核', 'review')], value='result', label='视图', scale=3, min_width=0, show_label=False, elem_id='studio-view')
                            picture = gr.HTML(elem_id='studio-picture')
                        summary = gr.Textbox(label='结论摘要', show_label=False, lines=2, max_lines=5, interactive=False)
                        with gr.Row(elem_id='studio-actions'):
                            save = gr.Button('保存结果', variant='primary')
                            save_all = gr.Button('保存本批')
                            export = gr.Button('下载当前项目')
                        download = gr.File(label='项目下载', visible=False)
                        with gr.Accordion('视频事件与报告', open=False, visible=False) as video_events:
                            gr.Markdown('选择事件可定位到确认时的人员关键帧。人工复核只适用于该帧，不会改写整段事件。')
                            event_table = gr.Dataframe(headers=EVENT_HEADERS, interactive=False, label='疑似事件', max_height=240)
                            with gr.Row(elem_id='studio-event-actions'):
                                event_pick = gr.Dropdown([], label='选择事件', scale=3, min_width=180)
                                event_open = gr.Button('定位人员并复核', variant='primary', scale=1, min_width=150)
                            runtime = gr.HTML()
                            report_export = gr.Button('下载运行报告')
                            report_file = gr.File(label='运行报告 JSON', visible=False)
                    with gr.Tab('依据与复核', id='review'):
                        with gr.Accordion('继续追问 / 失败重试', open=False) as image_follow:
                            follow_query = gr.Textbox(label='对当前通用图片追问', placeholder='只保留左边的 / 有几个')
                            with gr.Row():
                                follow = gr.Button('追问当前图片')
                                retry = gr.Button('重试失败图片')
                        evidence = gr.Dataframe(headers=['编号', '类别 / 结论', '状态 / 检查项', '来源 / 匹配', '依据'], interactive=False, label='判断依据', max_height=260)
                        with gr.Group() as image_review:
                            boxes = gr.Dataframe(headers=['类别', '左', '上', '右', '下'], type='array', interactive=True, label='对象框与类别', max_height=200)
                            persons = gr.Dataframe(headers=['人员编号', '安全帽', '背心', '工作服', '款式'], type='array', interactive=True, label='穿戴状态：present / absent / unknown', max_height=150)
                        with gr.Group(visible=False) as video_review:
                            track = gr.Dropdown([], label='当前关键帧目标')
                            verdict = gr.Radio([(v,k) for k,v in TEXT.items()], value='unknown', label='人工结论')
                            seek_video = gr.Button('在标注视频中查看此时点', size='sm', visible=False)
                        note = gr.Textbox(label='复核说明', placeholder='记录修改依据，原始模型结果始终保留')
                        review = gr.Button('记录复核版本')
                        with gr.Accordion('纠错样本库', open=False):
                            gr.Markdown('载入当前原图后，按像素修改类别和坐标。工地样本请补全 person、helmet、safety vest、head（裸头）。会话结束前请下载。')
                            load_labels = gr.Button('载入当前图片或关键帧')
                            sample_key = gr.State(None)
                            original = gr.Image(interactive=False, label='标注原图')
                            annotations = gr.Dataframe(headers=['类别','左','上','右','下'], type='array', interactive=True)
                            sample_status = gr.Textbox(label='收录状态', interactive=False)
                            confirm = gr.Button('确认完整标注并收录')
                            export_labels = gr.Button('导出本次会话的 YOLO 样本')
                            dataset = gr.File(label='训练样本下载', interactive=False)
                        with gr.Accordion('当前图片或关键帧记录', open=False):
                            detail = gr.JSON()
                    with gr.Tab('历史与备份', id='history'):
                        gr.Markdown('### 已保存的项目\n视频项目备份包含标注成片和复核记录。Colab 重启前请下载项目备份。')
                        history = gr.Dropdown([],label='选择历史记录')
                        with gr.Row():
                            refresh_history = gr.Button('刷新历史')
                            open_history = gr.Button('打开项目',variant='primary')
                            export_history = gr.Button('下载项目')
                        history_download = gr.File(label='项目下载',visible=False)
                        archive = gr.File(label='恢复图片 / 视频项目 ZIP',file_types=['.zip'])
                        restore = gr.Button('导入备份')
        timer = gr.Timer(1)

        config_inputs = [name, checks, styles, threshold, text_threshold, ppe]
        def profile(ctrl,*values):
            return ctrl.images.profile(*values)
        def values(p):
            return tuple(p[k] for k in ('name','checks','allowed_styles','threshold','text_threshold','use_ppe'))
        display_outputs = [picture,summary,evidence,boxes,persons,track,detail,image_review,video_review]
        def show(ctrl, choice, mode, *, auto_select=True):
            ctrl.select(choice)
            _, text, rows, b, p, tracks, raw = ctrl.result(mode)
            if ctrl.kind == 'video' and raw:
                raw = raw['frames'][int(ctrl.selected)]
            stage_html = ctrl.web_stage(mode)
            target = ctrl.selected_track if ctrl.selected_track in tracks else tracks[0] if tracks and auto_select else None
            return stage_html,text,rows,b,p,gr.update(choices=tracks,value=target),raw,gr.update(visible=ctrl.kind=='image'),gr.update(visible=ctrl.kind=='video')
        def changed(ctrl, paths):
            if not paths and not ctrl.paths and ctrl.selected is not None:
                # Clearing the upload display when opening history must not clear that history.
                return (gr.skip(),)*16
            try:
                kind = ctrl.upload(paths)
            except ValueError as error:
                gr.Warning(str(error))
                return (gr.skip(), gr.skip(), gr.skip(), f'提示：{error}', gr.skip(),
                        *(gr.skip(),)*len(display_outputs), gr.skip(), gr.skip())
            v_choices = [(Path(p).name, p) for p in ctrl.video_paths]
            v_update = gr.update(choices=v_choices, value=ctrl.active_video, visible=len(v_choices) > 1)
            hint_text = (
                f'已加载 {len(v_choices)} 个视频（当前：{Path(ctrl.active_video).name}）· 可选通用识别、工地检查或违规车辆'
                if kind == 'video' and len(v_choices) > 1 else
                '视频 · 可选择通用识别、工地检查或违规车辆' if kind == 'video' else
                '图片 · 支持单图和小批量'
            )
            return (v_update,
                gr.update(value='general',interactive=True),
                gr.update(visible=True),
                hint_text,gr.update(choices=[],value=None),
                *show(ctrl,None,'result'),gr.update(visible=False),gr.update(selected='result'))
        files.change(lambda ctrl, paths: (*changed(ctrl, paths), ctrl),
                     [c,files],[video_pick,scene,query,hint,selected]+display_outputs+[download,panels,c])
        def pick_video(ctrl, path):
            try:
                chosen = ctrl.select_video_source(path)
            except ValueError as error:
                gr.Warning(str(error))
                return (gr.skip(),) * (2 + len(display_outputs)) + (ctrl,)
            note = f'已切换分析视频：{Path(chosen).name} · 点击开始识别' if chosen else '拖入图片或视频'
            return (note, gr.update(choices=[], value=None), *show(ctrl, None, 'result'), ctrl)
        video_pick.change(pick_video, [c, video_pick], [hint, selected] + display_outputs + [c])
        def scene_changed(ctrl,value):
            ctrl.change_scene(value)
            return gr.update(visible=value=='general')
        scene.change(scene_changed,[c,scene],query)
        def begin(ctrl, s,q,*args):
            try:
                ctrl.start(s,q,profile(ctrl,*args[:6]),*args[6:])
            except ValueError as error:
                raise gr.Error(str(error)) from None
            return '',gr.update(selected='result')
        run.click(begin,[c,scene,query]+config_inputs+[fps,efps,seconds,small_objects],[stamp,panels])
        stop.click(lambda ctrl:(ctrl.cancel(),'')[1],c,stamp,queue=False)
        follow.click(lambda ctrl,q,*v:(ctrl.follow(q,profile(ctrl,*v)),'')[1],[c,follow_query]+config_inputs,stamp)
        retry.click(lambda ctrl:(ctrl.retry(),'')[1],c,stamp)
        def poll(ctrl, old, mode):
            choices = ctrl.choices()
            ctrl.select(ctrl.selected)
            signature = repr((choices,ctrl.selected,ctrl.active))
            updates = show(ctrl,ctrl.selected,mode) if signature != old else [gr.skip()]*len(display_outputs)
            return ctrl.progress(),gr.update(choices=choices,value=ctrl.selected) if signature!=old else gr.skip(),signature,gr.update(interactive=not ctrl.active),gr.update(interactive=not ctrl.active),*updates
        playback_state = gr.State(('image', None))

        video_outputs = [playback, video_download, frame_panel, video_settings, video_events,
                         seek_video, image_follow, save_all, search_panel, search, answer, hits, rerun, focus, replay_matches, focused, playback_state]

        def playback_update(ctrl, previous_state):
            is_video = ctrl.kind == 'video'
            path = ctrl.video.preview_video_path() if is_video and not ctrl.active else None
            record = ctrl.video.record or {}
            state = (ctrl.kind, path, record.get('id'), ctrl.active)
            if state == previous_state:
                return [gr.skip()] * len(video_outputs)
            return (gr.update(value=path, visible=bool(path)),
                    gr.update(value=path, visible=bool(path)),
                    gr.update(label='复核关键帧' if is_video else '图片查看', open=not path),
                    gr.update(visible=is_video), gr.update(visible=is_video and not ctrl.active, open=False),
                    gr.update(visible=bool(path)), gr.update(visible=not is_video), gr.update(visible=not is_video),
                    gr.update(visible=is_video), '', '识别完成后，输入目标或轨迹编号，按回车定位。',
                    gr.update(choices=[], value=None, visible=False), gr.update(visible=False),
                    gr.update(visible=False), gr.update(visible=False), gr.update(value=None, visible=False), state)

        timer.tick(playback_update, [c, playback_state], video_outputs, queue=False)
        timer.tick(poll,[c,stamp,view],[progress,selected,stamp,files,run]+display_outputs,queue=False)
        selected.input(show,[c,selected,view],display_outputs)
        def choose_track(ctrl, target, mode):
            try:
                ctrl.select_track(target)
            except ValueError as error:
                raise gr.Error(str(error)) from None
            return ctrl.web_stage(mode), ctrl.result(mode)[1]

        track.input(choose_track, [c, track, view], [picture, summary])
        view.input(lambda ctrl,mode:(ctrl.web_stage(mode), ctrl.result(mode)[1]),[c,view],[picture,summary])
        previous.click(lambda ctrl:ctrl.move(-1),c,selected).then(show,[c,selected,view],display_outputs)
        next_button.click(lambda ctrl:ctrl.move(1),c,selected).then(show,[c,selected,view],display_outputs)
        review.click(lambda ctrl,b,p,t,v,n:gr.Info(ctrl.review(b,p,t,v,n)),[c,boxes,persons,track,verdict,note]).then(show,[c,selected,view],display_outputs)
        save.click(lambda ctrl:gr.Info('已保存 '+ctrl.save()),c)
        save_all.click(lambda ctrl:gr.Info('本批已保存 '+ctrl.save(True)),c)
        export.click(lambda ctrl:gr.update(value=ctrl.export(),visible=True),c,download)
        refresh_history.click(lambda ctrl:gr.update(choices=ctrl.history()),c,history)
        def opened(ctrl,key):
            ctrl.open(key)
            s=ctrl.video.record.get('scene','construction') if ctrl.kind=='video' else ctrl.images.workspace.tasks[ctrl.selected]['scene']
            q=ctrl.video.record.get('query','') if ctrl.kind=='video' else ctrl.images.workspace.tasks[ctrl.selected]['query']
            return (gr.update(choices=ctrl.choices(),value=ctrl.selected),gr.update(selected='result'),*values(ctrl.profile),
                    gr.update(value=None),gr.update(value=s,interactive=True),gr.update(value=q,visible=s=='general'))
        open_history.click(lambda ctrl, key: (*opened(ctrl, key), ctrl),[c,history],
                           [selected,panels]+config_inputs+[files,scene,query,c]).then(show,[c,selected,view],display_outputs)
        export_history.click(lambda ctrl,key:gr.update(value=ctrl.export(key),visible=True),[c,history],history_download)
        def restore_project(ctrl, path):
            ctrl.restore(path)
            gr.Info('备份已恢复')
            return gr.update(choices=ctrl.history())

        restore.click(restore_project, [c, archive], history)
        reset.click(lambda: (*values(DEFAULT_PROFILE), False, 5, 1, 120),
                    outputs=config_inputs + [small_objects, fps, efps, seconds])

        def events(ctrl, current):
            rows, choices, report = ctrl.event_panel(rich=True)
            value = current if current in [key for _,key in choices] else None
            return rows,gr.update(choices=choices,value=value),report
        video_events.expand(events,[c,event_pick],[event_table,event_pick,runtime],queue=False)
        def locate_event(ctrl, identity, mode):
            choice, target = ctrl.open_event(identity)
            updates = list(show(ctrl, choice, mode))
            updates[5] = gr.update(choices=ctrl.result(mode)[5],value=target)
            return choice,gr.update(selected='review'),*updates
        event_open.click(locate_event,[c,event_pick,view],[selected,panels]+display_outputs)

        # Preserve conversational order and update playback controls with each answer.
        video_queue = dict(concurrency_id='video-conversation', concurrency_limit=1)
        controls = [focus, replay_matches, focused]

        def refresh_focus(ctrl, hit):
            available = bool(ctrl.paths and ctrl.video_matches)
            multiple = len(ctrl.video_matches) > 1 or any(key.count('|') >= 5 for key in ctrl.video_matches)
            return gr.update(visible=available and hit in ctrl.video_matches), gr.update(visible=available and multiple), gr.update(value=None, visible=False)

        def locate_hit(ctrl, value, mode):
            record = ctrl.video.record
            if value not in ctrl.video_matches or not record or ctrl.active or not value.startswith(record['id'] + '|'):
                raise gr.Error('请等待当前视频完成后重新查询。')
            _, index, target, *bounds = value.split('|')
            frame = record['frames'][int(index)]
            ctrl.select(index)
            ctrl.selected_track = target
            at = float(bounds[2]) if bounds[1:2] == ['clip'] else frame['time']
            seek = gr.update(playback_position=at) if ctrl.video.preview_video_path() else gr.skip()
            return index, seek, gr.update(open=True), 'result', *show(ctrl, index, 'result'), *refresh_focus(ctrl, value)

        location = [selected, playback, frame_panel, view] + display_outputs + controls

        def search_frames(ctrl, question, mode):
            options = []
            cancelled = False
            if ctrl.active or not ctrl.video.record:
                summary = '请先完成视频识别。'
            else:
                try:
                    record = ctrl.video.snapshot()
                    summary, options = search_video(record, question, video=ctrl.video,
                                                    selected_track=ctrl.selected_track, previous=ctrl.video_matches,
                                                    selected_index=ctrl.selected)
                    if (ctrl.video.record or {}).get('id') != record['id']:
                        raise gr.Error('视频已切换，请重新查询。')
                except FollowCancelled as error:
                    cancelled = True
                    summary = str(error)
                except TrackSelectionRequired as error:
                    if (ctrl.video.record or {}).get('id') != record['id']:
                        raise gr.Error('视频已切换，请重新查询。') from error
                    return (str(error), gr.skip(), gr.update(visible=False), *[gr.skip()] * len(location))
                except (RuntimeError, OSError) as error:
                    raise gr.Error('视觉复核未完成，请缩短查询时段或检查模型运行状态。') from error
                except ValueError as error:
                    summary = str(error)
            ctrl.set_video_matches(None if cancelled else options)
            tracks = {key.split('|')[2] for key in ctrl.video_matches}
            first = options[0][1] if len(tracks) == 1 else None
            if len(tracks) > 1:
                ctrl.selected_track = None
                summary += ' 匹配多条轨迹，请先在「匹配时点」选定一条再用“他”追问。'
                if all(key.count('|') <= 4 for key in ctrl.video_matches):
                    summary += ' 也可追问“这些目标里，跟住最左边那个”。'
                index = ctrl.video_matches[0].split('|')[1]
                seek = gr.update(playback_position=record['frames'][int(index)]['time']) if ctrl.video.preview_video_path() else gr.skip()
                result = [index, seek, gr.update(open=True), 'result',
                          *show(ctrl, index, 'result', auto_select=False), *refresh_focus(ctrl, None)]
            else:
                result = locate_hit(ctrl, first, mode) if first else [gr.skip()] * len(location)
                if not first:
                    result[-len(controls):] = refresh_focus(ctrl, None)
                if not first and ctrl.kind == 'video' and ctrl.selected is not None and not ctrl.active:
                    result[4] = ctrl.web_stage(mode)
                    result[5] = ctrl.result(mode)[1]
                    result[9] = gr.update(value=None)
            retry_target = bool(not cancelled and ctrl.paths and ctrl.video.record and not ctrl.active
                                and not options and missing_category(ctrl.video.record, question))
            if retry_target:
                summary += ' 当前视频没有该类别记录，可用新目标重新识别原视频。'
            return (summary, gr.update(choices=options, value=first, visible=bool(options)),
                    gr.update(visible=retry_target), *result)

        # Block edits before the network round trip. Release on both success and failure.
        searched = gr.on([search.submit, find.click], search_frames, [c, search, view],
                         [answer, hits, rerun] + location, trigger_mode="once", **video_queue,
                         js="""(...args) => {
                             const panel = document.getElementById('video-search');
                             if (panel) panel.inert = true;
                             return args;
                         }""")
        def reset_search(ctrl, mode):
            ctrl.set_video_matches()
            return ('', '筛选已清除。', gr.update(choices=[], value=None, visible=False),
                    gr.update(visible=False), *show(ctrl, ctrl.selected, mode, auto_select=False),
                    *refresh_focus(ctrl, None))

        clear_search.click(reset_search, [c, view], [search, answer, hits, rerun] + display_outputs + controls, **video_queue)
        hits.input(locate_hit, [c, hits, view], location, **video_queue)
        searched.then(None, queue=False, js="""() => {
            const panel = document.getElementById('video-search');
            if (panel) panel.inert = false;
        }""")
        search.input(None, outputs=[answer, rerun], queue=False,
                     js="""() => ['按回车查询。下方保留上次匹配，可先选定追问对象。',
                         {__type__: 'update', visible: false}]""")

        def focus_track(ctrl, hit, all_matches=False):
            matches = ctrl.video_matches
            if not matches or (not all_matches and hit not in matches):
                raise gr.Error('请重新查询后再回放。')
            try:
                path = render_track(ctrl.video, matches if all_matches else hit)
                if ctrl.video_matches is not matches:
                    return gr.skip()
                return gr.update(value=path, visible=True, label='全部匹配目标' if all_matches else '单目标回放')
            except ValueError as error:
                raise gr.Error(str(error)) from None

        focus.click(focus_track, [c, hits], focused, **video_queue)
        replay_matches.click(lambda ctrl, hit: focus_track(ctrl, hit, True), [c, hits], focused, **video_queue)

        def repeat_video(ctrl, text, *args):
            if ctrl.kind != 'video' or not ctrl.paths or not text.strip():
                raise gr.Error('请上传原视频并输入新的识别目标。')
            begin(ctrl, 'general', text.strip(), *args)
            return 'general', gr.update(value=text.strip(), visible=True), ''

        rerun.click(repeat_video, [c, search] + config_inputs + [fps, efps, seconds, small_objects],
                    [scene, query, stamp])

        def checked(fn):
            def run_checked(*args):
                try:
                    return fn(*args)
                except ValueError as error:
                    raise gr.Error(str(error)) from None
            return run_checked

        load_labels.click(checked(load_sample), c, [original, annotations, sample_key, sample_status])
        confirm.click(checked(collect_sample), [c, sample_key, annotations], sample_status)
        export_labels.click(checked(export_samples), c, dataset)
        def seek_keyframe(ctrl):
            if ctrl.kind != 'video' or ctrl.active or ctrl.selected is None or not ctrl.video.preview_video_path():
                raise gr.Error('请先选中一张关键帧，并等待标注视频完成。')
            frame = ctrl.video.record['frames'][int(ctrl.selected)]
            return gr.update(selected='result'), gr.update(playback_position=frame['time'])
        seek_video.click(seek_keyframe, c, [panels, playback], queue=False)
        report_export.click(lambda ctrl:gr.update(value=ctrl.export_report(),visible=True),c,report_file)
    return {'show':show,'poll':poll,'begin':begin,'changed':changed,'opened':opened,'events':events,'locate_event':locate_event}
