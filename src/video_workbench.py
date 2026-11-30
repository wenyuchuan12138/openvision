"""Local and Notebook adapters for the same video task service."""
import json
from pathlib import Path
from src.video_workspace import VideoWorkspace, TEXT
from src.site_profiles import DEFAULT_PROFILE, load_profile

from src.video_presenter import KINDS, OBSERVED, ENDINGS, status, frame_details


def profiles():
    root = Path(__file__).resolve().parents[1]/'.runtime/image_workbench/profiles'
    return {'默认工地': DEFAULT_PROFILE, **{p.stem: load_profile(p.read_text(encoding='utf-8')) for p in root.glob('*.json')}}


def profile_choices():
    return [(value['name'], key) for key, value in profiles().items()]


def selected_profile(key, file=None):
    if file:
        if Path(file).stat().st_size > 80000:
            raise ValueError('配置文件过大。')
        return load_profile(Path(file).read_text(encoding='utf-8-sig'))
    return profiles()[key]




def build_video_workbench():
    import gradio as gr
    with gr.Tab('视频工作台 · 工地检查'):
        c = gr.State(VideoWorkspace, time_to_live=3600, delete_callback=lambda x: x.close())
        gr.Markdown('上传视频 → 选择工地配置 → 查看时间线与关键帧 → 人工复核 → 主动保存。编号只表示轨迹；工作服款式不支持时保持待复核。')
        with gr.Row():
            video = gr.File(label='视频（最大 200 MB）', file_types=['.mp4', '.avi', '.mov', '.mkv'])
            config = gr.Dropdown(profile_choices(), value='默认工地', label='工地配置（在图片工作台管理）')
            refresh_profiles = gr.Button('刷新工地配置')
        config_file = gr.File(label='或导入工地配置 JSON', file_types=['.json'])
        with gr.Accordion('处理参数', open=False):
            fps = gr.Slider(1, 10, value=5, step=1, label='每秒跟踪帧数')
            evidence = gr.Slider(.2, 2, value=1, step=.2, label='每秒穿戴检查次数')
            seconds = gr.Slider(1, 300, value=120, step=1, label='最长分析秒数（仅检查开头这一段）')
            small_objects = gr.Checkbox(value=False, label='小目标增强（实验）',
                info='保留原始分辨率并分块检查；处理更慢，可能增加重复框和误报，需复核。')
        with gr.Row():
            start, stop = gr.Button('开始新任务', variant='primary'), gr.Button('停止后续处理')
        progress = gr.Textbox(label='任务进度', interactive=False)
        timer = gr.Timer(1)
        refresh = gr.Button('刷新关键帧与事件')
        frame = gr.Dropdown([], label='关键帧时间', type='value')
        original = gr.Checkbox(label='显示原图', value=False)
        picture = gr.Image(label='关键帧（编号＋状态颜色；文字结论见下表）')
        people = gr.Dataframe(headers=['轨迹', '结论', '检查项', '匹配情况', '视觉依据'], interactive=False)
        events = gr.Dataframe(headers=['事件', '轨迹', '检查项', '开始秒', '确认秒', '最后观察秒', '结束原因'], interactive=False)
        with gr.Accordion('人工复核（独立版本，不覆盖模型）', open=False):
            person = gr.Dropdown([], label='当前关键帧人员')
            decision = gr.Dropdown([(v, k) for k, v in TEXT.items()], value='unknown', label='复核结论')
            note = gr.Textbox(label='复核依据')
            review = gr.Button('记录复核版本')
            reviews = gr.JSON(label='复核历史')
        save = gr.Button('主动保存当前任务')
        message = gr.Textbox(label='操作结果', interactive=False)
        with gr.Accordion('历史与项目备份', open=False):
            gr.Markdown('Colab 环境回收后本地历史会丢失，请下载备份。项目保存原始关键帧、结果与复核，不包含原视频；需要回放请自行保留原视频。')
            history = gr.Dropdown([], label='已保存任务')
            refresh_history, load, export = gr.Button('刷新历史'), gr.Button('打开所选历史'), gr.Button('导出所选项目')
            download = gr.File(label='下载项目 ZIP')
            upload = gr.File(label='导入视频项目 ZIP', file_types=['.zip'])
            restore = gr.Button('恢复项目')
        with gr.Accordion('完整证据、配置与运行信息', open=False):
            details = gr.JSON()

        def friendly(fn):
            def wrapped(*args):
                try:
                    return fn(*args)
                except Exception as error:
                    raise gr.Error(str(error)) from error
            return wrapped

        def begin(ctrl, path, key, file, rate, checks, duration, enhance):
            ctrl.start(path, selected_profile(key, file), rate, checks, duration, small_objects=enhance)
            return status(ctrl), gr.update(choices=[], value=None), None, [], [], gr.update(choices=[], value=None), [], None, ''

        def refresh_frames(ctrl):
            r = ctrl.snapshot()
            choices = [(f'{f["time"]:.2f} 秒', i) for i, f in enumerate((r or {}).get('frames', []))]
            return gr.update(choices=choices, value=choices[0][1] if choices else None), r

        def show(ctrl, index, raw):
            if index is None:
                return None, [], [], gr.update(choices=[], value=None), []
            rows, timeline, tracks = frame_details(ctrl, index)
            return ctrl.frame_path(index, raw), rows, timeline, gr.update(choices=tracks, value=tracks[0] if tracks else None), ctrl.snapshot()['reviews']

        refresh_profiles.click(lambda: gr.update(choices=profile_choices()), outputs=config)
        start.click(friendly(begin), [c, video, config, config_file, fps, evidence, seconds, small_objects],
                    [progress, frame, picture, people, events, person, reviews, details, message])
        stop.click(lambda ctrl: (ctrl.cancel(), '停止已请求；当前模型调用结束后停止。')[1], c, message, queue=False)
        timer.tick(status, c, progress, queue=False)
        refresh.click(friendly(refresh_frames), c, [frame, details]).then(show, [c, frame, original], [picture, people, events, person, reviews])
        frame.change(show, [c, frame, original], [picture, people, events, person, reviews])
        original.change(lambda ctrl, index, raw: ctrl.frame_path(index, raw) if index is not None else None, [c, frame, original], picture)
        def reviewed(ctrl, index, track, verdict, why):
            ctrl.review(index, track, verdict, why)
            return '复核版本已记录；请主动保存。', ctrl.snapshot()['reviews']
        review.click(friendly(reviewed), [c, frame, person, decision, note], [message, reviews])
        save.click(friendly(lambda ctrl: '已保存 '+ctrl.save()), c, message)
        refresh_history.click(lambda ctrl: gr.update(choices=ctrl.history()), c, history)
        load.click(friendly(lambda ctrl, identity: ctrl.load(identity)), [c, history]).then(refresh_frames, c, [frame, details]).then(show, [c, frame, original], [picture, people, events, person, reviews])
        export.click(friendly(lambda ctrl, identity: ctrl.export(identity)), [c, history], download)
        restore.click(friendly(lambda ctrl, path: '已恢复 '+ctrl.import_project(path)), [c, upload], message)
    return {'begin': begin, 'refresh': refresh_frames, 'show': show, 'review': reviewed}


def video_workbench_widgets(api=None):
    import ipywidgets as w
    from IPython.display import display, clear_output
    c = VideoWorkspace(api=api)
    video = w.FileUpload(accept='.mp4,.avi,.mov,.mkv', description='上传视频')
    config = w.Dropdown(options=profile_choices(), value='默认工地', description='工地配置')
    refresh_config = w.Button(description='刷新配置')
    config_file = w.FileUpload(accept='.json', description='导入配置')
    fps = w.IntSlider(value=5, min=1, max=10, description='跟踪帧/秒')
    evidence = w.FloatSlider(value=1, min=.2, max=2, step=.2, description='检查次/秒')
    seconds = w.IntSlider(value=120, min=1, max=300, description='最长秒数')
    small_objects = w.Checkbox(value=False, description='小目标增强（实验）', indent=False)
    start, stop, refresh = [w.Button(description=t) for t in ('开始新任务', '停止后续', '刷新进度与结果')]
    progress = w.Textarea(disabled=True, layout=w.Layout(width='100%'))
    frame = w.Dropdown(options=[], description='关键帧')
    original = w.Checkbox(description='显示原图')
    out = w.Output()
    person = w.Dropdown(options=[], description='轨迹')
    decision = w.Dropdown(options=[(v, k) for k, v in TEXT.items()], value='unknown', description='复核结论')
    note = w.Textarea(description='复核依据')
    review, save = w.Button(description='记录复核版本'), w.Button(description='主动保存')
    history = w.Dropdown(options=[], description='历史')
    history_refresh, load, export = [w.Button(description=t) for t in ('刷新历史', '打开历史', '下载项目')]
    project = w.FileUpload(accept='.zip', description='导入项目')
    restore = w.Button(description='恢复项目')
    message = w.Textarea(disabled=True, layout=w.Layout(width='100%'))

    def uploaded(widget, suffix):
        values = widget.value.values() if isinstance(widget.value, dict) else widget.value
        values = list(values)
        if not values:
            return None
        content = bytes(values[0]['content'])
        if len(content) > (512 if suffix == '.zip' else 200)*1024**2:
            raise ValueError('上传文件过大。')
        path = c.directory/('upload'+suffix)
        path.write_bytes(content)
        return str(path)

    def action(button, fn):
        def call(_):
            try:
                result = fn()
                message.value = str(result or '操作完成')
            except Exception as error:
                message.value = str(error)
        button.on_click(call)

    def show(*_):
        with out:
            clear_output(wait=True)
            if frame.value is None:
                person.options = []
                return
            from PIL import Image
            with Image.open(c.frame_path(frame.value, original.value)) as image:
                display(image.copy())
            rows, timeline, tracks = frame_details(c, frame.value)
            person.options = tracks
            print('轨迹 / 结论 / 检查项 / 关联情况 / 依据')
            for row in rows:
                print(' | '.join(map(str, row)))
            print('事件时间线（事件 / 轨迹 / 检查项 / 开始 / 确认 / 最后观察 / 结束原因）')
            for event in timeline:
                print(event)
            print('复核版本：', c.snapshot()['reviews'])

    def refresh_result():
        progress.value = status(c)
        r = c.snapshot()
        frame.options = [(f'{f["time"]:.2f} 秒', i) for i, f in enumerate((r or {}).get('frames', []))]
        if frame.options and frame.value is None:
            frame.value = frame.options[0][1]
        show()

    def begin():
        identity = c.start(uploaded(video, '.mp4'), selected_profile(config.value, uploaded(config_file, '.json')), fps.value, evidence.value, seconds.value, small_objects=small_objects.value)
        frame.options = []
        show()
        progress.value = status(c)
        return '已启动 '+identity+'；可随时刷新进度或停止。'

    def review_now():
        c.review(frame.value, person.value, decision.value, note.value)
        show()
        return '已记录复核，请主动保存。'

    def load_now():
        c.load(history.value)
        refresh_result()

    def export_now():
        path = c.export(history.value)
        try:
            from google.colab import files
            files.download(path)
        except ImportError:
            with out:
                from IPython.display import FileLink
                display(FileLink(path))
        return path

    action(start, begin)
    action(stop, lambda: (c.cancel(), '已请求停止；等待当前模型调用结束。')[1])
    action(refresh, refresh_result)
    action(refresh_config, lambda: setattr(config, 'options', profile_choices()))
    action(review, review_now)
    action(save, c.save)
    action(history_refresh, lambda: setattr(history, 'options', c.history()))
    action(load, load_now)
    action(export, export_now)
    action(restore, lambda: c.import_project(uploaded(project, '.zip')))
    frame.observe(show, names='value')
    original.observe(show, names='value')
    panel = w.VBox([w.HTML('<b>视频工作台 · 工地检查</b><br>最大 200 MB；只分析设定时长。轨迹非身份，工作服款式不支持时待复核。'),
        video, config, refresh_config, config_file, fps, evidence, seconds, small_objects,
        w.HTML('小目标增强保留原始分辨率并分块检查，处理更慢，可能增加误报，需复核。'), w.HBox([start, stop, refresh]), progress,
        frame, original, out, person, decision, note, review, save,
        w.HTML('请下载项目备份；包含关键帧和复核，不含原视频。'), history, w.HBox([history_refresh, load, export]), project, restore, message])
    panel.controller = c
    panel.controls = {'start': start, 'stop': stop, 'refresh': refresh, 'frame': frame, 'video': video, 'save': save, 'message': message}
    panel.controls['small_objects'] = small_objects
    return panel
