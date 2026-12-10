"""Compact, responsive Gradio shell around the existing image/video services."""
import gradio as gr
from src.studio import Studio
from src.site_profiles import DEFAULT_PROFILE
from src.image_workbench_web import CHECKS, STYLES
from src.video_workspace import TEXT
from src.video_reports import EVENT_HEADERS

STUDIO_CSS = """
/* Keep the document as the scroll surface: no clipped, nested-height panels. */
.gradio-container {max-width:1560px!important;width:100%!important;margin:0 auto!important;padding:20px 28px 32px!important;background:#f5f7fa!important;color:#243247;font-family:Segoe UI,Microsoft YaHei,sans-serif!important;font-size:14px!important}
.gradio-container>.main {padding:0!important}
.gradio-container .html-container:has(#studio-brand) {padding:0!important}
#studio-brand {display:flex;align-items:center;gap:12px;padding:0 0 6px;color:#182c42}
#studio-brand .mark {display:grid;place-items:center;width:40px;height:40px;flex:none;border-radius:10px;background:#176b63;color:#fff;font-size:16px;font-weight:700;letter-spacing:1px}
#studio-brand h1 {margin:0;font-size:21px;line-height:1.3;letter-spacing:-.4px}
#studio-brand p {margin:3px 0 0;font-size:12px;line-height:1.5;color:#66758a}
#studio-brand .badge {margin-left:auto;color:#52677a;font-size:12px;line-height:1.5;padding:6px 10px;border:1px solid #dce4eb;border-radius:6px;background:#fff}
#studio-shell {display:grid!important;grid-template-columns:300px minmax(0,1fr);align-items:start!important;gap:20px!important}
#studio-input,#studio-main {box-sizing:border-box!important;min-width:0!important;width:100%!important;height:auto!important;max-height:none!important;overflow:visible!important;border:1px solid #dce3eb;border-radius:12px;background:#fff;box-shadow:0 2px 5px #20344a04;gap:14px!important}
#studio-input {padding:20px!important;position:sticky;top:16px}
#studio-main {padding:0!important}
#studio-shell :is(.row,.column,.form,.block) {min-width:0!important;box-sizing:border-box!important}
#studio-shell .row {gap:10px!important;flex-wrap:wrap!important}
#studio-shell .form {border:0!important;background:transparent!important;box-shadow:none!important;overflow:visible!important;gap:12px!important}
#studio-shell .block {box-shadow:none!important;max-width:100%!important}
#studio-shell .block.padded {padding:0!important}
#studio-shell .block:has(input[type="range"]) {min-height:68px!important;overflow:visible!important;padding-bottom:4px!important}
#studio-shell :is(label,button,p,span) {overflow-wrap:anywhere}
#studio-shell button {box-sizing:border-box;max-width:100%;white-space:normal;line-height:1.5!important;box-shadow:none!important;font-size:14px!important}
#studio-shell button.lg,#studio-shell button.sm {min-height:42px!important;height:auto!important;padding:9px 14px!important;border-radius:7px!important;font-weight:600!important}
#studio-shell button.primary {background:#176b63!important;border:1px solid #176b63!important;color:#fff!important}
#studio-shell button.primary:hover {background:#11564f!important}
#studio-shell button.secondary {background:#fff!important;border:1px solid #d6dfe8!important;color:#33465a!important}
#studio-shell button.secondary:hover {background:#f2f6f9!important;border-color:#aebdcb!important}
#studio-shell :is(button,input,textarea):focus-visible {outline:2px solid #188a7e!important;outline-offset:2px}
#studio-shell :is(input,textarea) {font-family:inherit!important;font-size:14px!important;line-height:1.6!important;box-sizing:border-box!important;max-width:100%!important}
#studio-shell :is(input,textarea) {background:#fff!important}
#studio-input .form>.block {border:0!important;background:transparent!important}
#studio-shell .wrap:has(>label>input[type="radio"]) {gap:6px!important}
#studio-shell label:has(input[type="radio"]) {padding:8px 12px!important;border:1px solid #dce4eb!important;border-radius:6px!important;background:#fff!important}
#studio-shell label:has(input[type="radio"]:checked) {border-color:#8bbab3!important;background:#edf6f4!important;color:#175c54!important}
#studio-shell .wrap:has(>.wrap-inner) {background:#fff!important;border:1px solid #dce4eb!important;border-radius:6px!important}
#studio-shell .wrap-inner {min-height:40px;display:flex;align-items:center}
#studio-shell .wrap-inner input {background:transparent!important;min-width:0!important}
#studio-shell .input-container {border:1px solid #dce4eb!important;border-radius:6px!important;background:white!important}
#studio-shell textarea {white-space:pre-wrap!important;overflow-wrap:anywhere!important;resize:vertical}
#studio-shell textarea:disabled {resize:none}
#studio-shell label {font-size:12px!important;line-height:1.6!important;color:#56677a!important}
#studio-shell label.float {background:#fff!important;box-shadow:none!important;border-radius:4px!important;max-width:calc(100% - 16px)!important}
#studio-shell h3 {font-size:16px!important;line-height:1.5!important;margin:0!important;color:#22364b}
#studio-shell .prose p {font-size:13px;line-height:1.7;color:#657589}
#studio-input .compact-note {font-size:12px;color:#6e7d8c;line-height:1.6}
#studio-upload {border:1px dashed #a8bdc9!important;border-radius:8px!important;background:#f8fafc!important;min-height:112px!important;height:auto!important}
#studio-upload>button {min-height:110px!important;height:auto!important;padding:12px!important;color:#566f7c!important}
#studio-upload>button .wrap {gap:4px!important;min-height:0!important;padding:0!important;font-size:14px!important;line-height:1.5!important}
#studio-upload .file-preview {max-width:100%;overflow:auto}
#studio-shell #studio-status textarea {background:#f1f6f5!important;color:#335b56!important;font-size:12px!important}
#studio-shell #studio-note textarea {background:#fafbfc!important;color:#64748b!important;font-size:12px!important}
#studio-tabs {min-width:0!important;gap:0!important}
#studio-tabs>.tab-wrapper {height:auto!important;overflow:visible!important}
#studio-tabs [role="tablist"] {height:auto!important;overflow:visible!important}
#studio-tabs>.tab-wrapper [role="tablist"] {display:flex!important;flex-wrap:wrap!important;gap:2px!important;padding:10px 14px 0!important;background:#fff!important;border-bottom:1px solid #e3e9ef!important;border-radius:12px 12px 0 0;position:relative}
#studio-tabs>.tab-wrapper [role="tablist"] button {padding:11px 12px!important;min-height:42px!important;flex:0 0 auto!important;width:auto!important;height:auto!important;white-space:nowrap!important;font-size:13px!important;border-radius:0!important;color:#66768a!important;border-bottom:2px solid transparent!important}
#studio-tabs>.tab-wrapper [role="tablist"] button.selected {color:#176b63!important;border-bottom-color:#176b63!important;font-weight:600!important}
#studio-tabs>.tabitem {padding:20px!important;border:0!important;min-width:0!important;overflow:visible!important}
#studio-tabs>.tabitem>.column {gap:12px!important}
#studio-tabs .row .form {flex-wrap:wrap!important}
#studio-tabs .row .form>.block {flex:1 1 180px!important;min-width:min(180px,100%)!important}
#studio-result-nav {display:grid!important;grid-template-columns:42px minmax(0,1fr) 42px;align-items:center;gap:8px!important}
#studio-result-nav>.form {min-width:0!important;width:100%!important}
#studio-result-nav>.form>.block {min-width:0!important;flex:1 1 0!important}
#studio-view {align-self:flex-start;min-width:0!important}
#studio-view .wrap {gap:6px!important}
#studio-picture {height:auto!important;min-height:0!important;padding:0!important;margin:0!important;background:transparent!important;border:0!important;box-shadow:none!important;overflow:visible!important}
#studio-picture .html-container,#studio-picture .prose {padding:0!important;margin:0!important;overflow:visible!important}
#studio-event-actions {align-items:end!important}
.ov-mobile-jump {display:none}
#studio-actions {display:grid!important;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px!important}
#studio-shell .table-wrap {max-width:100%!important;overflow:auto!important}
#studio-shell :is(td,th) {line-height:1.6!important}
.ov-report {font-size:13px;line-height:1.65;color:#536479;min-width:0}
.ov-report h3 {margin:0 0 12px!important}
.ov-metrics {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;margin-bottom:14px}
.ov-metric {padding:14px;background:#f7f9fb;border:1px solid #e5ebf1;border-radius:8px;min-width:0;overflow-wrap:anywhere}
.ov-metric span {display:block;color:#6a7b8e;font-size:12px}
.ov-metric strong {display:block;margin-top:5px;font-size:20px;font-weight:600;line-height:1.4;color:#263d53;font-variant-numeric:tabular-nums}
.ov-report p {margin:6px 0;overflow-wrap:anywhere}
.ov-report .ov-scope {padding:12px 14px;border-left:3px solid #b9cbd5;background:#fafbfc;font-size:12px}
footer {display:none!important}
#camera-actions {display:grid!important;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px!important}
#camera-actions button {min-width:0!important;white-space:normal;min-height:42px;height:auto;line-height:1.5}
#camera-views {display:grid!important;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px!important;align-items:start!important}
#camera-views>* {min-width:0!important;width:100%!important;padding:0!important;margin:0!important}
#ov-camera-packet {display:none!important;height:0!important;min-height:0!important;margin:0!important;padding:0!important}
@media(max-width:800px){#camera-actions{grid-template-columns:repeat(2,minmax(0,1fr))}#camera-views{grid-template-columns:minmax(0,1fr)}}
@media(max-width:1050px){#studio-shell{grid-template-columns:270px minmax(0,1fr);gap:14px!important}#studio-input{padding:16px!important}#studio-tabs>.tabitem{padding:16px!important}.ov-metrics{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:800px){.gradio-container{padding:16px!important}#studio-shell{grid-template-columns:minmax(0,1fr)}#studio-input{position:static}.ov-mobile-jump{display:block;font-size:13px;line-height:1.6;color:#176b63;padding:4px 0}#studio-brand .badge{display:none}#studio-tabs>.tab-wrapper [role="tablist"]{flex-wrap:wrap!important}#studio-picture{height:auto!important}#studio-actions{grid-template-columns:repeat(3,minmax(0,1fr))}}
@media(max-width:420px){.gradio-container{padding:12px!important}#studio-tabs>.tabitem{padding:12px!important}#studio-tabs>.tab-wrapper [role="tablist"]{padding:6px 6px 0!important}#studio-tabs>.tab-wrapper [role="tablist"] button{padding:9px 8px!important;font-size:12px!important}#studio-actions{grid-template-columns:minmax(0,1fr)}.ov-metrics{grid-template-columns:repeat(2,minmax(0,1fr))}.ov-metric{padding:10px}.ov-metric strong{font-size:17px}}
"""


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
                scene = gr.Radio([('通用识别', 'general'), ('工地检查', 'construction')], value='general', label='识别用途', show_label=False)
                query = gr.Textbox(value='框出所有人', label='你想找什么？', show_label=False, placeholder='你想找什么？例如：框出所有猫', lines=1)
                profile_pick = gr.Dropdown([('使用当前参数', '')], value='', label='快捷加载工地配置', visible=False)
                hint = gr.Markdown('20 张图片 / 1 个视频 · ≤200 MB', elem_classes='compact-note')
                with gr.Row():
                    run = gr.Button('开始识别', variant='primary', scale=3, min_width=100)
                    stop = gr.Button('停止', scale=1, min_width=60)
                progress = gr.Textbox(label='任务状态', show_label=False, lines=2, interactive=False, elem_id='studio-status')
                message = gr.Textbox(label='操作提示', show_label=False, placeholder='保存、复核等操作提示', interactive=False, lines=1, elem_id='studio-note')
                gr.HTML('<a class="ov-mobile-jump" href="#studio-main">查看结果与记录 ↓</a>')
            with gr.Column(scale=8, min_width=420, elem_id='studio-main'):
                with gr.Tabs(selected='result', elem_id='studio-tabs') as panels:
                    with gr.Tab('识别结果', id='result'):
                        playback = gr.Video(label='标注视频', visible=False, interactive=False, buttons=[])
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
                        with gr.Accordion('完整记录', open=False):
                            detail = gr.JSON()
                    with gr.Tab('参数与配置', id='settings'):
                        gr.Markdown('### 按需调整\n默认参数即可开始。配置同时用于工地图片与视频，历史结论保留原配置。')
                        with gr.Row():
                            threshold = gr.Slider(.1,.9,value=.3,step=.01,label='检测阈值')
                            text_threshold = gr.Slider(.1,.9,value=.25,step=.01,label='文本阈值')
                        with gr.Row():
                            name = gr.Textbox(value='默认工地', label='配置名称')
                            ppe = gr.Checkbox(value=True,label='专用装备复核')
                            small_objects = gr.Checkbox(value=False,label='小目标增强（实验）',info='使用原始分辨率分块检测，标注视频长边最高 1920 像素。处理耗时增加，新增框需复核。')
                        checks = gr.CheckboxGroup(CHECKS,value=['helmet','vest'],label='检查项')
                        styles = gr.CheckboxGroup(STYLES,value=DEFAULT_PROFILE['allowed_styles'],label='允许的工作服款式（当前模型需复核）')
                        with gr.Accordion('视频检测与复核', open=False, visible=False) as video_settings:
                            fps = gr.Slider(1,10,value=5,step=1,label='目标检测 / 秒')
                            efps = gr.Slider(.2,2,value=1,step=.2,label='复核留图 / 秒（工地含穿戴检查）')
                            seconds = gr.Slider(1,300,value=120,step=1,label='视频处理时长上限（秒）',
                                                info='视频超过上限时只处理开头。要导出整段，请将上限设为不少于原视频时长。')
                        with gr.Row():
                            save_profile = gr.Button('保存配置')
                            reset = gr.Button('恢复默认')
                        with gr.Accordion('配置导入 / 导出', open=False):
                            profile_file = gr.File(label='工地配置 JSON', file_types=['.json'])
                            import_profile = gr.Button('导入配置')
                            profile_download = gr.File(label='配置下载')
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
                    with gr.Tab('视频事件与运行报告', id='events', visible=False) as video_events:
                        gr.Markdown('选择事件可定位到确认时的人员关键帧。人工复核只适用于该帧，不会改写整段事件。')
                        event_table = gr.Dataframe(headers=EVENT_HEADERS, interactive=False, label='疑似事件', max_height=240)
                        with gr.Row(elem_id='studio-event-actions'):
                            event_pick = gr.Dropdown([], label='选择事件', scale=3, min_width=180)
                            event_open = gr.Button('定位人员并复核', variant='primary', scale=1, min_width=150)
                        runtime = gr.HTML()
                        report_export = gr.Button('下载运行报告')
                        report_file = gr.File(label='运行报告 JSON', visible=False)
                    with gr.Tab('规则与验收'):
                        from src.template_web import build_template_tab
                        from src.workbench_web import build_workbench_tabs
                        build_workbench_tabs(c)
                        build_template_tab(studio=c)
        timer = gr.Timer(1)

        config_inputs = [name, checks, styles, threshold, text_threshold, ppe]
        def profile(ctrl,*values):
            return ctrl.images.profile(*values)
        def values(p):
            return tuple(p[k] for k in ('name','checks','allowed_styles','threshold','text_threshold','use_ppe'))
        display_outputs = [picture,summary,evidence,boxes,persons,track,detail,image_review,video_review]
        def show(ctrl, choice, mode):
            ctrl.select(choice)
            _, text, rows, b, p, tracks, raw = ctrl.result(mode)
            stage_html = ctrl.web_stage(mode)
            target = ctrl.selected_track if ctrl.selected_track in tracks else tracks[0] if tracks else None
            return stage_html,text,rows,b,p,gr.update(choices=tracks,value=target),raw,gr.update(visible=ctrl.kind=='image'),gr.update(visible=ctrl.kind=='video')
        def changed(ctrl, paths):
            if not paths and not ctrl.paths and ctrl.selected is not None:
                # Clearing the upload display when opening history must not clear that history.
                return (gr.skip(),)*16
            kind = ctrl.upload(paths)
            return (gr.update(value='general',interactive=True),
                gr.update(visible=True),gr.update(visible=False,choices=[('使用当前参数','')]+[(p['name'],k) for k,p in ctrl.images.profiles().items()]),
                '视频 · 可选择通用识别或工地检查' if kind=='video' else '图片 · 支持单图和小批量',gr.update(choices=[],value=None),
                *show(ctrl,None,'result'),gr.update(visible=False),gr.update(selected='result'))
        files.change(lambda ctrl, paths: (*changed(ctrl, paths), ctrl),
                     [c,files],[scene,query,profile_pick,hint,selected]+display_outputs+[download,panels,c])
        def scene_changed(ctrl,value):
            ctrl.change_scene(value)
            return gr.update(visible=value=='general'),gr.update(visible=value=='construction')
        scene.change(scene_changed,[c,scene],[query,profile_pick])
        def begin(ctrl, s,q,*args):
            ctrl.start(s,q,profile(ctrl,*args[:6]),*args[6:])
            return '',gr.update(selected='result')
        run.click(begin,[c,scene,query]+config_inputs+[fps,efps,seconds,small_objects],[message,panels])
        stop.click(lambda ctrl:(ctrl.cancel(),'')[1],c,message,queue=False)
        follow.click(lambda ctrl,q,*v:(ctrl.follow(q,profile(ctrl,*v)),'')[1],[c,follow_query]+config_inputs,message)
        retry.click(lambda ctrl:(ctrl.retry(),'')[1],c,message)
        def poll(ctrl, old, mode):
            choices = ctrl.choices()
            ctrl.select(ctrl.selected)
            signature = repr((choices,ctrl.selected,ctrl.active))
            updates = show(ctrl,ctrl.selected,mode) if signature != old else [gr.skip()]*len(display_outputs)
            return ctrl.progress(),gr.update(choices=choices,value=ctrl.selected) if signature!=old else gr.skip(),signature,gr.update(interactive=not ctrl.active),gr.update(interactive=not ctrl.active),*updates
        playback_state = gr.State(('image', None))

        video_outputs = [playback, video_download, frame_panel, video_settings, video_events,
                         seek_video, image_follow, save_all, playback_state]

        def playback_update(ctrl, previous_state):
            is_video = ctrl.kind == 'video'
            path = ctrl.video.preview_video_path() if is_video and not ctrl.active else None
            state = (ctrl.kind, path)
            if state == previous_state:
                return [gr.skip()] * len(video_outputs)
            return (gr.update(value=path, visible=bool(path)),
                    gr.update(value=path, visible=bool(path)),
                    gr.update(label='复核关键帧' if is_video else '图片查看', open=not path),
                    gr.update(visible=is_video), gr.update(visible=is_video),
                    gr.update(visible=bool(path)), gr.update(visible=not is_video), gr.update(visible=not is_video),
                    state)

        timer.tick(playback_update, [c, playback_state], video_outputs, queue=False)
        timer.tick(poll,[c,stamp,view],[progress,selected,stamp,files,run]+display_outputs,queue=False)
        selected.input(show,[c,selected,view],display_outputs)
        view.change(lambda ctrl,mode:(ctrl.web_stage(mode), ctrl.result(mode)[1]),[c,view],[picture,summary])
        previous.click(lambda ctrl:ctrl.move(-1),c,selected).then(show,[c,selected,view],display_outputs)
        next_button.click(lambda ctrl:ctrl.move(1),c,selected).then(show,[c,selected,view],display_outputs)
        review.click(lambda ctrl,b,p,t,v,n:ctrl.review(b,p,t,v,n),[c,boxes,persons,track,verdict,note],message).then(show,[c,selected,view],display_outputs)
        save.click(lambda ctrl:'已保存 '+ctrl.save(),c,message)
        save_all.click(lambda ctrl:'本批已保存 '+ctrl.save(True),c,message)
        export.click(lambda ctrl:gr.update(value=ctrl.export(),visible=True),c,download)
        refresh_history.click(lambda ctrl:gr.update(choices=ctrl.history()),c,history)
        def opened(ctrl,key):
            ctrl.open(key)
            s=ctrl.video.record.get('scene','construction') if ctrl.kind=='video' else ctrl.images.workspace.tasks[ctrl.selected]['scene']
            q=ctrl.video.record.get('query','') if ctrl.kind=='video' else ctrl.images.workspace.tasks[ctrl.selected]['query']
            return (gr.update(choices=ctrl.choices(),value=ctrl.selected),gr.update(selected='result'),*values(ctrl.profile),
                    gr.update(value=None),gr.update(value=s,interactive=True),gr.update(value=q,visible=s=='general'),gr.update(visible=s=='construction'))
        open_history.click(lambda ctrl, key: (*opened(ctrl, key), ctrl),[c,history],
                           [selected,panels]+config_inputs+[files,scene,query,profile_pick,c]).then(show,[c,selected,view],display_outputs)
        export_history.click(lambda ctrl,key:gr.update(value=ctrl.export(key),visible=True),[c,history],history_download)
        restore.click(lambda ctrl,path:('备份已恢复',gr.update(choices=ctrl.history())) if ctrl.restore(path) else ('已恢复',gr.update(choices=ctrl.history())),[c,archive],[message,history])
        def saved(ctrl,*v):
            path=ctrl.images.save_profile(profile(ctrl,*v))
            return gr.update(choices=[('使用当前参数','')]+[(p['name'],k) for k,p in ctrl.images.profiles().items()]),path,'配置已保存'
        save_profile.click(saved,[c]+config_inputs,[profile_pick,profile_download,message])
        profile_pick.change(lambda ctrl,key:values(ctrl.images.profiles()[key]) if key else tuple(gr.skip() for _ in config_inputs),[c,profile_pick],config_inputs)
        reset.click(lambda:(*values(DEFAULT_PROFILE),False),outputs=config_inputs+[small_objects])
        import_profile.click(lambda ctrl,path:values(ctrl.images.import_profile(path)),[c,profile_file],config_inputs)
        def events(ctrl, current):
            rows, choices, report = ctrl.event_panel(rich=True)
            value = current if current in [key for _,key in choices] else None
            return rows,gr.update(choices=choices,value=value),report
        timer.tick(events,[c,event_pick],[event_table,event_pick,runtime],queue=False)
        def locate_event(ctrl, identity, mode):
            choice, target = ctrl.open_event(identity)
            updates = list(show(ctrl, choice, mode))
            updates[5] = gr.update(choices=ctrl.result(mode)[5],value=target)
            return choice,gr.update(selected='review'),*updates
        event_open.click(locate_event,[c,event_pick,view],[selected,panels]+display_outputs)
        def seek_keyframe(ctrl):
            if ctrl.kind != 'video' or ctrl.active or ctrl.selected is None or not ctrl.video.preview_video_path():
                raise gr.Error('请先选中一张关键帧，并等待标注视频完成。')
            frame = ctrl.video.record['frames'][int(ctrl.selected)]
            return gr.update(selected='result'), gr.update(playback_position=frame['time'])
        seek_video.click(seek_keyframe, c, [panels, playback], queue=False)
        report_export.click(lambda ctrl:gr.update(value=ctrl.export_report(),visible=True),c,report_file)
    return {'show':show,'poll':poll,'begin':begin,'changed':changed,'opened':opened,'events':events,'locate_event':locate_event}
