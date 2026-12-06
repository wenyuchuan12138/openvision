"""Notebook-native compact studio; no public Gradio server required."""
import html
import threading
import time
from pathlib import Path
from uuid import uuid4
from src.studio import Studio
from src.site_profiles import DEFAULT_PROFILE
from src.video_workspace import TEXT


def studio_widgets(api=None):
    import ipywidgets as w
    from IPython.display import display, clear_output
    c = Studio(api=api)
    width = w.Layout(width='100%')
    upload = w.FileUpload(accept='image/*,.mp4,.avi,.mov,.mkv,.webm',multiple=True,description='添加图片 / 视频',layout=width)
    scene = w.ToggleButtons(options=[('通用识别','general'),('工地检查','construction')],value='general')
    query = w.Textarea(value='框出所有人',placeholder='你想找什么？',layout=w.Layout(width='100%',height='80px'))
    pick = w.Dropdown(options=[('当前参数','')],description='配置',layout=width)
    run, stop = w.Button(description='开始识别',button_style='success'),w.Button(description='停止')
    progress = w.Textarea(disabled=True,layout=w.Layout(width='100%',height='75px'))
    message = w.Textarea(disabled=True,layout=w.Layout(width='100%',height='65px'))
    follow_query = w.Text(placeholder='只保留左边的 / 有几个',layout=width)
    follow,retry = w.Button(description='追问当前图片'),w.Button(description='重试失败图片')
    extra=w.Accordion(children=[w.VBox([follow_query,w.HBox([follow,retry])])]);extra.set_title(0,'追问 / 重试');extra.selected_index=None
    selected=w.Dropdown(options=[],layout=w.Layout(width='65%'))
    previous,next_button=w.Button(description='←',layout=w.Layout(width='42px')),w.Button(description='→',layout=w.Layout(width='42px'))
    view=w.ToggleButtons(options=[('标注','result'),('原图','original'),('复核','review')],value='result')
    output=w.Output(layout=w.Layout(height='365px',overflow='auto',border='1px solid #e2e8f0'))
    summary=w.Textarea(disabled=True,layout=w.Layout(width='100%',height='65px'))
    save,save_all,export=[w.Button(description=t) for t in ('保存结果','保存本批','下载当前项目')]
    evidence=w.HTML()
    box_area,person_area=w.VBox(),w.VBox()
    box_fields,person_fields=[],[]
    add_box,add_person=w.Button(description='添加目标框'),w.Button(description='添加人员')
    track=w.Dropdown(options=[],description='轨迹')
    verdict=w.Dropdown(options=[(v,k) for k,v in TEXT.items()],value='unknown',description='结论')
    video_review=w.VBox([track,verdict])
    image_review=w.VBox([w.HTML('目标：类别、左、上、右、下'),box_area,add_box,w.HTML('人员：编号、安全帽、背心、工作服、款式'),person_area,add_person])
    note=w.Textarea(placeholder='填写复核依据',layout=width)
    review=w.Button(description='记录复核版本',button_style='success')
    raw=w.Output()
    advanced=w.Accordion(children=[raw]);advanced.set_title(0,'完整记录与视频事件');advanced.selected_index=None
    name=w.Text(value='默认工地',description='配置名称',layout=width)
    checks=w.SelectMultiple(options=[('安全帽','helmet'),('独立背心','vest'),('工作服需复核','workwear')],value=('helmet','vest'),description='检查项')
    styles=w.SelectMultiple(options=[('背心','vest'),('短袖','short_sleeve'),('长袖','long_sleeve'),('外套','jacket'),('连体','coverall')],value=tuple(DEFAULT_PROFILE['allowed_styles']),description='允许款式')
    threshold=w.FloatSlider(value=.3,min=.1,max=.9,step=.01,description='检测阈值',layout=width)
    text_threshold=w.FloatSlider(value=.25,min=.1,max=.9,step=.01,description='文本阈值',layout=width)
    ppe=w.Checkbox(value=True,description='专用装备复核')
    fps=w.IntSlider(value=5,min=1,max=10,description='跟踪帧/秒',layout=width)
    efps=w.FloatSlider(value=1,min=.2,max=2,step=.2,description='检查次/秒',layout=width)
    seconds=w.IntSlider(value=120,min=1,max=300,description='最长秒数',layout=width)
    small_objects=w.Checkbox(value=False,description='小目标增强（实验）',indent=False,layout=width)
    video_settings=w.Accordion(children=[w.VBox([fps,efps,seconds])]);video_settings.set_title(0,'视频采样');video_settings.selected_index=None
    profile_save,reset=w.Button(description='保存配置'),w.Button(description='恢复默认')
    profile_import=w.FileUpload(accept='.json',description='导入配置')
    profile_export=w.Button(description='导出配置')
    history=w.Dropdown(options=[],description='已存项目',layout=width)
    history_refresh,opened,history_export=[w.Button(description=t) for t in ('刷新历史','打开项目','下载项目')]
    project=w.FileUpload(accept='.zip',description='恢复项目 ZIP')
    event_table=w.HTML()
    event_pick=w.Dropdown(options=[],description='事件',layout=width)
    event_open=w.Button(description='定位人员并复核',button_style='success')
    runtime=w.HTML(layout=width)
    report_export=w.Button(description='下载运行报告')
    tabs=w.Tab(children=[
        w.VBox([w.HBox([previous,selected,next_button]),view,output,summary,w.HBox([save,save_all,export])]),
        w.VBox([evidence,image_review,video_review,note,review,advanced]),
        w.VBox([w.HTML('<h3>按需调整</h3>默认参数即可开始，图片和视频共用工地配置。'),name,threshold,text_threshold,ppe,small_objects,checks,styles,video_settings,w.HBox([profile_save,reset]),w.HBox([profile_import,profile_export])]),
        w.VBox([w.HTML('<h3>历史与备份</h3>Colab 重启前请下载备份；视频项目不含原视频。'),history,w.HBox([history_refresh,opened,history_export]),project]),
        w.VBox([w.HTML('选择事件定位人员关键帧。复核仅适用于该帧，不会改写整段事件。'),event_table,event_pick,event_open,runtime,report_export])])
    for i,title in enumerate(('识别结果','依据与复核','参数与配置','历史与备份','视频事件与运行报告')): tabs.set_title(i,title)
    tabs.layout=w.Layout(flex='1 1 540px',min_width='0',height='auto',overflow='visible',border='1px solid #dde5ef',padding='10px')
    left=w.VBox([w.HTML('<h3>素材与任务</h3>最多 20 张图片，或 1 个视频'),upload,scene,query,pick,w.HBox([run,stop]),progress,extra,message],
                layout=w.Layout(flex='1 1 280px',min_width='0',max_width='360px',height='auto',overflow='visible',border='1px solid #dde5ef',padding='16px'))
    syncing=[False]
    def guarded(fn):
        def call(*_):
            try: return fn()
            except Exception as error: message.value=str(error)
        return call
    def contents(widget):
        value=widget.value
        return list(value.values()) if isinstance(value,dict) else list(value)
    def paths(widget):
        items=contents(widget)
        if len(items)>20 or sum(len(i['content']) for i in items)>200*1024**2:
            raise ValueError('最多 20 个素材，总大小不得超过 200 MB。')
        result=[]
        for item in items:
            directory=Path(c.images.temporary.name)/uuid4().hex
            directory.mkdir()
            path=directory/Path(item['name']).name
            path.write_bytes(bytes(item['content']));result.append(str(path))
        return result
    def config(): return c.images.profile(name.value,list(checks.value),list(styles.value),threshold.value,text_threshold.value,ppe.value)
    def set_config(p):
        name.value=p['name'];checks.value=tuple(p['checks']);styles.value=tuple(p['allowed_styles'])
        threshold.value=p['threshold'];text_threshold.value=p['text_threshold'];ppe.value=p['use_ppe']
    def refresh_profiles(): pick.options=[('当前参数','')]+[(p['name'],key) for key,p in c.images.profiles().items()]
    def set_mode():
        scene.disabled=c.kind=='video'
        query.layout.display='none' if scene.value=='construction' else ''
        pick.layout.display='' if scene.value=='construction' else 'none'
    def box_row(row=None):
        row=row or ['',0,0,10,10]
        fields=[w.Text(value=str(row[0]),layout=w.Layout(width='130px'))]+[w.FloatText(value=float(v),layout=w.Layout(width='70px')) for v in row[1:]]
        delete=w.Button(description='删除',layout=w.Layout(width='50px'))
        box_fields.append(fields)
        entry=w.HBox(fields+[delete])
        delete.on_click(lambda _: (box_fields.remove(fields),setattr(box_area,'children',tuple(e for e in box_area.children if e is not entry))))
        box_area.children=(*box_area.children,entry)
    def person_row(row=None):
        row=row or ['1','unknown','unknown','unknown','unknown']
        fields=[w.Text(value=str(row[0]),layout=w.Layout(width='65px'))]
        for value in row[1:4]: fields.append(w.Dropdown(options=['present','absent','unknown'],value=value,layout=w.Layout(width='105px')))
        fields.append(w.Dropdown(options=['unknown','vest','short_sleeve','long_sleeve','jacket','coverall'],value=row[4],layout=w.Layout(width='115px')))
        person_fields.append(fields);person_area.children=(*person_area.children,w.HBox(fields))
    def paint(pic):
        with output:
            clear_output(wait=True)
            if pic is not None:
                from PIL import Image
                image=Image.open(pic).convert('RGB') if isinstance(pic,str) else pic.copy()
                image.thumbnail((1000,350));display(image)
            else: display(w.HTML('<div style="padding:95px 20px;text-align:center;color:#64748b">识别结果将在这里显示<br>添加素材，然后点击开始识别</div>'))
    def show():
        c.select(selected.value)
        pic,text,rows,b,p,tracks,record=c.result(view.value)
        summary.value=text
        paint(pic)
        evidence.value='<table style="width:100%;font-size:12px;border-collapse:collapse">'+''.join('<tr>'+''.join('<td style="padding:8px;border-bottom:1px solid #e2e8f0">'+html.escape(str(v))+'</td>' for v in row)+'</tr>' for row in rows)+'</table>'
        box_fields.clear();person_fields.clear();box_area.children=();person_area.children=()
        for row in b: box_row(row)
        for row in p: person_row(row)
        track.options=tracks
        if c.selected_track in tracks: track.value=c.selected_track
        image_review.layout.display='' if c.kind=='image' else 'none'
        video_review.layout.display='' if c.kind=='video' else 'none'
        with raw:
            clear_output(wait=True)
            import json
            print(json.dumps(record,ensure_ascii=False,indent=2))
        refresh_events()
    def refresh_events():
        from src.video_reports import EVENT_HEADERS
        rows, choices, report = c.event_panel(rich=True)
        event_table.value='<div style="overflow:auto"><table>'+''.join('<tr>'+''.join('<td style="padding:6px">'+html.escape(str(v))+'</td>' for v in row)+'</tr>' for row in [EVENT_HEADERS]+rows)+'</table></div>'
        old=event_pick.value
        event_pick.options=choices
        event_pick.value=old if old in [key for _,key in choices] else None
        runtime.value=report
    def refresh_unlocked():
        progress.value=c.progress()
        old=selected.value
        syncing[0]=True
        selected.options=c.choices();c.select(old);selected.value=c.selected
        syncing[0]=False
        show()
    def refresh():
        with c.lock:
            if not c.closed.is_set():
                refresh_unlocked()
    def monitor():
        run.disabled=upload.disabled=True
        last=None
        try:
            while c.active and not c.closed.is_set():
                progress.value=c.progress()
                choices=repr(c.choices())
                if choices!=last:
                    refresh();last=choices
                c.closed.wait(.5)
            refresh()
        finally: run.disabled=upload.disabled=False
    def begin():
        c.start(scene.value,query.value,config(),fps.value,efps.value,seconds.value,small_objects=small_objects.value)
        tabs.selected_index=0
        threading.Thread(target=monitor,daemon=True).start()
    def uploaded():
        if syncing[0]: return
        c.upload(paths(upload));scene.value='construction' if c.kind=='video' else 'general'
        set_mode();refresh_profiles();refresh();tabs.selected_index=0
    def download(path):
        try:
            from google.colab import files
            files.download(str(path))
        except ImportError:
            with output:
                from IPython.display import FileLink
                display(FileLink(str(path)))
    upload.observe(guarded(uploaded),names='value')
    def scene_changed(_):
        if c.change_scene(scene.value): refresh()
        set_mode()
    scene.observe(scene_changed,names='value')
    selected.observe(guarded(lambda:show() if not syncing[0] else None),names='value')
    def change_view():
        pic, text, *_ = c.result(view.value)
        paint(pic)
        summary.value = text
    view.observe(guarded(change_view),names='value')
    run.on_click(guarded(begin));stop.on_click(lambda _:c.cancel())
    previous.on_click(guarded(lambda:setattr(selected,'value',c.move(-1))))
    next_button.on_click(guarded(lambda:setattr(selected,'value',c.move(1))))
    def followed():
        c.follow(follow_query.value,config());threading.Thread(target=monitor,daemon=True).start()
    def retried():
        c.retry();threading.Thread(target=monitor,daemon=True).start()
    follow.on_click(guarded(followed));retry.on_click(guarded(retried))
    save.on_click(guarded(lambda:setattr(message,'value','已保存 '+c.save())))
    save_all.on_click(guarded(lambda:setattr(message,'value','已保存 '+c.save(True))))
    export.on_click(guarded(lambda:download(c.export())))
    def record_review():
        message.value=c.review([[f.value for f in row] for row in box_fields],[[f.value for f in row] for row in person_fields],track.value,verdict.value,note.value)
        show()
    review.on_click(guarded(record_review))
    add_box.on_click(lambda _:box_row());add_person.on_click(lambda _:person_row())
    def saved_profile():
        c.images.save_profile(config());refresh_profiles();message.value='配置已保存'
    profile_save.on_click(guarded(saved_profile))
    profile_export.on_click(guarded(lambda:download(c.images.save_profile(config()))))
    profile_import.observe(guarded(lambda:set_config(c.images.import_profile(paths(profile_import)[0]))),names='value')
    def reset_settings(_):
        set_config(DEFAULT_PROFILE)
        small_objects.value=False
    reset.on_click(reset_settings)
    pick.observe(guarded(lambda:set_config(c.images.profiles()[pick.value]) if pick.value else None),names='value')
    history_refresh.on_click(guarded(lambda:setattr(history,'options',c.history())))
    def open_saved():
        c.open(history.value)
        syncing[0]=True
        upload.value={} if isinstance(upload.value,dict) else ()
        syncing[0]=False
        set_config(c.profile);scene.value='construction' if c.kind=='video' else c.images.workspace.tasks[c.selected]['scene'];set_mode();refresh();tabs.selected_index=0
    opened.on_click(guarded(open_saved))
    history_export.on_click(guarded(lambda:download(c.export(history.value))))
    def restored():
        c.restore(paths(project)[0]);history.options=c.history();message.value='项目已恢复'
    project.observe(guarded(restored),names='value')
    def locate_event():
        choice, target=c.open_event(event_pick.value)
        syncing[0]=True
        try: selected.value=choice
        finally: syncing[0]=False
        show();track.value=target;tabs.selected_index=1
    event_open.on_click(guarded(locate_event))
    report_export.on_click(guarded(lambda:download(c.export_report())))
    refresh_profiles();set_mode();show()
    panel=w.VBox([w.HTML('<div style="padding:12px 4px;color:#172b46"><b style="font-size:25px">OpenVision</b><span style="margin-left:15px;color:#64748b">图片 · 视频 · 工地检查</span></div>'),w.HBox([left,tabs],layout=w.Layout(width='100%',flex_flow='row wrap',gap='14px'))])
    from src.camera_notebook import camera_notebook
    camera_panel=camera_notebook()
    camera_panel.layout.display='none'
    source=w.ToggleButtons(options=['图片 / 视频文件','本机前置摄像头'],description='输入来源')
    file_panel=panel.children[1]
    def source_changed(change):
        camera_mode=change['new']=='本机前置摄像头'
        file_panel.layout.display='none' if camera_mode else ''
        camera_panel.layout.display='' if camera_mode else 'none'
    source.observe(source_changed,names='value')
    panel.children=(panel.children[0],source,file_panel,camera_panel)
    panel.add_class('ov-notebook')
    # Widget rows must wrap at the available notebook width; text fields retain
    # their own scrolling instead of pushing their parent outside the cell.
    def adapt(widget):
        if isinstance(widget,w.HBox):
            widget.layout.flex_flow='row wrap'
            widget.layout.gap='8px'
            widget.layout.max_width='100%'
        if isinstance(widget,w.Button):
            widget.layout.height='auto'
            widget.layout.min_height='38px'
            widget.layout.max_width='100%'
        for child in getattr(widget,'children',()): adapt(child)
    adapt(panel)
    style=w.HTML("""<style>
    .ov-notebook,.ov-notebook * {box-sizing:border-box}
    .ov-notebook {font-family:Segoe UI,Microsoft YaHei,sans-serif;color:#253b51;max-width:100%;min-width:0}
    .ov-notebook .widget-box {min-width:0;max-width:100%}
    .ov-notebook .widget-button {white-space:normal;overflow-wrap:anywhere;line-height:1.5;padding:8px 12px;border-radius:6px;box-shadow:none}
    .ov-notebook .widget-textarea textarea {line-height:1.6;overflow-wrap:anywhere;white-space:pre-wrap}
    .ov-notebook .widget-label {white-space:normal;line-height:1.5;height:auto}
    .ov-notebook .p-TabBar-content,.ov-notebook .lm-TabBar-content {flex-wrap:wrap}
    .ov-notebook .p-TabBar,.ov-notebook .lm-TabBar {height:auto;min-height:34px;overflow:visible}
    .ov-notebook .p-TabBar-tab,.ov-notebook .lm-TabBar-tab {flex:none;min-height:34px;max-width:100%;white-space:normal}
    .ov-notebook .widget-tab-contents {min-width:0;overflow:visible;padding:14px}
    .ov-notebook .widget-html-content {max-width:100%;overflow-wrap:anywhere}
    .ov-notebook .ov-metrics {display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:10px;margin:12px 0}
    .ov-notebook .ov-metric {background:#f6f8fa;border:1px solid #e1e7ed;border-radius:8px;padding:12px;min-width:0}
    .ov-notebook .ov-metric span {display:block;color:#64748b;font-size:12px}
    .ov-notebook .ov-metric strong {display:block;color:#263d53;font-size:20px;line-height:1.5}
    .ov-notebook .ov-scope {border-left:3px solid #b9cbd5;padding:10px;background:#fafbfc;font-size:12px;line-height:1.7}
    </style>""")
    panel.children=(style,*panel.children)
    panel.controller=c
    panel.controls={'upload':upload,'scene':scene,'query':query,'run':run,'selected':selected,'save':save,'tabs':tabs,'message':message,'refresh':refresh,
                    'event_pick':event_pick,'event_open':event_open,'track':track,'runtime':runtime}
    return panel
