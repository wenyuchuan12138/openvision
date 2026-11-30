"""Notebook-native adapter; shares task, policy, review and storage operations."""
import json
import threading
from pathlib import Path
from src.image_workbench import ImageWorkbench
from src.site_profiles import DEFAULT_PROFILE


def image_workbench_widgets(api=None):
    import ipywidgets as w
    from IPython.display import display, clear_output
    c = ImageWorkbench(api=api)
    upload = w.FileUpload(accept='image/*', multiple=True, description='上传图片')
    scene = w.Dropdown(options=[('通用识别', 'general'), ('工地检查', 'construction')])
    query = w.Textarea(value='框出所有人', description='指令/追问')
    name = w.Text(value='默认工地', description='配置名称')
    checks = w.SelectMultiple(options=[('安全帽', 'helmet'), ('独立背心', 'vest'), ('工作服需复核', 'workwear')], value=('helmet', 'vest'))
    styles = w.SelectMultiple(options=[('背心', 'vest'), ('短袖', 'short_sleeve'), ('长袖', 'long_sleeve'), ('外套', 'jacket'), ('连体', 'coverall')], value=tuple(DEFAULT_PROFILE['allowed_styles']))
    threshold = w.FloatSlider(value=.3, min=.1, max=.9, description='检测阈值')
    text_threshold = w.FloatSlider(value=.25, min=.1, max=.9, description='文本阈值')
    ppe = w.Checkbox(value=True, description='专用装备复核')
    profiles = w.Dropdown(options=[('选择已存配置', '')])
    new = w.Button(description='新建配置')
    save_profile = w.Button(description='保存/导出配置')
    profile_upload = w.FileUpload(accept='.json', description='导入配置')
    run, stop, retry, follow = [w.Button(description=t) for t in ('识别图片', '停止后续', '重试失败', '继续追问')]
    rerun = w.Button(description='重新识别所选')
    progress = w.Textarea(description='任务进度', disabled=True, layout=w.Layout(width='100%', height='130px'))
    selected = w.Dropdown(options=[], description='查看任务', layout=w.Layout(width='95%'))
    view = w.Dropdown(options=[('结果图', 'result'), ('原图', 'original'), ('复核图', 'review')])
    category = w.Text(description='类别筛选')
    state_filter = w.Dropdown(options=[('全部', 'all'), ('符合', 'satisfied'), ('不符合', 'not_satisfied'), ('待复核', 'unknown')])
    output = w.Output()
    info = w.Textarea(description='结果依据', disabled=True, layout=w.Layout(width='100%', height='180px'))
    structured = w.Textarea(disabled=True, layout=w.Layout(width='100%', height='200px'))
    box_area, person_area = w.VBox(), w.VBox()
    box_controls, person_controls = [], []
    add_box, add_person = w.Button(description='补充目标框'), w.Button(description='补充人员')
    note = w.Textarea(description='复核备注')
    review = w.Button(description='记录复核版本')
    save, save_all = w.Button(description='保存当前记录'), w.Button(description='保存本批成功')
    message = w.Textarea(description='操作消息', disabled=True, layout=w.Layout(width='100%'))
    hs = w.Dropdown(options=['all', 'general', 'construction'], description='历史场景')
    hd = w.Text(description='UTC日期前缀')
    hv = w.Dropdown(options=['all', 'satisfied', 'not_satisfied', 'unknown'], description='原始结论')
    history = w.SelectMultiple(options=[], layout=w.Layout(width='95%'))
    refresh, opened, export, delete = [w.Button(description=t) for t in ('刷新历史', '打开第一条', '导出所选', '删除所选')]
    confirm = w.Checkbox(description='确认删除历史')
    project_upload = w.FileUpload(accept='.zip', description='恢复项目')

    def contents(u):
        value = u.value
        rows = list(value.values()) if isinstance(value, dict) else value
        return [(row.get('name', row.get('metadata', {}).get('name', 'image')), bytes(row['content'])) for row in rows]
    def config():
        return c.profile(name.value, checks.value, styles.value, threshold.value, text_threshold.value, ppe.value)
    def set_profile(p):
        name.value, checks.value, styles.value = p['name'], tuple(p['checks']), tuple(p['allowed_styles'])
        threshold.value, text_threshold.value, ppe.value = p['threshold'], p['text_threshold'], p['use_ppe']
    def download(path):
        try:
            from google.colab import files
            files.download(str(path))
        except ImportError:
            from IPython.display import FileLink
            with output:
                display(FileLink(str(path)))
    def guarded(fn):
        def callback(_=None):
            try:
                fn()
            except Exception as error:
                message.value = str(error)
        return callback
    def add_row(values, person=False):
        controls = person_controls if person else box_controls
        area = person_area if person else box_area
        if person:
            fields = [w.Text(value=str(values[0]), layout=w.Layout(width='80px'))]+[w.Dropdown(options=['present', 'absent', 'unknown'], value=v, layout=w.Layout(width='110px')) for v in values[1:4]]
            fields.append(w.Dropdown(options=['unknown', 'vest', 'short_sleeve', 'long_sleeve', 'jacket', 'coverall'], value=values[4], layout=w.Layout(width='120px')))
        else:
            fields = [w.Text(value=str(values[0]), layout=w.Layout(width='120px'))]+[w.FloatText(value=float(v), layout=w.Layout(width='85px')) for v in values[1:]]
        remove = w.Button(description='删除', layout=w.Layout(width='65px'))
        row = w.HBox(fields+[remove])
        controls.append((row, fields))
        area.children = tuple(r for r, _ in controls)
        def remove_row(_):
            controls.remove((row, fields))
            area.children = tuple(r for r, _ in controls)
        remove.on_click(remove_row)
    def show(_=None):
        if not selected.value:
            return
        t, b, p = c.details(selected.value)
        with output:
            clear_output(wait=True)
            if not t.get('input_error'):
                display(c.workspace.render(selected.value, view.value, category.value, state_filter.value))
        from src.image_workspace import STATUS_TEXT
        result = t.get('result') or {}
        lines = [t.get('error') or result.get('message', ''), '原始结论：'+STATUS_TEXT.get(result.get('decision', {}).get('status'), '—')]
        lines += [x['reason'] for x in result.get('decision', {}).get('checks', [])]
        lines += [f"#{o['object_id']} {o['label']} · {STATUS_TEXT[o['status']]} · 来源 {o['source']} · {o['evidence']}" for o in result.get('objects', [])]
        lines += [f"人员 {p['person_id']}：安全帽 {p.get('helmet_status','unknown')}，背心 {p.get('vest_status','unknown')}" for p in result.get('persons', [])]
        if t['reviews'] and t['reviews'][-1].get('decision'):
            lines += ['人工复核结论：'+STATUS_TEXT[t['reviews'][-1]['decision']['status']]]
        info.value = '\n'.join(lines)
        structured.value = json.dumps(t, ensure_ascii=False, indent=2)
        box_controls.clear(); person_controls.clear()
        box_area.children = (); person_area.children = ()
        for row in b:
            add_row(row)
        for row in p:
            add_row(row, True)
    def update():
        progress.value = c.summary()+'\n'+'\n'.join(' | '.join(map(str, r)) for r in c.workspace.table(c.ids))
    def launch(retrying=False, following=False, rerunning=False):
        if c.workspace.active or run.disabled:
            raise ValueError('请等待当前任务结束。')
        if rerunning:
            c.rerun(selected.value, scene.value, query.value, config())
        elif following:
            if scene.value != 'general':
                raise ValueError('追问仅用于通用识别；工地检查请重新识别。')
            c.ids = c.workspace.followup(selected.value, query.value, config())
        elif not retrying:
            c.enqueue(contents(upload), scene.value, query.value, config())
        for button in (run, retry, follow, rerun):
            button.disabled = True
        def worker():
            try:
                for _ in c.workspace.execute(c.ids, retry=retrying):
                    update()
            except Exception as error:
                message.value = str(error)
            finally:
                update()
                selected.options = c.choices()
                selected.value = c.ids[0] if c.ids else None
                show()
                for button in (run, retry, follow, rerun):
                    button.disabled = False
        threading.Thread(target=worker, daemon=True).start()
    run.on_click(guarded(launch))
    retry.on_click(guarded(lambda: launch(retrying=True)))
    follow.on_click(guarded(lambda: launch(following=True)))
    rerun.on_click(guarded(lambda: launch(rerunning=True)))
    stop.on_click(lambda _: c.workspace.cancel())
    selected.observe(guarded(show), names='value')
    def redraw():
        if selected.value and not c.workspace.tasks[selected.value].get('input_error'):
            with output:
                clear_output(wait=True)
                display(c.workspace.render(selected.value, view.value, category.value, state_filter.value))
    for control in (view, category, state_filter):
        control.observe(guarded(redraw), names='value')
    def reset_upload():
        selected.value = None
        info.value = ''
        box_controls.clear(); person_controls.clear()
        box_area.children = (); person_area.children = ()
        with output:
            clear_output()
    upload.observe(guarded(reset_upload), names='value')
    add_box.on_click(lambda _: add_row(['', 0, 0, 1, 1]))
    add_person.on_click(lambda _: add_row(['', 'unknown', 'unknown', 'unknown', 'unknown'], True))
    def reviewed():
        c.review(selected.value, [[v.value for v in fields] for _, fields in box_controls], [[v.value for v in fields] for _, fields in person_controls], note.value)
        message.value = '已记录人工复核版本；保存后进入历史。'
    review.on_click(guarded(reviewed))
    save.on_click(guarded(lambda: setattr(message, 'value', '已保存 '+c.store.save(c.workspace, selected.value))))
    def save_batch():
        ids = [i for i in c.ids if c.workspace.tasks[i]['status'] == 'success']
        for i in ids:
            c.store.save(c.workspace, i)
        message.value = f'已保存 {len(ids)} 条。'
    save_all.on_click(guarded(save_batch))
    refresh.on_click(guarded(lambda: setattr(history, 'options', c.history(hs.value, hd.value, hv.value))))
    def open_saved():
        if not history.value:
            raise ValueError('请选择历史记录。')
        c.open_history(history.value[0]); selected.options = c.choices(); selected.value = c.ids[0]; update(); show()
    opened.on_click(guarded(open_saved))
    export.on_click(guarded(lambda: download(c.export(list(history.value)))))
    def delete_saved():
        if not confirm.value:
            raise ValueError('请勾选确认删除。')
        c.store.delete(history.value); history.options = c.history(); confirm.value = False
        message.value = '所选历史记录已删除。'
    delete.on_click(guarded(delete_saved))
    def import_file(u, profile=False):
        rows = contents(u)
        if not rows:
            return
        path = Path(c.temporary.name)/('profile.json' if profile else 'project.zip')
        path.write_bytes(rows[0][1])
        if profile:
            set_profile(c.import_profile(path))
        else:
            message.value = str(c.store.import_zip(path)); history.options = c.history()
    project_upload.observe(guarded(lambda: import_file(project_upload)), names='value')
    profile_upload.observe(guarded(lambda: import_file(profile_upload, True)), names='value')
    def saved_profile():
        path = c.save_profile(config())
        profiles.options = [('选择已存配置', '')]+[(p['name'], k) for k, p in c.profiles().items()]
        download(path)
    save_profile.on_click(guarded(saved_profile))
    profiles.options = [('选择已存配置', '')]+[(p['name'], k) for k, p in c.profiles().items()]
    profiles.observe(guarded(lambda: set_profile(c.profiles()[profiles.value]) if profiles.value else None), names='value')
    new.on_click(lambda _: set_profile({**DEFAULT_PROFILE, 'name': '新工地'}))
    profile_panel = w.Accordion(children=[w.VBox([profiles, name, w.HTML('修改名称后保存即可复制配置'), checks, styles, threshold, text_threshold, ppe, w.HBox([new, save_profile]), profile_upload])])
    profile_panel.set_title(0, '工地配置与高级参数'); profile_panel.selected_index = None
    review_panel = w.Accordion(children=[w.VBox([w.HTML('目标：类别、左、上、右、下'), box_area, add_box, w.HTML('人员：编号、安全帽、背心、工作服、款式'), person_area, add_person, note, review])])
    review_panel.set_title(0, '人工复核'); review_panel.selected_index = None
    history_panel = w.Accordion(children=[w.VBox([w.HTML('历史需主动保存。Colab 回收前请下载 ZIP；可导入恢复，不自动连接网盘。'), hs, hd, hv, refresh, history, w.HBox([opened, export]), confirm, delete, project_upload])])
    history_panel.set_title(0, '历史与恢复'); history_panel.selected_index = None
    advanced = w.Accordion(children=[structured]); advanced.set_title(0, '高级：完整记录'); advanced.selected_index = None
    panel = w.VBox([w.HTML('<h3>图片工作台</h3>单图或最多 20 张，按同一指令顺序执行。工作服款式当前需人工复核。'), upload, scene, query, profile_panel, w.HBox([run, stop, retry]), progress, selected, w.HBox([follow, rerun]), w.HBox([view, state_filter]), category, output, info, review_panel, w.HBox([save, save_all]), message, history_panel, advanced])
    panel.controller = c
    panel.controls = {'upload': upload, 'run': run, 'selected': selected, 'progress': progress, 'scene': scene,
                      'query': query, 'stop': stop, 'retry': retry, 'show': show, 'save': save, 'history': history,
                      'refresh': refresh, 'message': message, 'review': review, 'open': opened, 'follow': follow,
                      'info': info, 'rerun': rerun}
    return panel
