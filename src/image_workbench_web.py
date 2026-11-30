"""Gradio adapter for the shared image workbench."""
from pathlib import Path
import gradio as gr
from src.image_workbench import ImageWorkbench
from src.site_profiles import DEFAULT_PROFILE

CHECKS = [('安全帽', 'helmet'), ('独立反光背心', 'vest'), ('广义工作服（当前需复核）', 'workwear')]
STYLES = [('背心', 'vest'), ('短袖', 'short_sleeve'), ('长袖', 'long_sleeve'), ('外套', 'jacket'), ('连体', 'coverall')]


def build_image_workbench():
    with gr.Tab('图片工作台'):
        controller = gr.State(value=lambda: ImageWorkbench(), time_to_live=3600, delete_callback=lambda c: c.close())
        gr.Markdown('单图／最多 20 张小批量；先临时处理，点击保存才进入历史。广义工作服款式目前仅支持规则配置，模型结论需要复核。')
        with gr.Row():
            with gr.Column():
                files = gr.File(file_count='multiple', type='filepath', label='图片（每张 ≤40 MB，每批 ≤200 MB）')
                scene = gr.Radio([('通用识别', 'general'), ('工地检查', 'construction')], value='general', label='场景')
                query = gr.Textbox(value='框出所有人', label='通用识别指令／单图追问')
                with gr.Accordion('工地配置与检测参数', open=False):
                    saved_profile = gr.Dropdown(label='已保存配置', choices=[], interactive=True)
                    refresh_profiles = gr.Button('刷新配置')
                    name = gr.Textbox(value='默认工地', label='配置名称（修改名称后保存即复制）')
                    checks = gr.CheckboxGroup(CHECKS, value=['helmet', 'vest'], label='检查项')
                    styles = gr.CheckboxGroup(STYLES, value=DEFAULT_PROFILE['allowed_styles'], label='允许任一种工作服款式')
                    threshold = gr.Slider(.1, .9, value=.3, label='检测阈值')
                    text_threshold = gr.Slider(.1, .9, value=.25, label='文本阈值')
                    ppe = gr.Checkbox(value=True, label='专用装备复核')
                    save_profile = gr.Button('保存配置并导出')
                    new_profile = gr.Button('新建默认配置')
                    profile_file = gr.File(label='导入工地配置 JSON', type='filepath')
                    import_profile = gr.Button('导入配置')
                    profile_download = gr.File(label='配置下载')
                with gr.Row():
                    run = gr.Button('识别图片', variant='primary')
                    cancel = gr.Button('停止后续任务')
                    retry = gr.Button('仅重试失败项')
                tasks = gr.Dataframe(headers=['编号', '图片', '执行状态', '结论', '耗时秒', '错误'], interactive=False, label='任务进度')
                selected = gr.Dropdown(label='查看任务', choices=[], interactive=True)
                follow = gr.Button('对所选通用图片继续追问')
                rerun = gr.Button('重新识别所选图片（使用当前配置）')
            with gr.Column():
                view = gr.Radio([('结果图', 'result'), ('原图', 'original'), ('人工复核图', 'review')], value='result', label='显示')
                category = gr.Textbox(label='类别筛选（留空显示全部）')
                state_filter = gr.Dropdown([('全部', 'all'), ('符合', 'satisfied'), ('不符合', 'not_satisfied'), ('待复核', 'unknown')], value='all', label='目标状态筛选')
                picture = gr.Image(type='pil', label='编号＋短名称；详细依据见下方')
                summary = gr.Textbox(label='任务说明', lines=4, interactive=False)
                evidence = gr.Dataframe(headers=['编号', '类别', '状态', '来源', '依据'], interactive=False, label='对象依据')
                with gr.Accordion('人工复核', open=False):
                    boxes = gr.Dataframe(headers=['类别', '左', '上', '右', '下'], datatype=['str', 'number', 'number', 'number', 'number'], type='array', interactive=True, label='纠正类别和坐标；可增删行')
                    persons = gr.Dataframe(headers=['人员编号', '安全帽', '背心', '工作服', '工作服款式'], type='array', interactive=True, label='状态 present/absent/unknown；款式 vest/short_sleeve/long_sleeve/jacket/coverall/unknown')
                    note = gr.Textbox(label='复核备注')
                    review = gr.Button('记录人工复核版本')
                save = gr.Button('保存所选结果到历史')
                save_all = gr.Button('保存本批成功结果')
                with gr.Accordion('高级：完整记录', open=False):
                    detail = gr.JSON()
        message = gr.Textbox(label='操作消息', interactive=False)
        with gr.Accordion('历史记录与项目恢复', open=False):
            gr.Markdown('Colab 运行环境回收会丢失未下载记录，请导出项目 ZIP 备份。删除仅影响所选历史记录。')
            with gr.Row():
                hscene = gr.Dropdown(['all', 'general', 'construction'], value='all', label='场景')
                date = gr.Textbox(label='日期前缀 YYYY-MM-DD（UTC）')
                hdecision = gr.Dropdown(['all', 'satisfied', 'not_satisfied', 'unknown'], value='all', label='原始结论')
            history = gr.Dropdown(choices=[], multiselect=True, interactive=True, label='选择历史记录')
            refresh = gr.Button('刷新历史')
            open_history = gr.Button('打开所选第一条')
            export = gr.Button('导出所选记录')
            download = gr.File(label='项目 ZIP 下载')
            delete_check = gr.Checkbox(label='确认删除所选历史记录')
            delete = gr.Button('删除所选历史记录')
            archive = gr.File(type='filepath', label='导入项目 ZIP')
            restore = gr.Button('恢复项目')

        config_inputs = [name, checks, styles, threshold, text_threshold, ppe]
        def config(c, *values):
            return c.profile(*values)
        def updates(c):
            return c.workspace.table(c.ids), gr.update(choices=c.choices(), value=c.ids[0] if c.ids else None)
        def execute(c, paths, s, q, *values):
            if not paths:
                raise gr.Error('请先上传图片。')
            if len(paths) > 20 or sum(Path(p).stat().st_size for p in paths) > 200*1024**2:
                raise gr.Error('每批最多 20 张，总输入不得超过 200 MB。')
            c.enqueue([(Path(p).name, Path(p).read_bytes()) for p in paths], s, q, config(c, *values))
            yield updates(c)
            for _ in c.workspace.execute(c.ids):
                yield updates(c)
        def reexecute(c):
            for _ in c.workspace.execute(c.ids, retry=True):
                yield updates(c)
        def followup(c, identity, s, q, *values):
            if not identity:
                raise gr.Error('请选择图片。')
            if s != 'general':
                raise gr.Error('追问仅用于通用识别；工地检查请重新识别。')
            c.ids = c.workspace.followup(identity, q, config(c, *values))
            for _ in c.workspace.execute(c.ids):
                yield updates(c)
        def show(c, identity, v, label, status):
            if not identity:
                return None, '', [], [], [], None
            task, b, p = c.details(identity)
            r = task.get('result') or {}
            from src.image_workspace import STATUS_TEXT
            import json
            rows = [[o['object_id'], o['label'], STATUS_TEXT[o['status']], str(o['source']), json.dumps(o['evidence'], ensure_ascii=False)] for o in r.get('objects', [])]
            for person in r.get('persons', []):
                states = {k: person.get(k+'_status', 'unknown') for k in ('helmet', 'vest')}
                rows.append(['P'+str(person['person_id']), '人员穿戴', '见依据', '人员与装备关联', json.dumps(states, ensure_ascii=False)])
            text = task.get('error') or r.get('message', '')
            if r.get('decision'):
                text += '\n' + STATUS_TEXT[r['decision']['status']] + '\n' + '\n'.join(x['reason'] for x in r['decision'].get('checks', []))
            if task['reviews'] and task['reviews'][-1].get('decision'):
                text += '\n人工复核结论：' + STATUS_TEXT[task['reviews'][-1]['decision']['status']]
            text += '\n' + c.summary()
            image = c.workspace.render(identity, v, label, status) if not task.get('input_error') else None
            return image, text, rows, b, p, task
        run_event = run.click(execute, [controller, files, scene, query]+config_inputs, [tasks, selected], concurrency_id='models', concurrency_limit=1)
        retry_event = retry.click(reexecute, controller, [tasks, selected], concurrency_id='models', concurrency_limit=1)
        follow_event = follow.click(followup, [controller, selected, scene, query]+config_inputs, [tasks, selected], concurrency_id='models', concurrency_limit=1)
        def rerunning(c, identity, s, q, *values):
            c.rerun(identity, s, q, config(c, *values))
            for _ in c.workspace.execute(c.ids):
                yield updates(c)
        rerun_event = rerun.click(rerunning, [controller, selected, scene, query]+config_inputs, [tasks, selected], concurrency_id='models', concurrency_limit=1)
        cancel.click(lambda c: (c.workspace.cancel(), '已请求停止；当前推理结束后停止后续图片。')[1], controller, message, queue=False)
        show_inputs = [controller, selected, view, category, state_filter]
        show_outputs = [picture, summary, evidence, boxes, persons, detail]
        selected.change(show, show_inputs, show_outputs)
        for event in (run_event, retry_event, follow_event, rerun_event):
            event.then(show, show_inputs, show_outputs)
        for component in (view, category, state_filter):
            component.change(lambda c, i, v, l, s: c.workspace.render(i, v, l, s) if i and not c.workspace.tasks[i].get('input_error') else None, show_inputs, picture)
        def reviewed(c, i, b, p, n):
            c.review(i, b, p, n)
            return '已记录复核版本；请点击保存更新历史。'
        review.click(reviewed, [controller, selected, boxes, persons, note], message)
        save.click(lambda c, i: '已保存 '+c.store.save(c.workspace, i), [controller, selected], message)
        def saved_all(c):
            ids = [i for i in c.ids if c.workspace.tasks[i]['status'] == 'success']
            for i in ids:
                c.store.save(c.workspace, i)
            return f'已保存 {len(ids)} 条成功记录。'
        save_all.click(saved_all, controller, message)
        refresh.click(lambda c, s, d, v: gr.update(choices=c.history(s, d, v), value=[]), [controller, hscene, date, hdecision], history)
        def opened(c, ids):
            if not ids:
                raise gr.Error('请选择历史记录。')
            c.open_history(ids[0])
            return updates(c)
        open_history.click(opened, [controller, history], [tasks, selected])
        export.click(lambda c, ids: c.export(ids or []), [controller, history], download)
        def deleted(c, ids, confirmed):
            if not confirmed:
                raise gr.Error('请勾选确认删除。')
            c.store.delete(ids or [])
            return gr.update(choices=c.history(), value=[]), '所选历史记录已删除。'
        delete.click(deleted, [controller, history, delete_check], [history, message])
        restore.click(lambda c, p: str(c.store.import_zip(p)), [controller, archive], message)
        save_profile.click(lambda c, *v: c.save_profile(config(c, *v)), [controller]+config_inputs, profile_download)
        refresh_profiles.click(lambda c: gr.update(choices=[(p['name'], key) for key, p in c.profiles().items()]), controller, saved_profile)
        def values(p):
            return tuple(p[k] for k in ('name', 'checks', 'allowed_styles', 'threshold', 'text_threshold', 'use_ppe'))
        saved_profile.change(lambda c, key: values(c.profiles()[key]) if key else values(DEFAULT_PROFILE), [controller, saved_profile], config_inputs)
        new_profile.click(lambda: values({**DEFAULT_PROFILE, 'name': '新工地'}), outputs=config_inputs)
        import_profile.click(lambda c, p: values(c.import_profile(p)), [controller, profile_file], config_inputs)
        # Selection belongs to the displayed result, never implicitly to a new upload.
        files.change(lambda: (None, None, '', [], [], [], None), outputs=[selected, picture, summary, evidence, boxes, persons, detail], queue=False)
        return {'controller': controller, 'run': execute, 'show': show, 'retry': reexecute,
                'followup': followup, 'rerun': rerunning, 'review': reviewed, 'save_all': saved_all,
                'open_history': opened}
