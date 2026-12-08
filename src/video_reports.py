"""Read-only event navigation and honest runtime summaries shared by both UIs."""
import copy
from html import escape

KINDS = {'helmet': '安全帽', 'vest': '独立背心', 'workwear': '工作服'}
TEXT = {'unknown': '待复核', 'satisfied': '符合', 'not_satisfied': '不符合'}
ENDINGS = {'clear_evidence': '恢复明确穿戴', 'evidence_expired': '证据已过期',
           'insufficient_evidence': '证据不足', 'scene_change': '镜头变化', 'task_ended': '任务结束'}
EVENT_HEADERS = ['事件', '人员轨迹', '检查项', '开始（秒）', '确认（秒）', '最后证据（秒）', '结束原因', '关键帧复核']


def event_choices(record):
    return [(f"事件 {e['id']} · {e['track_id']} · {KINDS.get(e['check'], e['check'])} · {e['start']:.2f} 秒", str(e['id']))
            for e in (record or {}).get('events', [])]


def event_target(record, identity):
    event = next((e for e in (record or {}).get('events', []) if str(e['id']) == str(identity)), None)
    if event is None:
        raise ValueError('请选择当前视频中的事件。')
    candidates = [(i, f) for i, f in enumerate(record.get('frames', []))
                  if f['image'] in event['keyframes'] and any(p['track_id'] == event['track_id'] for p in f['persons'])]
    if not candidates:
        raise ValueError('该事件没有可打开的人员关键帧。')
    index, _ = min(candidates, key=lambda item: abs(item[1]['time'] - event['confirmed_at']))
    return str(index), event['track_id']


def event_rows(record):
    record = record or {}
    latest = {(v['frame_index'], v['track_id']): v for v in record.get('reviews', [])}
    rows = []
    for e in record.get('events', []):
        related = [(i, f) for i, f in enumerate(record.get('frames', [])) if f['image'] in e['keyframes']]
        reviewed = [(f['time'], latest[(i, e['track_id'])]) for i, f in related if (i, e['track_id']) in latest]
        note = '；'.join(f"{t:.2f}秒：{TEXT[v['decision']]}" for t, v in reviewed) or '未复核'
        rows.append([e['id'], e['track_id'], KINDS.get(e['check'], e['check']), e['start'],
                     e['confirmed_at'], e['last_observed'], ENDINGS.get(e['end_reason'], '持续观察'), note])
    return rows


def runtime_report(record):
    r = record or {}
    people = [p for f in r.get('frames', []) for p in f['persons']]
    general = r.get('scene') == 'general'
    objects = [o for f in r.get('frames', []) for o in f.get('objects', [])] if general else people
    elapsed = r.get('elapsed_seconds')
    # Count decoded source duration, including the final frame interval; do not
    # mistake the requested limit or last sampled timestamp for actual coverage.
    decoded = r.get('decoded_seconds')
    unknown = (sum(o.get('verification', {}).get('status') == 'unknown' for o in objects) if general
               else sum(p['decision']['status'] == 'unknown' for p in people))
    delays = [max(0, e['confirmed_at'] - e['start']) for e in r.get('events', [])]
    return {'schema_version': 1, 'task_id': r.get('id'), 'status': r.get('status'),
            'scene': r.get('scene', 'construction'), 'query': r.get('query', ''),
            'elapsed_seconds': elapsed, 'decoded_seconds': decoded,
            'source_seconds': r.get('duration_seconds'), 'preview_seconds': r.get('preview_seconds'),
            'tracking_calls': r.get('tracking_calls'), 'processing_fps': r.get('processing_fps'),
            'wall_seconds_per_source_second': elapsed / decoded if elapsed is not None and decoded else None,
            'keyframes': len(r.get('frames', [])), 'person_observations': len(people),
            'object_observations': len(objects),
            'unknown_observation_fraction': unknown / len(objects) if objects else None,
            'events': len(r.get('events', [])),
            'mean_confirmation_delay_seconds': sum(delays) / len(delays) if delays else None,
            'process_cuda_peak_allocated_mb': r.get('process_cuda_peak_allocated_mb'),
            'settings': copy.deepcopy(r.get('settings', {})), 'manifest': copy.deepcopy(r.get('manifest', {})),
            'accuracy': {'id_switches': None, 'false_positives': None, 'false_negatives': None,
                         'reason': '需要独立人工标注的现场视频，尚未评估。'},
            'scope': '速度包含初始化与等待；显存为整个进程峰值。观察次数按关键帧计数，不是独立目标数量。复核仅适用于对应关键帧，不能代表整段视频。'}


def report_text(record):
    if not record:
        return '上传视频并开始后显示运行报告。图片任务请在识别结果中查看。'
    r = runtime_report(record)
    def number(value, suffix=''):
        return '尚无数据' if value is None else f'{value:.2f}{suffix}'
    return '\n'.join([
        '运行报告（' + ('最终' if record['status'] in ('success', 'failed', 'cancelled') else '处理中') + '）',
        f"耗时：{number(r['elapsed_seconds'], ' 秒')}；跟踪吞吐：{number(r['processing_fps'], ' 帧/秒')}",
        f"已解码：{number(r['decoded_seconds'], ' 秒')}；每秒源视频耗时：{number(r['wall_seconds_per_source_second'], ' 秒')}",
        f"标注成片：{number(r['preview_seconds'], ' 秒')} / 原视频：{number(r['source_seconds'], ' 秒')}",
        f"关键帧：{r['keyframes']}；目标观察：{r['object_observations']}；待复核占比：{number(None if r['unknown_observation_fraction'] is None else 100*r['unknown_observation_fraction'], '%')}",
        f"事件：{r['events']}；平均证据确认延迟：{number(r['mean_confirmation_delay_seconds'], ' 秒')}",
        f"进程显存峰值：{number(r['process_cuda_peak_allocated_mb'], ' MB')}",
        r['scope'], '编号切换、误报、漏报：尚未评估；以上数据不代表实时性能或现场精度。'])


def report_html(record):
    if not record:
        return '<section class="ov-report"><h3>运行概览</h3><p>完成视频任务后，这里将显示处理耗时、证据覆盖和事件统计。</p></section>'
    r = runtime_report(record)
    def value(number, unit=''):
        return '暂无数据' if number is None else f'{number:.2f}{unit}'
    metrics = [('处理耗时', value(r['elapsed_seconds'], ' 秒')),
               ('跟踪吞吐', value(r['processing_fps'], ' 帧/秒')),
               ('已解码时长', value(r['decoded_seconds'], ' 秒')),
               ('标注成片 / 原视频', f"{value(r['preview_seconds'], ' 秒')} / {value(r['source_seconds'], ' 秒')}"),
               ('待复核观察', value(None if r['unknown_observation_fraction'] is None else 100*r['unknown_observation_fraction'], '%')),
               ('疑似事件', str(r['events'])),
               ('证据确认延迟', value(r['mean_confirmation_delay_seconds'], ' 秒'))]
    if r['scene'] == 'general':
        metrics[-2:] = [('关键帧', str(r['keyframes'])), ('目标观察', str(r['object_observations']))]
    cards = ''.join('<div class="ov-metric"><span>'+escape(label)+'</span><strong>'+escape(v)+'</strong></div>' for label,v in metrics)
    return ('<section class="ov-report"><h3>运行概览</h3><div class="ov-metrics">'+cards+'</div>'
            '<p>关键帧 '+str(r['keyframes'])+' 张 · 目标观察 '+str(r['object_observations'])+' 次</p>'
            '<p>每秒源视频耗时：'+escape(value(r['wall_seconds_per_source_second'], ' 秒'))+
            ' · 进程显存峰值：'+escape(value(r['process_cuda_peak_allocated_mb'], ' MB'))+'</p>'
            '<div class="ov-scope">'+escape(r['scope'])+
            '<p>编号切换、误报、漏报：尚未评估。运行数据不代表实时性能或现场精度。</p></div></section>')
