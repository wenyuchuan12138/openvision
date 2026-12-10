"""Shared video presentation data without frontend dependencies."""
from src.video_workspace import TEXT

KINDS = {'helmet': '安全帽', 'vest': '独立背心', 'workwear': '工作服'}
OBSERVED = {'present': '已检出穿戴证据', 'absent': '明确缺失证据', 'unknown': '证据不足'}
ENDINGS = {'clear_evidence': '恢复明确穿戴', 'evidence_expired': '证据已过期',
           'insufficient_evidence': '证据不足', 'scene_change': '镜头变化', 'task_ended': '任务结束'}


def status(c):
    r = c.snapshot()
    if not r:
        return '先上传视频，再选择识别用途。'
    label = {'queued': '排队', 'running': '处理中', 'success': '完成', 'failed': '失败', 'cancelled': '已停止'}[r['status']]
    summary = f"{r['filename']} · {label} · {r['progress']:.0%}"
    preview = r.get('preview_seconds')
    duration = r.get('duration_seconds')
    if r['status'] == 'success' and r.get('truncated_at_seconds') is not None:
        summary += f" · 达到处理上限，仅导出前 {r['truncated_at_seconds']:g} 秒"
    if preview is not None and duration is not None:
        summary += f' · 标注成片 {preview:.1f} 秒 / 原视频 {duration:.1f} 秒'
    else:
        summary += f" · 已处理至 {r['processed_seconds']:.1f} 秒"
    summary += f" · {len(r['frames'])} 张关键帧"
    error = f"\n{r['error']}" if r['error'] else ''
    if r.get('scene') == 'general':
        return f"{summary} · 目标：{r.get('query', '')}{error}"
    return f"{summary} · {len(r['events'])} 个疑似不符合事件{error}"


def video_object_needs_review(obj):
    return obj.get('pending_confirmation', False) or obj.get('verification', {}).get('status') == 'unknown'


def frame_details(c, index):
    r = c.snapshot()
    if not r or not r['frames']:
        return [], [], []
    frame = r['frames'][min(max(int(index), 0), len(r['frames'])-1)]
    if r.get('scene') == 'general':
        rows = [[o['track_id'], o['label'],
                 '待复核' if video_object_needs_review(o) else '匹配',
                 o.get('source', '检测模型'), '低分候选，待后续帧确认' if o.get('pending_confirmation')
                 else '连续观察' if o.get('persistent') else '首次或短暂观察']
                for o in frame.get('objects', [])]
        return rows, [], [o['track_id'] for o in frame.get('objects', [])]
    people = [[p['track_id'], TEXT[p['decision']['status']],
               '；'.join(KINDS[k]+'：'+TEXT[v] for k, v in p['decision']['checks'].items()),
               '可靠匹配' if p['association_reliable'] else '待复核',
               '；'.join(KINDS[k]+'：'+(OBSERVED.get(p['evidence'].get(k+'_status'), '证据不足') if k != 'workwear' else '模型暂不支持完整款式') for k in r['profile']['checks'])]
              for p in frame['persons']]
    events = [[e['id'], e['track_id'], KINDS[e['check']], e['start'], e['confirmed_at'], e['last_observed'],
               ENDINGS.get(e['end_reason'], '持续观察')] for e in r['events']]
    return people, events, [p['track_id'] for p in frame['persons']]

