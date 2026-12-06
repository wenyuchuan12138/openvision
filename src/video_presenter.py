"""Shared video presentation data without frontend dependencies."""
from src.video_workspace import TEXT

KINDS = {'helmet': '安全帽', 'vest': '独立背心', 'workwear': '工作服'}
OBSERVED = {'present': '已检出穿戴证据', 'absent': '明确缺失证据', 'unknown': '证据不足'}
ENDINGS = {'clear_evidence': '恢复明确穿戴', 'evidence_expired': '证据已过期',
           'insufficient_evidence': '证据不足', 'scene_change': '镜头变化', 'task_ended': '任务结束'}


def status(c):
    r = c.snapshot()
    if not r:
        return '先上传视频并选择工地配置。'
    label = {'queued': '排队', 'running': '处理中', 'success': '完成', 'failed': '失败', 'cancelled': '已停止'}[r['status']]
    if r.get('scene') == 'general':
        return (f"{r['filename']} · {label} · {r['progress']:.0%} · 已分析 {r['processed_seconds']:.1f} 秒"
                f" · {len(r['frames'])} 张关键帧 · 目标：{r.get('query', '')}" +
                (f"\n{r['error']}" if r['error'] else ''))
    return f"{r['filename']} · {label} · {r['progress']:.0%} · 已分析 {r['processed_seconds']:.1f} 秒 · {len(r['frames'])} 张关键帧 · {len(r['events'])} 个疑似不符合事件" + (f"\n{r['error']}" if r['error'] else '')


def frame_details(c, index):
    r = c.snapshot()
    if not r or not r['frames']:
        return [], [], []
    frame = r['frames'][min(max(int(index), 0), len(r['frames'])-1)]
    if r.get('scene') == 'general':
        rows = [[o['track_id'], o['label'],
                 '待复核' if o.get('verification', {}).get('status') == 'unknown' else '匹配',
                 o.get('source', '检测模型'), '连续观察' if o.get('persistent') else '首次或短暂观察']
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

