"""Shared video presentation data without frontend dependencies."""
from src.video_workspace import TEXT

KINDS = {'helmet': '安全帽', 'vest': '独立背心', 'workwear': '工作服'}
OBSERVED = {'present': '已检出穿戴证据', 'absent': '明确缺失证据', 'unknown': '证据不足'}
UNCERTAIN_REASONS = {
    'no_local_vest_confirmation': '局部复检未找到足够的背心证据',
    'crop_too_small': '局部区域过小',
    'duplicate_proposal_removed': '候选框重复，无法确认归属',
}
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
    summary += f" · {len(r['events'])} 个疑似不符合事件"
    if r['frames']:
        latest = r['frames'][-1]['persons']
        pending = sum(p['decision']['status'] == 'unknown' for p in latest)
        if pending:
            summary += f" · 最新复核帧 {pending}/{len(latest)} 人待复核"
        decisions = [status for p in latest for status in p['decision']['checks'].values()]
        if decisions:
            decided = sum(status in ('satisfied', 'not_satisfied') for status in decisions)
            summary += f" · 连续判定覆盖率 {decided/len(decisions):.0%}（{decided}/{len(decisions)} 项）"
            pending_confirmation = sum(
                value == 'unknown' and p.get('association_reliable', False)
                and kind != 'workwear' and p.get('evidence', {}).get(kind + '_status') in ('present', 'absent')
                for p in latest for kind, value in p['decision']['checks'].items()
            )
            if pending_confirmation:
                summary += f" · {pending_confirmation} 项已有单帧证据，等待连续确认"
        summary += ' · 视频识别准确率未评估（需人工标注）'
    return f"{summary}{error}"


def video_object_needs_review(obj):
    return obj.get('pending_confirmation', False) or obj.get('verification', {}).get('status') == 'unknown'


def _observed_equipment(evidence, kind):
    if kind == 'workwear':
        return '模型暂不支持完整款式'
    observed = evidence.get(kind + '_status', 'unknown')
    if observed == 'unknown':
        return UNCERTAIN_REASONS.get(evidence.get(kind + '_reason'), OBSERVED['unknown'])
    return OBSERVED.get(observed, OBSERVED['unknown'])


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
              '；'.join(KINDS[k]+'：'+_observed_equipment(p['evidence'], k) for k in r['profile']['checks'])]
              for p in frame['persons']]
    events = [[e['id'], e['track_id'], KINDS[e['check']], e['start'], e['confirmed_at'], e['last_observed'],
               ENDINGS.get(e['end_reason'], '持续观察')] for e in r['events']]
    return people, events, [p['track_id'] for p in frame['persons']]

