"""Lossless byte provenance for observation; no policy or learning mutation."""
from __future__ import annotations


def utterance_text(row):
    raw = row.get('utterance_hex')
    if isinstance(raw, str):
        try:
            return bytes.fromhex(raw).decode('utf-8', 'replace')
        except ValueError:
            pass
    return str((row.get('world') or {}).get('child_text') or '')


def batch_observation(adapter, batch):
    parts = []
    for span in batch.spans:
        event = adapter.store.events[span.event_id]
        raw = bytes(batch.payload[span.byte_start:span.byte_end])
        prefix = len(event.envelope_prefix.encode('utf-8'))
        body = raw[prefix:]
        parts.append(dict(event_id=span.event_id, consumption_id=span.consumption_id,
            speaker_id=span.producer_id, payload_hex=body.hex(), text=body.decode('utf-8', 'replace'),
            byte_start=span.byte_start, byte_end=span.byte_end, original_offset=span.original_offset,
            reply_to_action_ids=list(span.reply_to_action_ids), exposure_kind=span.exposure_kind,
            source=event.metadata.get('source', span.producer_id),
            causal_link_kind=event.causal_link_kind,
            metadata={k:v for k,v in event.metadata.items() if k != '_observed_condition'}))
    first = parts[0] if parts else {}
    ids = list(dict.fromkeys(p['speaker_id'] for p in parts))
    return dict(channel='event_receive', child_text='', speaker_id=ids[0] if len(ids)==1 else 'multiple',
        source='text' if ids == ['book'] else 'object',
        received_messages=parts, text_reply='\n'.join(p['text'] for p in parts),
        mother_reply='\n'.join(p['text'] for p in parts if p['speaker_id']=='mother'),
        mother_bytes=sum(p['byte_end']-p['byte_start'] for p in parts if p['speaker_id']=='mother'),
        observe_target_ids=ids, reply_to_action_ids=list(dict.fromkeys(a for p in parts for a in p['reply_to_action_ids'])),
        **{k:v for k,v in first.get('metadata', {}).items() if k not in ('source', 'channel')})


def repair_observation_history(port, log_path):
    """Rebuild observation-only summaries from immutable bytes, keeping prior records."""
    import copy
    import json
    from collections import Counter
    from pathlib import Path
    from scripts.ib_local.body_mirror import classify_utterance
    traces, kinds, examples = [], [], []
    phases = Counter()
    for line in Path(log_path).read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        phase = (row.get('event_world') or {}).get('phase')
        if phase not in ('express', 'receive'):
            continue
        activity = phase if phase == 'express' or row.get('external_bytes', 0) else 'wait'
        phases[activity] += 1
        if activity == 'wait':
            continue
        text = utterance_text(row) if phase == 'express' else ''
        trace = copy.deepcopy(row.get('learning_trace') or {})
        trace['cycle'] = row.get('cycle')
        trace.setdefault('situation', {})['activity'] = activity
        ec = trace.setdefault('expression_choice', {})
        ec['utterance_text'] = text[:100]
        classified = classify_utterance(text)
        ec['form_label'] = classified['form_label'] if phase == 'express' else '听取'
        trace['followup'] = dict(status='unmeasured', reused_from_self=[], reused_from_reply=[])
        traces.append(trace)
        if phase == 'express':
            kinds.append(classified['kind'])
            if text: examples.append(dict(cycle=row.get('cycle'), text=text))
    correction = ('观察记录校正：旧v21复盘把听取和等待记成沉默，且漏读发言字节。'
                  f'此日志实际有{phases["express"]}次表达决策、{phases["receive"]}次听取、{phases["wait"]}次等待。'
                  '请依据校正后的近期轨迹重新评估画像；早先据此得出的持续沉默或退缩判断需重新核对。'
                  '引用梦漓的词需与当轮原话逐字对应，书页和观察摘要属于背景。')
    old = port.care_plan_tracker.mengli_model_summary
    port.recent_traces = traces[-24:]
    port.care_plan_tracker.recent_kinds = kinds[-port.care_plan_tracker.window_size:]
    port.care_plan_tracker.mengli_model_summary = correction
    port.turns_since_reflection = max(port.turns_since_reflection, 24)
    return dict(source=str(log_path), counts=dict(phases), recent_examples=examples[-12:],
                previous_model=old, correction=correction)
