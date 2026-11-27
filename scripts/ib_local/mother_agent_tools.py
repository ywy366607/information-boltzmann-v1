"""Read-only & policy-level reflection tools for the DSH Mother Agent (v20).

Strict invariants:
  - Invoked ONLY during periodic reflection turns (NEVER on daily dialogue turns),
    so the daily DSH KV-cache prefix stays 100% untouched.
  - Zero access to private optimizer tensors, raw future held-out text, or weights;
    every observation is mediated through the archived episodes, learning chain,
    and whitelisted codebase inspection.
  - Environment/policy adjustments validate inputs strictly (e.g. simplex-normalized
    diet weights allowing 0.0 on individual tracks) and record an explicit
    ``expected_outcome`` audited at the next periodic reflection.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import time
from typing import Any, Callable


_REPO_ROOT = Path(__file__).resolve().parents[2]
_ALLOWED_CODE_PREFIXES = (
    'scripts/ib_local/',
    'scripts/run_unified_mengli_life.py',
    'docs/',
)
_MAX_CODE_LINES = 100

TOOL_PROTOCOL_PROMPT = (
    '[复盘工具可用（仅限本轮复盘，不影响日常对话）]\n'
    '你可以直接输出最终复盘JSON；若需查证或调整教学环境，也可先调用1个工具（最多4轮），'
    '只输出工具JSON：{"tool":"工具名","arguments":{...}}。\n'
    '可用工具：\n'
    '1. query_episodes(cycles?, unknown_id?, episode_id?, limit=8) — 查指定轮次或疑问的真实经历与回应文本\n'
    '2. query_learning_trajectory(unknown_id?, last_n=32) — 查ΔG走势、活跃疑问进度(verified_count/realized_use)与食谱在场\n'
    '3. read_code_slice(rel_path, start_line=1, end_line=80) — 只读核对白名单源码(scripts/ib_local/等, <=100行)\n'
    '4. write_diagnostic_report(title, summary, findings) — 向 mother_diagnostics/ 写入阶段诊断手记\n'
    '5. adjust_umwelt_policy(english_weight?, chinese_weight?, dialogue_weight?, mirror_ratio?, '
    'presence_action?="stay"|"step_away"|"return", solo_minutes?, farewell_message?, topic_hint?, '
    'expected_outcome="明确预期变化") — 调整多源食谱配比(单项可为0, 和>0)、镜映率或短暂离开/返回；每次调整须附带expected_outcome供下期复盘对照。'
)


def _extract_json_dict(raw: str) -> dict | None:
    text = (raw or '').strip()
    if not text:
        return None
    if text.startswith('```'):
        text = re.sub(r'^```(?:json)?\s*', '', text)
        text = re.sub(r'\s*```$', '', text)
    start = text.find('{')
    end = text.rfind('}')
    if start < 0 or end <= start:
        return None
    try:
        obj = json.loads(text[start:end + 1])
    except Exception:
        return None
    return obj if isinstance(obj, dict) else None


def parse_tool_call(raw: str) -> tuple[str, dict] | None:
    """Return ``(tool_name, arguments)`` if ``raw`` is a tool call, else ``None``."""
    obj = _extract_json_dict(raw)
    if obj is None:
        return None
    tool_name = obj.get('tool')
    if not isinstance(tool_name, str) or not tool_name.strip():
        return None
    if 'mengli_model' in obj and 'progress_note' in obj:
        return None
    args = obj.get('arguments')
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return None
    return tool_name.strip(), args


def _get_archive(engine):
    if engine is None:
        return None
    model = getattr(engine, 'model', None)
    return getattr(model, '_causal_archive', None) if model is not None else None


def query_episodes(
    engine,
    port,
    *,
    cycles: list[int] | None = None,
    unknown_id: str | None = None,
    episode_id: int | None = None,
    limit: int = 8,
) -> dict:
    """Inspect recent learning traces and causal archive episodes (read-only)."""
    cap = max(1, min(20, int(limit or 8)))
    cycle_filter = None
    if isinstance(cycles, (list, tuple, set)):
        cycle_filter = {int(c) for c in cycles}
    elif isinstance(cycles, (int, float)):
        cycle_filter = {int(cycles)}

    traces_out = []
    if port is not None:
        for tr in reversed(getattr(port, 'recent_traces', ()) or ()):
            if not isinstance(tr, dict):
                continue
            cyc = tr.get('cycle')
            if cycle_filter is not None and cyc not in cycle_filter:
                continue
            prog = tr.get('program') or {}
            tr_uid = prog.get('unknown_id') or (tr.get('unknown_state') or {}).get('identity')
            if unknown_id and str(tr_uid or '') != str(unknown_id):
                continue
            traces_out.append(dict(
                cycle=cyc,
                channel=tr.get('channel'),
                child_text=tr.get('child_text', ''),
                mother_reply=tr.get('mother_reply', ''),
                metal_g=tr.get('metal_g'),
                unknown_id=tr_uid,
                placement=prog.get('placement'),
                admission_reason=prog.get('admission_reason'),
                memory_slots=[
                    dict(slot=s.get('slot'), text=s.get('text', ''), age_bytes=s.get('age_bytes'))
                    for s in (tr.get('memory_recall') or {}).get('top_slots', [])[:3]
                ],
            ))
            if len(traces_out) >= cap:
                break

    archive = _get_archive(engine)
    db_rows = []
    if archive is not None and getattr(archive, 'db', None) is not None:
        db = archive.db
        try:
            if episode_id is not None:
                rows = db.execute(
                    'SELECT id, clock, signature, source_kind FROM episodes WHERE id=? LIMIT ?',
                    (int(episode_id), cap),
                ).fetchall()
            elif unknown_id:
                rows = db.execute(
                    'SELECT e.id, e.clock, e.signature, e.source_kind '
                    'FROM episodes e JOIN unknown_turns t ON t.episode_id=e.id '
                    'WHERE t.unknown_id=? ORDER BY e.id DESC LIMIT ?',
                    (str(unknown_id), cap),
                ).fetchall()
            else:
                rows = db.execute(
                    'SELECT id, clock, signature, source_kind FROM episodes ORDER BY id DESC LIMIT ?',
                    (cap,),
                ).fetchall()
            for eid, clk, sig, skind in rows:
                part = None
                try:
                    p_row = db.execute(
                        'SELECT unknown_id, question_version, admitted, admission_score, admission_reason, channel '
                        'FROM unknown_participation WHERE episode_id=? ORDER BY id DESC LIMIT 1',
                        (eid,),
                    ).fetchone()
                    if p_row:
                        part = dict(
                            unknown_id=p_row[0],
                            question_version=p_row[1],
                            admitted=bool(p_row[2]),
                            admission_score=round(float(p_row[3]), 4),
                            admission_reason=p_row[4],
                            channel=p_row[5],
                        )
                except Exception:
                    part = None
                db_rows.append(dict(
                    episode_id=int(eid),
                    clock=int(clk),
                    signature=sig,
                    source_kind=skind,
                    participation=part,
                ))
        except Exception as exc:
            return dict(ok=True, traces=traces_out, archive_episodes=[], archive_note=f'{type(exc).__name__}: {exc}')

    return dict(ok=True, traces=traces_out, archive_episodes=db_rows, count=len(traces_out))


def query_learning_trajectory(
    engine,
    port,
    *,
    unknown_id: str | None = None,
    last_n: int = 32,
) -> dict:
    """Summarize recent ΔG trend, active question progress, gaze breakdown, and diet policy."""
    n = max(1, min(64, int(last_n or 32)))
    mg = list(getattr(port, 'recent_metal_g', ()) or ())[-n:] if port is not None else []
    mv = list(getattr(port, 'mirror_g', ()) or ())[-n:] if port is not None else []
    bo = list(getattr(port, 'book_only_g', ()) or ())[-n:] if port is not None else []

    out: dict[str, Any] = dict(
        ok=True,
        metal_g=dict(
            count=len(mg),
            mean=(round(sum(mg) / len(mg), 5) if mg else None),
            recent=[round(float(x), 5) for x in mg[-12:]],
            mirror_mean=(round(sum(mv) / len(mv), 5) if mv else None),
            book_only_mean=(round(sum(bo) / len(bo), 5) if bo else None),
        ),
    )
    if port is not None:
        tracker = getattr(port, 'care_plan_tracker', None)
        out['care_plan'] = (
            dict(stage=tracker.stage, version=int(tracker.version)) if tracker is not None else None
        )
        if hasattr(port, 'diet_policy_summary'):
            out['diet_policy'] = port.diet_policy_summary()
        out['teaching_expectations'] = list(getattr(port, 'teaching_expectations', ()) or ())[-4:]

    if engine is not None:
        try:
            from scripts.ib_local import gaze_pointer as _gp
            out['gaze'] = _gp.diagnostics(engine)
        except Exception:
            pass
        active = getattr(engine, '_active_concern', None)
        if isinstance(active, dict):
            out['active_concern'] = dict(active)

    archive = _get_archive(engine)
    if archive is not None and getattr(archive, 'db', None) is not None:
        db = archive.db
        try:
            rows = db.execute(
                'SELECT id, version, touched, payload FROM unknown_bindings ORDER BY touched DESC LIMIT 8'
            ).fetchall()
            questions = []
            for uid, ver, touched, p_raw in rows:
                if unknown_id and str(uid) != str(unknown_id):
                    continue
                payload = json.loads(p_raw)
                prog_row = None
                try:
                    pr = db.execute('SELECT payload FROM unknown_progress WHERE unknown_id=?', (uid,)).fetchone()
                    if pr:
                        prog_row = json.loads(pr[0])
                except Exception:
                    prog_row = None
                questions.append(dict(
                    unknown_id=uid,
                    version=int(ver),
                    touched=int(touched),
                    role=payload.get('role'),
                    participant_id=payload.get('participant_id', payload.get('receiver', 'mother')),
                    verified_count=(prog_row or {}).get('verified_count', 0),
                    realized_use_sum=(prog_row or {}).get('realized_use_sum', 0.0),
                    admitted_count=(prog_row or {}).get('admitted_count', 0),
                    rejected_count=(prog_row or {}).get('rejected_count', 0),
                    usefulness_ema=(prog_row or {}).get('usefulness_ema', 0.0),
                    contradiction_pressure=(prog_row or {}).get('contradiction_pressure', 0.0),
                ))
            out['questions'] = questions
        except Exception as exc:
            out['questions_error'] = f'{type(exc).__name__}: {exc}'
    return out


def read_code_slice(
    rel_path: str,
    *,
    start_line: int = 1,
    end_line: int = 80,
) -> dict:
    """Strictly read-only whitelisted codebase slice lookup (<= 100 lines)."""
    raw = str(rel_path or '').strip().replace('\\', '/')
    if not raw or '\x00' in raw or raw.startswith('/') or '..' in raw.split('/'):
        return dict(ok=False, error='invalid relative path')
    if Path(raw).is_absolute() or (len(raw) >= 2 and raw[1] == ':'):
        return dict(ok=False, error='absolute paths are forbidden')
    if '.env' in raw.lower():
        return dict(ok=False, error='secret files are forbidden')
    if not any(raw == p or raw.startswith(p) for p in _ALLOWED_CODE_PREFIXES):
        return dict(ok=False, error=f'path outside whitelist: {raw}')

    target = (_REPO_ROOT / raw).resolve()
    try:
        target.relative_to(_REPO_ROOT.resolve())
    except ValueError:
        return dict(ok=False, error='path escapes repository root')
    if not target.is_file():
        return dict(ok=False, error=f'file not found: {raw}')

    s_line = max(1, int(start_line or 1))
    e_line = max(s_line, min(s_line + _MAX_CODE_LINES - 1, int(end_line or (s_line + 79))))
    lines = target.read_text(encoding='utf-8', errors='replace').splitlines()
    total = len(lines)
    if s_line > total:
        return dict(ok=True, rel_path=raw, start_line=s_line, end_line=total, total_lines=total, text='')
    sliced = lines[s_line - 1:e_line]
    numbered = [f'{s_line + i}: {ln}' for i, ln in enumerate(sliced)]
    return dict(
        ok=True,
        rel_path=raw,
        start_line=s_line,
        end_line=min(e_line, total),
        total_lines=total,
        text='\n'.join(numbered),
    )


def write_diagnostic_report(
    work_dir: str | Path | None,
    *,
    title: str,
    summary: str,
    findings: list[str] | str = '',
) -> dict:
    """Write a bounded Markdown diagnostic report inside `<work_dir>/mother_diagnostics/`."""
    if work_dir is None:
        return dict(ok=False, error='work_dir not configured')
    base_dir = (Path(work_dir) / 'mother_diagnostics').resolve()
    base_dir.mkdir(parents=True, exist_ok=True)
    raw_title = str(title or 'diagnostic').strip()
    slug = re.sub(r'[^a-zA-Z0-9_\u4e00-\u9fff-]+', '_', raw_title)[:48].strip('_') or 'diagnostic'
    ts = time.strftime('%Y%m%d_%H%M%S')
    out_path = (base_dir / f'{ts}_{slug}.md').resolve()
    try:
        out_path.relative_to(base_dir)
    except ValueError:
        return dict(ok=False, error='invalid report filename')

    if isinstance(findings, list):
        findings_md = '\n'.join(f'- {str(item).strip()}' for item in findings if str(item).strip())
    else:
        findings_md = str(findings or '').strip()
    body = (
        f'# {raw_title}\n\n'
        f'- 时间：{time.strftime("%Y-%m-%d %H:%M:%S")}\n\n'
        f'## 摘要\n\n{str(summary or "").strip()}\n\n'
        f'## 具体发现\n\n{findings_md}\n'
    )
    out_path.write_text(body, encoding='utf-8')
    return dict(ok=True, path=str(out_path), bytes=len(body.encode('utf-8')))


def adjust_umwelt_policy(
    port,
    *,
    english_weight: float | None = None,
    chinese_weight: float | None = None,
    dialogue_weight: float | None = None,
    mirror_ratio: float | None = None,
    presence_action: str | None = None,
    solo_minutes: float | None = None,
    farewell_message: str | None = None,
    topic_hint: str | None = None,
    expected_outcome: str = '',
    cycle: int = 0,
    elapsed_seconds: float = 0.0,
) -> dict:
    """Adjust Mother's Umwelt policy (simplex diet, mirror ratio, temporary leave/return)."""
    if port is None:
        return dict(ok=False, error='port not available')

    changes: dict[str, Any] = {}

    # 1) Multi-source diet weights (simplex-normalized; individual tracks may be 0.0 when sum > 0).
    if english_weight is not None or chinese_weight is not None or dialogue_weight is not None:
        cur = port.diet_policy_summary() if hasattr(port, 'diet_policy_summary') else dict(
            english_weight=0.5, chinese_weight=0.5, dialogue_weight=0.0,
        )
        ew = float(cur['english_weight'] if english_weight is None else english_weight)
        cw = float(cur['chinese_weight'] if chinese_weight is None else chinese_weight)
        dw = float(cur['dialogue_weight'] if dialogue_weight is None else dialogue_weight)
        if not all(math.isfinite(w) and w >= 0.0 for w in (ew, cw, dw)):
            return dict(ok=False, error='diet weights must be finite and >= 0.0')
        total = ew + cw + dw
        if total <= 0.0:
            return dict(ok=False, error='sum of diet weights must be > 0.0')
        e_norm, c_norm, d_norm = ew / total, cw / total, dw / total
        port._diet_weights = dict(english=e_norm, chinese=c_norm, dialogue=d_norm)
        if getattr(port, 'dialogue_demo', None) is not None:
            port.dialogue_demo_ratio = float(d_norm)
        reading_sum = e_norm + c_norm
        if getattr(port, 'sidecar', None) is not None:
            port.sidecar_mix_ratio = float(c_norm / reading_sum) if reading_sum > 0.0 else 0.0
        changes['diet'] = dict(
            english_weight=round(e_norm, 4),
            chinese_weight=round(c_norm, 4),
            dialogue_weight=round(d_norm, 4),
        )

    # 2) Mirror ratio [0.0, 1.0].
    if mirror_ratio is not None:
        mr = float(mirror_ratio)
        if not math.isfinite(mr):
            return dict(ok=False, error='mirror_ratio must be finite')
        mr = max(0.0, min(1.0, mr))
        port.mirror_ratio = mr
        changes['mirror_ratio'] = round(mr, 4)

    # 3) Mother presence adjustment (never forces solo reading on MengLi).
    if presence_action is not None:
        act = str(presence_action).strip().lower()
        if act not in ('stay', 'step_away', 'return'):
            return dict(ok=False, error=f'unknown presence_action: {presence_action}')
        if act == 'step_away':
            port.leave_scene('mother')
            if solo_minutes is not None:
                mins = max(1.0, min(120.0, float(solo_minutes)))
                port.mother_return_at_elapsed = float(elapsed_seconds) + 60.0 * mins
                changes['solo_minutes'] = mins
            if farewell_message:
                note = f'[妈妈暂时离开] {str(farewell_message).strip()[:120]}'
                port._pending_tool_notes.append(note)
                del port._pending_tool_notes[:-3]
            changes['presence_action'] = 'step_away'
        elif act == 'return':
            if getattr(port, 'caregiver', None) is not None:
                port.join_mother()
            port.mother_return_at_elapsed = None
            if farewell_message:
                note = f'[妈妈回来了] {str(farewell_message).strip()[:120]}'
                port._pending_tool_notes.append(note)
                del port._pending_tool_notes[:-3]
            changes['presence_action'] = 'return'
        else:
            changes['presence_action'] = 'stay'

    # 4) Soft topic focus note for next turns.
    if topic_hint is not None and str(topic_hint).strip():
        hint = str(topic_hint).strip()[:120]
        port._pending_tool_notes.append(f'[本阶段关注] {hint}')
        del port._pending_tool_notes[:-3]
        changes['topic_hint'] = hint

    exp_text = str(expected_outcome or '').strip()[:240]
    if changes:
        mg = [float(x) for x in getattr(port, 'recent_metal_g', ()) if isinstance(x, (int, float)) and math.isfinite(x)]
        baseline_g = (sum(mg[-8:]) / len(mg[-8:])) if mg else None
        exp_list = getattr(port, 'teaching_expectations', None)
        if not isinstance(exp_list, list):
            exp_list = []
            port.teaching_expectations = exp_list
        exp_list.append(dict(
            cycle=int(cycle),
            mother_turns=int(getattr(port, 'mother_turns', 0)),
            changes=changes,
            expected_outcome=exp_text or '观察后续ΔG与表达承接变化',
            baseline_metal_g=(None if baseline_g is None else round(baseline_g, 5)),
        ))
        del exp_list[:-8]

    return dict(
        ok=True,
        changes=changes,
        expected_outcome=exp_text,
        diet_policy=(port.diet_policy_summary() if hasattr(port, 'diet_policy_summary') else None),
        mother_present=bool(getattr(port, 'mother_present', True)),
        mirror_ratio=float(getattr(port, 'mirror_ratio', 0.5)),
    )


def execute_tool(
    tool_name: str,
    arguments: dict,
    *,
    engine,
    port,
    work_dir: str | Path | None = None,
    cycle: int = 0,
    elapsed_seconds: float = 0.0,
) -> dict:
    """Dispatch one validated Mother Agent reflection tool call."""
    args = dict(arguments or {})
    if tool_name == 'query_episodes':
        return query_episodes(
            engine,
            port,
            cycles=args.get('cycles'),
            unknown_id=args.get('unknown_id'),
            episode_id=args.get('episode_id'),
            limit=args.get('limit', 8),
        )
    if tool_name == 'query_learning_trajectory':
        return query_learning_trajectory(
            engine,
            port,
            unknown_id=args.get('unknown_id'),
            last_n=args.get('last_n', 32),
        )
    if tool_name == 'read_code_slice':
        return read_code_slice(
            str(args.get('rel_path', '')),
            start_line=args.get('start_line', 1),
            end_line=args.get('end_line', 80),
        )
    if tool_name == 'write_diagnostic_report':
        return write_diagnostic_report(
            work_dir,
            title=str(args.get('title', 'diagnostic')),
            summary=str(args.get('summary', '')),
            findings=args.get('findings', ''),
        )
    if tool_name == 'adjust_umwelt_policy':
        return adjust_umwelt_policy(
            port,
            english_weight=args.get('english_weight'),
            chinese_weight=args.get('chinese_weight'),
            dialogue_weight=args.get('dialogue_weight'),
            mirror_ratio=args.get('mirror_ratio'),
            presence_action=args.get('presence_action'),
            solo_minutes=args.get('solo_minutes'),
            farewell_message=args.get('farewell_message'),
            topic_hint=args.get('topic_hint'),
            expected_outcome=str(args.get('expected_outcome', '')),
            cycle=cycle,
            elapsed_seconds=elapsed_seconds,
        )
    return dict(ok=False, error=f'unknown tool: {tool_name}')


def run_reflection_tool_loop(
    reflect_fn: Callable[..., dict],
    dossier: str,
    *,
    engine,
    port,
    work_dir: str | Path | None = None,
    cycle: int = 0,
    elapsed_seconds: float = 0.0,
    max_rounds: int = 4,
) -> dict:
    """Run up to ``max_rounds`` read-only reflection tool turns before final reflection JSON."""
    extra_messages: list[dict] = []
    tool_audit: list[dict] = []
    last_res: dict = {}

    for _round in range(max(1, int(max_rounds)) + 1):
        try:
            if extra_messages:
                last_res = reflect_fn(dossier, extra_messages=extra_messages)
            else:
                last_res = reflect_fn(dossier)
        except TypeError:
            # Backward-compatible fallback for minimal test stubs whose `reflect(dossier)`
            # does not accept `extra_messages`.
            if not extra_messages:
                last_res = reflect_fn(dossier)
            break
        raw = str(last_res.get('raw', '') or '')
        parsed_call = parse_tool_call(raw)
        if parsed_call is None:
            break
        if len(tool_audit) >= int(max_rounds):
            extra_messages.append(dict(role='assistant', content=raw[:2000]))
            extra_messages.append(dict(
                role='user',
                content='工具调用次数已达上限，请立即输出最终复盘JSON（包含mengli_model、progress_note、update_plan、new_care_plan）。',
            ))
            try:
                last_res = reflect_fn(dossier, extra_messages=extra_messages)
            except TypeError:
                pass
            break
        tool_name, tool_args = parsed_call
        result = execute_tool(
            tool_name,
            tool_args,
            engine=engine,
            port=port,
            work_dir=work_dir,
            cycle=cycle,
            elapsed_seconds=elapsed_seconds,
        )
        tool_audit.append(dict(tool=tool_name, arguments=tool_args, ok=bool(result.get('ok', True)), result=result))
        extra_messages.append(dict(role='assistant', content=raw[:2000]))
        serialized = json.dumps(result, ensure_ascii=False, default=str)
        if len(serialized) > 3200:
            serialized = serialized[:3190] + '...'
        extra_messages.append(dict(role='user', content=f'[工具结果:{tool_name}] {serialized}'))

    return dict(
        raw=str(last_res.get('raw', '') or ''),
        telemetry=last_res.get('telemetry'),
        usage_totals=last_res.get('usage_totals'),
        tool_calls=tool_audit,
    )
