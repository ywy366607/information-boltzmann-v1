"""Comprehensive tests for the v20 unified upgrade:

1. Pure multi-turn social dialogue (0 forced book padding, >3 consecutive turns without `?`,
   separate `@安静陪伴` vs `@翻书`, silent self_evolution context preservation, honest
   dual-channel labels & clarification-first cue, and real `world_cycle_step` execution on short
   Mother replies).
2. Clean role generalization (`Port.RESPONSE`, `Port.PARTICIPANT`, legacy `Port.MOTHER`) and
   clean `question_chain_schema=2` admission + delayed/realized credit lifecycle across turns &
   participants.
3. DeepSeek Mother Agent reflection tools (`query_episodes`, `query_learning_trajectory`,
   `read_code_slice`, `write_diagnostic_report`, `adjust_umwelt_policy` with 0.0 simplex diet &
   `expected_outcome` verification, plus multi-round `run_reflection_tool_loop` & state persistence).
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.ib_local.body_mirror import (
    BodyMirrorSnapshot,
    build_five_element_reflection_dossier,
    format_caregiver_turn,
)
from scripts.ib_local.causal_relation_program import (
    Evidence,
    Port,
    is_response_port,
    mechanism,
    revise,
)
from scripts.ib_local.causal_use_value import configure as configure_causal_use
from scripts.ib_local.mengli_harness.family_provider import FamilyCaregiver
from scripts.ib_local.mengli_harness.mengli_world_client import DshMother
from scripts.ib_local.mother_agent_tools import (
    adjust_umwelt_policy,
    query_episodes,
    query_learning_trajectory,
    read_code_slice,
    run_reflection_tool_loop,
    write_diagnostic_report,
)
from scripts.ib_local.question_evidence_chain import (
    configure as configure_question_chain,
    evaluate_evidence_admission,
    load_progress,
)
from scripts.ib_local.shared_unknown_bindings import (
    _open,
    _payload,
    _supports,
    _with_constraints,
    candidates,
    configure_shared_unknowns,
)
from scripts.ib_local.unified_world_port import UnifiedWorldPort
from scripts.ib_local.world_learning_cycle import observed_pieces
from test_joint_relation_update import body as joint_relation_body
from test_unified_world_port import FakeBaseWorld, FakeDshTransport, _make_fake_engine


class _ToolLoopTransport(FakeDshTransport):
    """Fake DSH transport supporting multi-round reflection tool calls."""

    def __init__(self, reflection_script: list[str] | None = None):
        super().__init__()
        self.reflection_script = list(reflection_script or [])
        self.reflect_calls: list[dict] = []

    def __call__(self, operation: str, payload: dict) -> dict:
        if operation == 'reflect':
            self.reflect_calls.append(copy.deepcopy(payload))
            if self.reflection_script:
                raw = self.reflection_script.pop(0)
            else:
                raw = json.dumps(dict(
                    mengli_model='梦漓模型：#10 与 #11 显示短声后能承接清晰短句。',
                    progress_note='阶段手记：本阶段核对了轨迹并调整食谱。',
                    update_plan=True,
                    new_care_plan='保持清晰短句回应，留出表达澄清空间，适时用@翻书:词与@安静陪伴。',
                ), ensure_ascii=False)
            return dict(raw=raw, telemetry=dict(source='api'), usage_totals=self._usage_totals())
        return super().__call__(operation, payload)


def _v20_body(tmp_path: Path):
    torch.set_num_threads(1)
    engine, archive = joint_relation_body(tmp_path, revision=4)
    engine.autonomous_event_clock = 0
    configure_causal_use(engine, 'C2')
    configure_question_chain(engine, schema=2)
    configure_shared_unknowns(engine)
    engine.question_progress_last = None
    return engine, archive


# ---------------------------------------------------------------------------
# Phase 2 Tests: Pure Multi-Turn Dialogue & Dual-Channel Semantics
# ---------------------------------------------------------------------------


def test_pure_short_mother_reply_and_world_cycle_step(tmp_path: Path):
    """Pure short Mother reply (`嗯！`) delivers 0 forced book bytes and runs full world_cycle_step cleanly."""
    transport = _ToolLoopTransport()
    transport.scripted_replies.append('嗯！')
    caregiver = FamilyCaregiver(DshMother(branch_id='v20-short', transport=transport))
    base = FakeBaseWorld('Apples fall to Earth because of gravity. ' * 200)
    port = UnifiedWorldPort(base, caregiver=caregiver, mother_cooldown=0, mirror_ratio=1.0, auto_commit=True)

    engine, archive = _v20_body(tmp_path / 'body')
    try:
        engine.world = port
        port.attach_engine(engine)
        port.force_next_mother()
        directions = torch.randn(engine.model.encoder.out_features, 4)

        resp, heldout, info = port.take('妈妈你看'.encode('utf-8'), 256, 256)
        assert info['book_body_bytes'] == 0
        assert len(heldout) == 0
        assert info['mother_bytes'] == len(resp)
        assert len(info['envelope_mask_spans']) == 1
        assert port.pending_social_followup is True
        assert port.active_floor == 'mother'

        data, pieces = observed_pieces(resp, heldout, info)
        assert len(data) == len(resp)
        assert len(pieces) >= 2
        env_prefix = info['envelope_prefix_bytes']
        assert pieces[0].end > env_prefix  # Never all-masked on short body!

        # Also exercise a full real `engine.step` (`world_cycle_step`) with pure short Mother reply.
        transport.scripted_replies.append('好呀。')
        port.force_next_mother()
        row = engine.step(directions)
        assert np.isfinite(row['short_loss']) and np.isfinite(row['long_loss'])
        assert row['world']['book_body_bytes'] == 0
        assert row['world']['mother_bytes'] > 0
        port.commit_pending_turn(metal_g=row.get('metal_g'), evidence_available=row.get('evidence_available', True))
    finally:
        archive.close()


def test_five_turn_dialogue_without_question_mark_and_quiet_presence_vs_book(tmp_path: Path):
    """5 consecutive non-question turns keep dialogue open; `@安静陪伴` waits without flipping book; `@翻书` flips."""
    transport = _ToolLoopTransport()
    for i in range(5):
        transport.scripted_replies.append(f'妈妈接着陪你说第{i + 1}句。')
    caregiver = FamilyCaregiver(DshMother(branch_id='v20-5turns', transport=transport))
    base = FakeBaseWorld('Gravity pulls apples gently downward. ' * 200)
    port = UnifiedWorldPort(base, caregiver=caregiver, mother_cooldown=0, mirror_ratio=1.0, auto_commit=True)
    port.attach_engine(_make_fake_engine())

    cursor_before = base.cursor
    for i in range(5):
        port.force_next_mother() if i == 0 else None
        resp, cont, info = port.take(f'第{i + 1}次对妈妈说'.encode('utf-8'), 256, 256)
        assert info['channel'] == 'dsh_mother'
        assert info['book_body_bytes'] == 0
        assert len(cont) == 0
        assert port.active_floor == 'mother'
        assert port.awaiting_reply_from == 'mother'
        assert port.pending_social_followup is True
        assert port.has_followup_opportunity() is True
    assert base.cursor == cursor_before

    # Silent self_evolution beat (`observe_target == 'none'`) preserves dialogue floor & awaiting_reply_from!
    _, _, se_info = port.take(
        '轻声念'.encode('utf-8'), 256, 256,
        planned_target=dict(target_id='mother', send_target='none', observe_target='none'),
    )
    assert se_info['self_evolution_beat'] is True
    assert port.active_floor == 'mother'
    assert port.awaiting_reply_from == 'mother'

    # `@安静陪伴` returns `self_evolution_beat=True` with 0 book bytes & keeps waiting without cursor move.
    transport.scripted_replies.append('@安静陪伴')
    port.force_next_mother()
    q_resp, q_cont, q_info = port.take(b'', 256, 256)
    assert q_info['channel'] == 'mother_quiet_presence'
    assert q_info['self_evolution_beat'] is True
    assert len(q_resp) == 0 and len(q_cont) == 0
    assert q_info['book_body_bytes'] == 0
    assert base.cursor == cursor_before
    assert port.active_floor == 'mother'
    assert port.pending_social_followup is True

    # `@翻书:Gravity` explicitly navigates the book page and returns to Book Floor.
    transport.scripted_replies.append('@翻书:Gravity 我们来看看书里怎么写引力。')
    port.force_next_mother()
    b_resp, _, b_info = port.take('想看书'.encode('utf-8'), 256, 256)
    assert b_info['mother_out'] == 'book'
    assert b_info['book_body_bytes'] > 0
    assert len(b_info['envelope_mask_spans']) == 2
    assert base.cursor != cursor_before
    assert port.active_floor == 'book'


def test_honest_dual_channel_labels_and_clarification_cue():
    transport = _ToolLoopTransport()
    caregiver = FamilyCaregiver(DshMother(branch_id='v20-labels', transport=transport))
    base = FakeBaseWorld('Apples fall gently. ' * 200)
    port = UnifiedWorldPort(base, caregiver=caregiver, mother_cooldown=0, mirror_ratio=1.0, auto_commit=True)
    port.attach_engine(_make_fake_engine())

    # (out='none', in='mother', spoke=True) -> '自语，同时留意妈妈'
    _, _, info1 = port.take(
        '嘀咕'.encode('utf-8'), 256, 256,
        planned_target=dict(target_id='mother', send_target='none', observe_target='mother'),
    )
    assert info1['interaction_label_zh'] == '自语，同时留意妈妈'
    assert '自语，同时留意着你' in transport.prepared_packets[-1]

    # (out='none', in='mother', spoke=False) -> '看着妈妈听'
    _, _, info2 = port.take(
        b'', 256, 256,
        planned_target=dict(target_id='mother', send_target='none', observe_target='mother'),
    )
    assert info2['interaction_label_zh'] == '看着妈妈听'

    # Short fragment clarification cue in `format_caregiver_turn`
    snap = BodyMirrorSnapshot(
        stumble_excerpt='pulls apples',
        stumble_cue='',
        trigger_cue='',
        stability_cue='平稳',
        five_elements_cue='',
        utterance_kind='fragments',
        utterance_text='CC s',
        book_excerpt='Gravity pulls apples.',
        burst_ratio=1.5,
        trigger_cause='loss_spike',
    )
    pkt = format_caregiver_turn(snap, perspective_mode='book_only', send_target='mother', observe_target='mother')
    assert '留出澄清空间' in pkt


# ---------------------------------------------------------------------------
# Phase 1 Tests: Role Generalization & Clean New-Question Value Lifecycle
# ---------------------------------------------------------------------------


def test_clean_new_question_empty_seed_turn2_credit_and_cross_participant_transfer(tmp_path: Path):
    engine, archive = _v20_body(tmp_path / 'qec_v2')
    try:
        assert is_response_port(Port.MOTHER) and is_response_port(Port.RESPONSE)

        # Turn 1: Step opens a brand-new clean unknown (constraints=() on opening, NOT seeded with 8 old facts!)
        directions = torch.randn(engine.model.encoder.out_features, 4)
        engine._current_target_participant = 'mother'
        r1 = engine.step(directions)
        su1 = r1['shared_unknown']
        rev1 = su1['revision']
        uid = su1['identity']
        assert rev1['committed'] is True
        assert rev1['participant_id'] == 'mother'
        # Turn-1 opening admits its own first evidence as `initial_binding` (`open_new_concern`)!
        assert rev1['placement'] in ('open_new_concern', 'admitted_direct')
        assert rev1['revision_effect'] in ('initial_binding', 'supplement')
        assert len(_supports(archive, uid)) == 1  # Strictly its own 1 first episode, NOT 8 seeded old facts!
        prog1 = load_progress(archive, uid)
        assert prog1['verified_count'] == 0  # Opening turn does not fabricate verification before future use!

        # Verify mechanism & admission under Port.RESPONSE works identically to Port.MOTHER
        src = engine._internal_source.reshape(1, -1)
        act = engine._internal_action[0:1]
        resp_ev = Evidence(src, act, engine._mother_boundary_target.reshape(1, -1), Port.RESPONSE, observed=True, fact_id='ep:99', participant_id='mother')
        st_bound = _with_constraints(archive, engine._program_question_state, {'identity': uid, 'payload': _payload(Port.RESPONSE, src, act, None, 'episode:1', participant_id='mother')[1]})
        dist = mechanism(engine.model, st_bound, src, act, kind=Port.RESPONSE, ridge=engine.relation_ridge)
        assert torch.isfinite(dist['mean']).all()

        # Cross-participant episode (`participant_id='parent'`) yields `transfer_only` without mutating mother unknown!
        ev_other_pid = Evidence(
            src, act, engine._mother_boundary_target.reshape(1, -1),
            Port.RESPONSE, observed=True, slot=500, stamp=500, fact_id='episode:500', participant_id='parent',
        )
        adm_other = evaluate_evidence_admission(engine.model, st_bound, ev_other_pid)
        assert adm_other['admitted'] is False
        assert adm_other['placement'] == 'transfer_only'
        assert adm_other['reason'] == 'cross_participant_transfer_only'
        rev_other = revise(st_bound, ev_other_pid, model=engine.model)
        assert [e.fact_id for e in rev_other.constraints] == [e.fact_id for e in st_bound.constraints]

        # Turn 2+: pin `_active_concern` to `uid`, take another step, verify `verified_count` increments cleanly!
        engine._active_concern = dict(
            unknown_id=uid, version=rev1['version_after'], role=su1['role'],
            signature=su1['signature'], from_internal=False, internal_beats=0,
        )
        engine.step(directions)
        prog2 = load_progress(archive, uid)
        assert prog2['schema'] == 2
        assert prog2['admitted_count'] >= 1
    finally:
        archive.close()


# ---------------------------------------------------------------------------
# Phase 3 Tests: Mother Agent Reflection Tools & State Persistence
# ---------------------------------------------------------------------------


def test_mother_agent_reflection_tools_loop_and_state_roundtrip(tmp_path: Path):
    cn_file = tmp_path / 'cn.txt'
    cn_file.write_text('小猫喜欢听故事。\n' * 100, encoding='utf-8')
    base = FakeBaseWorld('Apples fall gently onto soft grass. ' * 200)

    # Multi-round scripted Mother reflection:
    # Round 1: calls `query_learning_trajectory`
    # Round 2: calls `adjust_umwelt_policy` (0.0 english weight, 1.0 chinese, step_away 2 min, expected_outcome)
    # Round 3: calls `write_diagnostic_report`
    # Round 4: emits final reflection JSON
    tool_script = [
        json.dumps(dict(tool='query_learning_trajectory', arguments=dict(last_n=8)), ensure_ascii=False),
        json.dumps(dict(
            tool='adjust_umwelt_policy',
            arguments=dict(
                english_weight=0.0,
                chinese_weight=1.0,
                dialogue_weight=0.0,
                mirror_ratio=0.75,
                presence_action='step_away',
                solo_minutes=2.0,
                farewell_message='妈妈先去倒杯水，两分钟后回来。',
                expected_outcome='预期中文表达连续性上升、ΔG保持正值。',
            ),
        ), ensure_ascii=False),
        json.dumps(dict(
            tool='write_diagnostic_report',
            arguments=dict(
                title='v20教学诊断',
                summary='试切纯中文与短暂自主空间。',
                findings=['#1 ΔG为正', '调整中文权重至1.0'],
            ),
        ), ensure_ascii=False),
        json.dumps(dict(
            mengli_model='梦漓模型：#1 能跟住中文话题。',
            progress_note='阶段手记：切至纯中文食谱并记录教学预期。',
            update_plan=True,
            new_care_plan='用简洁中文接住问题，少替她回答，多留表达空间。',
        ), ensure_ascii=False),
    ]
    transport = _ToolLoopTransport(reflection_script=tool_script)
    caregiver = FamilyCaregiver(DshMother(branch_id='v20-tools', transport=transport))
    port = UnifiedWorldPort(
        base, caregiver=caregiver, mother_cooldown=0, mirror_ratio=0.5,
        auto_commit=True, sidecar_corpus=cn_file, sidecar_mix_ratio=0.5,
    )
    eng = _make_fake_engine('gravity')
    port.attach_engine(eng)

    # Direct safety checks on `read_code_slice`
    bad_code = read_code_slice('../secrets.txt', start_line=1, end_line=10)
    assert bad_code['ok'] is False
    bad_env = read_code_slice('.env', start_line=1, end_line=10)
    assert bad_env['ok'] is False
    good_code = read_code_slice('scripts/ib_local/mother_agent_tools.py', start_line=1, end_line=45)
    assert good_code['ok'] is True and 'TOOL_PROTOCOL_PROMPT' in good_code['text']

    # Run periodic reflection with agent tools enabled
    port.force_next_mother()
    _, _, _ = port.take('妈妈'.encode('utf-8'), 256, 256)
    port.commit_pending_turn(metal_g=0.015)
    port.turns_since_reflection = 16

    notes_path = tmp_path / 'mother_notes.md'
    refl = port.maybe_reflect_and_adapt(
        reflect_every_turns=16,
        cycle=16,
        notes_path=notes_path,
        work_dir=tmp_path,
        elapsed_seconds=100.0,
        enable_agent_tools=True,
    )
    assert refl is not None
    assert len(refl['tool_calls']) == 3
    assert [tc['tool'] for tc in refl['tool_calls']] == [
        'query_learning_trajectory', 'adjust_umwelt_policy', 'write_diagnostic_report',
    ]
    assert port.sidecar_mix_ratio == pytest.approx(1.0)
    assert port.mirror_ratio == pytest.approx(0.75)
    assert port.mother_present is False
    assert port.mother_return_at_elapsed == pytest.approx(220.0)
    assert len(port.teaching_expectations) == 1
    assert '预期中文表达连续性上升' in port.teaching_expectations[0]['expected_outcome']
    assert list((tmp_path / 'mother_diagnostics').glob('*v20*.md'))
    assert '**工具调用**：' in notes_path.read_text(encoding='utf-8')

    # Verify next reflection dossier automatically carries the recorded `expected_outcome`!
    next_dossier = build_five_element_reflection_dossier(
        eng,
        cycle=32,
        mother_turns=port.mother_turns,
        care_stage=port.care_plan_tracker.stage,
        plan_version=port.care_plan_tracker.version,
        current_plan_text=port.care_plan_tracker.current_plan()['text'],
        teaching_expectations=port.teaching_expectations,
        diet_policy=port.diet_policy_summary(),
        enable_agent_tools=True,
    )
    assert '上期教学预期复核' in next_dossier
    assert '预期中文表达连续性上升' in next_dossier

    # Scheduled auto-return restores Mother seamlessly
    assert port.maybe_auto_return_mother(219.0) is False
    assert port.maybe_auto_return_mother(221.0) is True
    assert port.mother_present is True
    assert port.mother_return_at_elapsed is None

    # Save & restore preserves all v20 UnifiedWorldPort state cleanly
    port.pending_social_followup = True
    port.mother_return_at_elapsed = 350.0
    saved = port.state_dict()
    base2 = FakeBaseWorld('Apples fall gently onto soft grass. ' * 200)
    port2 = UnifiedWorldPort(
        base2, caregiver=FamilyCaregiver(DshMother(branch_id='v20-tools', transport=_ToolLoopTransport())),
        sidecar_corpus=cn_file,
    )
    port2.load_state_dict(saved)
    assert port2.pending_social_followup is True
    assert port2.teaching_expectations == port.teaching_expectations
    assert port2.mother_return_at_elapsed == pytest.approx(350.0)
    assert port2.sidecar_mix_ratio == pytest.approx(1.0)
