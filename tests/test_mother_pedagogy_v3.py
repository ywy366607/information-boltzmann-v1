"""Unit tests for V3 early-childhood pedagogy Mother persona, body_mirror de-straitjacketing,
and clean policy migration without poisoned history replay.
"""
from __future__ import annotations

from types import SimpleNamespace

from scripts.ib_local.body_mirror import BodyMirrorSnapshot, format_caregiver_turn
from scripts.ib_local.mengli_harness.family_provider import FamilyCaregiver
from scripts.ib_local.mengli_harness.mengli_world_client import (
    DEFAULT_SETTINGS,
    DshMother,
    policy_prompt,
)


def test_mother_v3_prompts_encode_pedagogy_and_anti_template_rules():
    p_en = policy_prompt('umwelt_mother_v3_en')
    p_bi = policy_prompt('umwelt_mother_v3')
    for phrase in ('Variation Sets', 'Dialogic Reading', 'PEER', 'CROWD', 'Recast', 'came out whole', '@book:river'):
        assert phrase in p_en
    assert '变体组' in p_bi
    assert '最小对立' in p_bi
    assert 'came out whole' in p_bi
    assert 'Condition-Varied Recurrence' in p_en
    assert '变条件复现' in p_bi


def test_body_mirror_removes_scared_literal_and_short_en_straitjacket():
    snap = BodyMirrorSnapshot(
        stumble_excerpt='etc. A',
        stumble_cue='slowed slightly',
        trigger_cue='pause',
        stability_cue='steady',
        five_elements_cue='',
        utterance_kind='fragments',
        utterance_text='- right it we have no obile free out to even come lig rat that',
        book_excerpt='Many families lived on the land since the 1980s.',
        burst_ratio=2.17,
        trigger_cause='burst',
    )
    msg = format_caregiver_turn(snap, perspective_mode='mirror_visible', turn_number=1)
    assert '引用孩子的词请逐字核对' not in msg
    assert '本轮偏英文，请用温柔简短英文回应' not in msg
    assert '不要点评拼写或复读碎片' in msg
    assert 'Reply in clear, natural English' in msg


def test_dsh_mother_migrate_policy_v3_resets_poisoned_history_keeps_deepseek_flash():
    fresh = DshMother(branch_id='fresh-v3', policy='umwelt_mother_v3_en')
    assert fresh.settings['model'] == 'deepseek-flash'
    assert fresh.settings['temperature'] == 1.0
    assert fresh.settings['max_tokens'] == 4096

    dsh = DshMother(
        branch_id='mengli-old',
        policy='umwelt_mother_v2_en',
        settings=dict(DEFAULT_SETTINGS),
    )
    dsh.checkpoint_ref = {'session_id': 'old-ref', 'turn': 2729}
    dsh.last_pair = [['child', 'old'], ['mother', '"something" came out whole, love.']]
    dsh._ready = True
    dsh._migration = [{'input': 'x', 'raw': 'y', 'delivered': 'y', 'provenance': 'old'}]

    fam = FamilyCaregiver(dsh)
    fam.synced_plan_version = 106
    fam.migrate_policy('umwelt_mother_v3_en', reset_history=True)

    assert dsh.policy == 'umwelt_mother_v3_en'
    assert dsh.settings['model'] == 'deepseek-flash'
    assert dsh.settings['max_tokens'] == 4096
    assert dsh.settings['temperature'] == 1.0
    assert dsh.branch_id == 'mengli-old-v3'
    assert dsh.checkpoint_ref is None
    assert dsh.last_pair is None
    assert dsh._migration == []
    assert dsh._ready is False
    assert fam.synced_plan_version is None
