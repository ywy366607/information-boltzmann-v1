"""Unit tests for explicit delayed-credit evidence semantics, pre-decision baselines, and clarification cues."""
from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.ib_local.body_mirror import BodyMirrorSnapshot, format_caregiver_turn
from scripts.ib_local.language_navigation_kanli_v4c import (
    EVIDENCE_DEFINED_ZERO_IMMEDIATE,
    EVIDENCE_INTERNAL_CONSOLIDATION,
    EVIDENCE_MEASURED_EXTERNAL,
    EVIDENCE_PENDING_UNMEASURED,
    WitnessEngine,
)
from scripts.ib_local.language_navigation_kanli_v4d import FireEngine
from scripts.ib_local.world_learning_cycle import _pre_decision_baseline_context


class _DummyCritic(nn.Module):
    def __init__(self, in_dim: int = 8):
        super().__init__()
        self.net = nn.Linear(in_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _make_stub_engine(cls):
    eng = cls.__new__(cls)
    eng.device = torch.device('cpu')
    eng.mode = 'active'
    eng.baseline = -0.02
    eng.baseline_decay = 0.90
    eng.context_baselines = {}
    eng.context_baseline_schema = 1
    eng.critic_error = None
    eng.critic_count = 0
    eng.reward_memory_kind = 'observed'
    eng.value_normalization = 'none'
    eng.adv_ms = 0.01

    critic = _DummyCritic(8)
    head_param = nn.Parameter(torch.ones(2))
    body_param = nn.Parameter(torch.ones(2))
    eng.params = [head_param, body_param]
    eng.head_mask = [True, False]
    eng.model = SimpleNamespace(
        kanli=SimpleNamespace(critic=critic),
        memory=SimpleNamespace(progress=torch.zeros(4)),
    )
    eng.optimizer = torch.optim.SGD(list(critic.parameters()), lr=0.1)
    return eng


def _make_prev(evidence_kind: str | None, *, g: float = 0.0, baseline_context: str = 'mother_present') -> dict:
    d = dict(
        g=g,
        slot=None,
        actor=(torch.tensor([1.0, -0.5]), torch.tensor([0.25, 0.25])),
        inputs=torch.zeros(8, dtype=torch.float32),
        value=0.0,
        choice=1,
        settlement_kind='finite_targeted_use_v2',
        baseline_context=baseline_context,
    )
    if evidence_kind is not None:
        d['evidence_kind'] = evidence_kind
        d['evidence_available'] = evidence_kind in (EVIDENCE_MEASURED_EXTERNAL, EVIDENCE_INTERNAL_CONSOLIDATION)
    return d


class TestDelayedCreditEvidenceAndBaseline(unittest.TestCase):
    def test_pending_unmeasured_preserves_state_completely(self):
        for cls in (WitnessEngine, FireEngine):
            eng = _make_stub_engine(cls)
            eng.context_baselines['mother_present'] = -0.015
            before_w = [p.detach().clone() for p in eng.model.kanli.critic.parameters()]
            before_base = eng.baseline
            before_ctx = dict(eng.context_baselines)
            before_adv_ms = eng.adv_ms
            eng.prev = _make_prev(EVIDENCE_PENDING_UNMEASURED, g=0.0, baseline_context='mother_present')

            out = eng._settle_previous(0.05, same_kind=True)
            self.assertEqual(out['evidence_kind'], EVIDENCE_PENDING_UNMEASURED)
            self.assertFalse(out['evidence_available'])
            self.assertFalse(out['critic_updated'])
            self.assertFalse(out['actor_credit_applied'])
            self.assertIsNone(out['actor'])
            self.assertEqual(out['advantage'], 0.0)
            self.assertEqual(out['skipped_reason'], 'pending_unmeasured')
            self.assertEqual(eng.baseline, before_base)
            self.assertEqual(eng.context_baselines, before_ctx)
            self.assertEqual(eng.critic_count, 0)
            self.assertEqual(eng.adv_ms, before_adv_ms)
            for p0, p1 in zip(before_w, eng.model.kanli.critic.parameters()):
                self.assertTrue(torch.equal(p0, p1))

    def test_defined_zero_immediate_propagates_continuation_when_same_kind(self):
        eng = _make_stub_engine(WitnessEngine)
        eng.context_baselines['solo_scene'] = -0.03
        eng.prev = _make_prev(EVIDENCE_DEFINED_ZERO_IMMEDIATE, g=0.0, baseline_context='solo_scene')
        y = -0.01  # g=0 + discounted future value V_{t+1}

        out = eng._settle_previous(y, same_kind=True)
        self.assertEqual(out['evidence_kind'], EVIDENCE_DEFINED_ZERO_IMMEDIATE)
        self.assertFalse(out['evidence_available'])
        self.assertTrue(out['continuation_credit_only'])
        self.assertTrue(out['critic_updated'])
        self.assertTrue(out['actor_credit_applied'])
        self.assertIsNotNone(out['actor'])
        self.assertAlmostEqual(out['baseline_before'], -0.03, places=7)
        self.assertAlmostEqual(out['advantage'], 0.02, places=7)
        self.assertAlmostEqual(eng.context_baselines['solo_scene'], 0.9 * (-0.03) + 0.1 * (-0.01), places=7)
        self.assertEqual(eng.critic_count, 1)

    def test_defined_zero_immediate_skips_at_objective_boundary(self):
        eng = _make_stub_engine(WitnessEngine)
        eng.prev = _make_prev(EVIDENCE_DEFINED_ZERO_IMMEDIATE, g=0.0, baseline_context='mother_present')
        out = eng._settle_previous(0.0, same_kind=False)
        self.assertFalse(out['critic_updated'])
        self.assertFalse(out['actor_credit_applied'])
        self.assertIsNone(out['actor'])
        self.assertEqual(out['skipped_reason'], 'defined_zero_objective_boundary')
        self.assertEqual(eng.critic_count, 0)

    def test_measured_external_zero_and_internal_consolidation_apply_credit(self):
        for kind in (EVIDENCE_MEASURED_EXTERNAL, EVIDENCE_INTERNAL_CONSOLIDATION):
            eng = _make_stub_engine(FireEngine)
            eng.prev = _make_prev(kind, g=0.0, baseline_context='mother_present')
            out = eng._settle_previous(0.02, same_kind=True)
            self.assertEqual(out['evidence_kind'], kind)
            self.assertTrue(out['evidence_available'])
            self.assertFalse(out['continuation_credit_only'])
            self.assertTrue(out['critic_updated'])
            self.assertTrue(out['actor_credit_applied'])
            self.assertIsNotNone(out['actor'])
            self.assertAlmostEqual(out['advantage_raw'], 0.04, places=7)

    def test_legacy_prev_defaults_to_measured_external_and_global_baseline_when_schema_zero(self):
        eng = _make_stub_engine(WitnessEngine)
        eng.context_baseline_schema = 0
        eng.context_baselines['mother_present'] = 0.5  # must be ignored when schema == 0
        eng.prev = _make_prev(None, g=0.01, baseline_context='mother_present')
        out = eng._settle_previous(0.03, same_kind=True)
        self.assertEqual(out['evidence_kind'], EVIDENCE_MEASURED_EXTERNAL)
        self.assertAlmostEqual(out['baseline_before'], -0.02, places=7)
        self.assertAlmostEqual(out['advantage'], 0.05, places=7)
        self.assertEqual(eng.context_baselines['mother_present'], 0.5)

    def test_pre_decision_context_depends_only_on_roster_not_action(self):
        w_mother = SimpleNamespace(presence_roster={'book': {}, 'mother': {}}, active_floor='book')
        w_solo = SimpleNamespace(presence_roster={'book': {}}, active_floor='book')
        eng_m = SimpleNamespace(world=w_mother)
        eng_s = SimpleNamespace(world=w_solo)
        self.assertEqual(_pre_decision_baseline_context(eng_m), 'mother_present')
        self.assertEqual(_pre_decision_baseline_context(eng_s), 'solo_scene')
        # First visit to a new context seeds cleanly from engine.baseline
        eng = _make_stub_engine(WitnessEngine)
        eng.baseline = -0.025
        eng.prev = _make_prev(EVIDENCE_MEASURED_EXTERNAL, g=0.01, baseline_context='solo_scene')
        out = eng._settle_previous(-0.005, same_kind=True)
        self.assertAlmostEqual(out['baseline_before'], -0.025, places=7)
        self.assertAlmostEqual(eng.context_baselines['solo_scene'], 0.9 * (-0.025) + 0.1 * (-0.005), places=7)
        # Round-trip snapshot persistence
        snap = copy.deepcopy(dict(context_baselines=eng.context_baselines, schema=eng.context_baseline_schema, prev=eng.prev))
        self.assertEqual(snap['prev']['evidence_kind'], EVIDENCE_MEASURED_EXTERNAL)
        self.assertEqual(snap['prev']['baseline_context'], 'solo_scene')

    def test_caregiver_clarification_cues(self):
        common = dict(
            stumble_cue='',
            trigger_cue='',
            stability_cue='',
            five_elements_cue='',
            trigger_cause='',
            book_excerpt='The river runs smoothly toward the sea.',
        )
        snap_short = BodyMirrorSnapshot(
            utterance_text='ab',
            utterance_kind='fragments',
            burst_ratio=1.2,
            stumble_excerpt='smoothly toward',
            **common,
        )
        msg_book = format_caregiver_turn(snap_short, perspective_mode='book_only', trigger_kind='child_spoke')
        msg_mir = format_caregiver_turn(snap_short, perspective_mode='mirror_visible', trigger_kind='child_spoke')
        self.assertIn('留出澄清空间', msg_book)
        self.assertIn('把谈什么交还给她', msg_mir)

        snap_silent = BodyMirrorSnapshot(
            utterance_text='',
            utterance_kind='silent',
            burst_ratio=2.8,
            stumble_excerpt='smoothly toward',
            **common,
        )
        msg_sil = format_caregiver_turn(snap_silent, perspective_mode='mirror_visible', trigger_kind='mother_proactive')
        self.assertIn('把主动权留给她', msg_sil)

        snap_long = BodyMirrorSnapshot(
            utterance_text='Thank you',
            utterance_kind='coherent',
            burst_ratio=1.1,
            stumble_excerpt='',
            **common,
        )
        msg_long = format_caregiver_turn(snap_long, perspective_mode='book_only', trigger_kind='child_spoke')
        self.assertNotIn('留出澄清空间', msg_long)
        self.assertNotIn('把谈什么交还给她', msg_long)


if __name__ == '__main__':
    unittest.main()
