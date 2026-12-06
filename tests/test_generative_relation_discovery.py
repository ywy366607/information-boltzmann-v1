import math
import sqlite3
from types import SimpleNamespace

import torch
from torch import nn

from scripts.ib_local.causal_archive import CausalArchive
from scripts.ib_local.causal_relation_program import Port, RelationBank, RelationState, mechanism
from scripts.ib_local.relation_discovery import (
    ensure_tables,
    even_tangent_features,
    observe_consequence,
    predict_discovered,
    propose_and_validate,
    propose_unknown_binding,
)
from scripts.ib_local.revision_rules import Revision


class _DummyMemory(nn.Module):
    def __init__(self, cap=16, width=32):
        super().__init__()
        self.capacity = cap
        self.clock = 10
        self.register_buffer('source', torch.zeros(cap, width))
        self.register_buffer('action', torch.zeros(cap, width))
        self.register_buffer('mother_next', torch.zeros(cap, width))
        self.register_buffer('internal_next', torch.zeros(cap, width))
        self.register_buffer('occupied', torch.zeros(cap, dtype=torch.bool))
        self.register_buffer('count', torch.zeros(cap, dtype=torch.long))
        self.register_buffer('last_write', torch.zeros(cap, dtype=torch.long))
        self.register_buffer('birth', torch.zeros(cap, dtype=torch.long))
        self.register_buffer('read_credit_version', torch.zeros(cap, dtype=torch.long))
        self.register_buffer('mother_valid', torch.zeros(cap, dtype=torch.bool))
        self.register_buffer('mother_stamp', torch.zeros(cap, dtype=torch.long))
        self.register_buffer('internal_valid', torch.zeros(cap, dtype=torch.bool))
        self.register_buffer('internal_stamp', torch.zeros(cap, dtype=torch.long))


def _dummy_engine(tmp_path, *, d_lat=16, width=16):
    torch.manual_seed(11)
    encoder = nn.Linear(width, d_lat, bias=False)
    with torch.no_grad():
        encoder.weight.copy_(torch.eye(d_lat, width))
    lp = nn.Sequential(nn.Linear(2 * d_lat, d_lat, bias=False), nn.SiLU(), nn.Linear(d_lat, d_lat, bias=False))
    with torch.no_grad():
        lp[0].weight.zero_()
        lp[0].weight[:, :d_lat].copy_(torch.eye(d_lat))
        lp[2].weight.zero_()
    mfb = nn.Linear(d_lat, d_lat, bias=False)
    with torch.no_grad():
        mfb.weight.zero_()

    mem = _DummyMemory(cap=16, width=width)
    bank = RelationBank(width, d_lat, capacity=8, evidence_budget=8, hypotheses=4,
                        device=torch.device('cpu'), dtype=torch.float32)
    retrieval = nn.Module()
    retrieval.register_buffer('words', torch.zeros(16, 8, dtype=torch.uint8))

    model = SimpleNamespace(
        encoder=encoder,
        long_predictor=lp,
        mother_from_boundary=mfb,
        memory=mem,
        causal_relations=bank,
        retrieval=retrieval,
    )
    engine = SimpleNamespace(
        model=model,
        shared_revision_learning_schema=Revision.GENERATIVE_DISCOVERY,
    )
    # Build an in-memory/tmp CausalArchive schema matching _DummyMemory.
    archive = object.__new__(CausalArchive)
    archive.path = tmp_path / 'disc.sqlite'
    archive.engine = engine
    archive.db = sqlite3.connect(archive.path)
    archive._episode_payload_cache = {}
    archive._unknown_evidence_cache = {}
    archive._retention_cache = {}
    archive._relation_vars_cache = {}
    archive._best_relation_cache = None
    archive._hot_meta_cache = None
    archive.hot = {}
    archive.budgets = dict(episodes=256, relations=256, max_bytes=16 * 1024 * 1024)
    archive.db.executescript('''
        CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
    ''')
    ensure_tables(archive)
    model._causal_archive = archive
    engine.model = model
    return engine, archive


def test_even_tangent_discovers_symmetric_quadratic_law_and_splits_counterexample(tmp_path):
    engine, archive = _dummy_engine(tmp_path, d_lat=16, width=16)
    model = engine.model
    d = 16
    # Symmetric pairs {-x, x} where linear Cov(x, y) = 0, while y = zeta(x) magnitude along v_out.
    torch.manual_seed(3)
    v_out = torch.zeros(d)
    v_out[0] = 1.0
    episodes = []
    # Mix distinct context magnitudes and opposite signs: pure linear covariance vanishes!
    mags = [0.6, 1.4, 2.2, 3.0, 0.9, 2.6]
    eid = 1
    with torch.no_grad():
        for mag in mags:
            for sign in (-1.0, 1.0):
                s = torch.zeros(1, d)
                s[0, 1] = sign * mag
                s[0, 2] = 0.5
                zeta = even_tangent_features(model, s)[0]
                # Target scales purely with the even magnitude feature zeta (invariant to sign!).
                y = 2.4 * float(zeta.dot(zeta)) * v_out[None, :] + 2.2 * zeta[1] * v_out[None, :]
                episodes.append(dict(
                    episode_id=eid,
                    source=s[0].numpy(),
                    action=s[0].numpy(),
                    mother_next=y[0].numpy(),
                ))
                eid += 1

    rec = propose_and_validate(engine, episodes, ridge=0.1)
    assert rec is not None
    assert rec['id'] == 'disc_rel:1'
    assert 'even_tangent' in rec['supported_roles']
    assert rec['val_log_score_gain'] > rec['mdl_threshold']
    assert rec['val_mse_after'] < rec['val_mse_before'] * 0.5

    # mechanism() picks up the discovered relation automatically under schema=24.
    st = RelationState(
        identity=1, generation=1, version=1, index=0,
        slots=torch.zeros(8, dtype=torch.long), stamps=torch.zeros(8, dtype=torch.long),
        valid=torch.zeros(8, dtype=torch.bool),
    )
    q_s = torch.zeros(1, d)
    q_s[0, 1] = -2.0
    q_s[0, 2] = 0.5
    dist = mechanism(model, st, q_s, q_s, kind=Port.MOTHER)
    assert float(dist['base'][0, 0]) > 0.5

    # Unknown binding proposal emits a targeted candidate on this discovered relation.
    prop = propose_unknown_binding(engine, q_s, 'episode:1')
    assert prop is not None and prop['discovered_relation_id'] == 'disc_rel:1'

    # Now inject an explicit semantic reversal (e.g. negation / role swap) at a distinguishable condition coordinate.
    q_neg = q_s.clone()
    q_neg[0, 3] = 2.5
    pred_before = predict_discovered(model, archive, q_neg, q_neg)
    assert float(pred_before[0, 0]) > 0.5
    y_reversed = -2.0 * pred_before
    splits = observe_consequence(engine, q_neg, q_neg, y_reversed)
    assert len(splits) == 1 and splits[0]['event'] == 'counterexample_split'

    # Counterexample is now locally excluded while original positive context remains active.
    pred_neg_after = predict_discovered(model, archive, q_neg, q_neg)
    pred_pos_after = predict_discovered(model, archive, q_s, q_s)
    assert float(pred_neg_after.norm()) == 0.0
    assert float(pred_pos_after[0, 0]) > 0.5
    archive.close()


def test_residual_deflation_and_parent_composition_reduces_cost(tmp_path):
    engine, archive = _dummy_engine(tmp_path, d_lat=16, width=16)
    model = engine.model
    d = 16
    # Step 1: discover F1 mapping condition dimension 1 -> output dimension 0 (rank 1).
    episodes_1 = []
    with torch.no_grad():
        for k, val in enumerate((-2.2, -1.3, 0.5, 1.5, -0.7, 2.0, -1.7, 1.1, -1.4, 2.4), start=1):
            s = torch.zeros(1, d)
            s[0, 1] = val
            s[0, 2] = 1.0
            a = s.clone()
            y = torch.zeros(1, d)
            y[0, 0] = 2.2 * (val / math.sqrt(val * val + 1.0))
            episodes_1.append(dict(episode_id=k, source=s[0].numpy(), action=a[0].numpy(), mother_next=y[0].numpy()))
    rel1 = propose_and_validate(engine, episodes_1, ridge=0.1)
    assert rel1 is not None and rel1['id'] == 'disc_rel:1'

    # Step 2: new family where outcome = F1(s, a) + F2(composed_parent(F1), action) along orthogonal dim 4.
    episodes_2 = []
    with torch.no_grad():
        pairs = [(-1.8, 0.8), (-0.9, -0.7), (0.6, 0.9), (1.4, -0.8), (-1.2, 1.1), (2.0, -1.0),
                 (-2.1, -0.6), (1.1, 0.7), (-0.5, 1.0), (1.7, -0.9)]
        for k, (val, act_delta) in enumerate(pairs, start=20):
            s = torch.zeros(1, d)
            s[0, 1] = val
            s[0, 2] = 1.0
            a = s.clone()
            a[0, 5] += act_delta
            f1 = predict_discovered(model, archive, s, a)[0]
            # Composed consequence depends jointly on F1 output coordinate and action.
            y = f1.clone()
            y[4] = 1.4 * float(f1[0]) + 1.6 * (act_delta / math.sqrt(1.0 + act_delta * act_delta))
            episodes_2.append(dict(episode_id=k, source=s[0].numpy(), action=a[0].numpy(), mother_next=y.numpy()))

    rel2 = propose_and_validate(engine, episodes_2, ridge=0.1)
    assert rel2 is not None and rel2['id'] == 'disc_rel:2'
    assert 'composed_parents' in rel2['supported_roles'] or 'action' in rel2['supported_roles']
    assert rel2['val_mse_after'] < rel2['val_mse_before']
    archive.close()


def test_negative_post_gain_revokes_without_reversals(tmp_path):
    engine, archive = _dummy_engine(tmp_path, d_lat=16, width=16)
    model = engine.model
    d = 16
    episodes = []
    with torch.no_grad():
        for eid, mag in enumerate((0.6, 1.0, 1.4, 1.8, 2.2, 2.6, 0.8, 1.2, 1.6, 2.0), start=1):
            for sign in (-1.0, 1.0):
                s = torch.zeros(1, d)
                s[0, 1] = sign * mag
                s[0, 2] = 0.5
                zeta = even_tangent_features(model, s)[0]
                y = torch.zeros(1, d)
                y[0, 0] = 2.0 * float(zeta.dot(zeta))
                episodes.append(dict(
                    episode_id=len(episodes) + 1,
                    source=s[0].numpy(),
                    action=s[0].numpy(),
                    mother_next=y[0].numpy(),
                ))
    rec = propose_and_validate(engine, episodes, ridge=0.1)
    assert rec is not None and rec['id'] == 'disc_rel:1'

    q_s = torch.zeros(1, d)
    q_s[0, 1] = 1.4
    q_s[0, 2] = 0.5
    pred = predict_discovered(model, archive, q_s, q_s)
    assert float(pred.norm()) > 0.1
    # Outcome is slightly below 0.5 * pred: proj > 0 (no reversal split), while mse increases slightly.
    y_weak = 0.48 * pred
    all_events = []
    for _ in range(4):
        evs = observe_consequence(engine, q_s, q_s, y_weak)
        all_events.extend(evs)
    assert any(
        ev['event'] == 'deferred_negative_post_gain'
        and ev['status'] == 'deferred'
        and ev['support_state'] == 'supported'
        for ev in all_events
    )
    row = archive.db.execute("SELECT status FROM discovered_relations WHERE id=?", ('disc_rel:1',)).fetchone()
    assert row is not None and row[0] == 'deferred'
    vrow = archive.db.execute(
        "SELECT lifecycle_json FROM lifecore_object_versions WHERE obj_id=? AND is_head=1",
        ('disc_rel:1',),
    ).fetchone()
    assert vrow is not None
    import json as _json
    lc_data = _json.loads(vrow[0])
    assert lc_data['support_state'] == 'supported'
    assert lc_data['call_worth'] == 'deferred_uneconomical'
    assert float(predict_discovered(model, archive, q_s, q_s).norm()) == 0.0
    archive.close()


def test_parent_modulated_second_order_composition_and_revocation_gating(tmp_path):
    engine, archive = _dummy_engine(tmp_path, d_lat=16, width=16)
    model = engine.model
    d = 16
    # Step 1: discover first-order law disc_rel:1 (s[1] -> output[0]).
    episodes_1 = []
    with torch.no_grad():
        for k, val in enumerate((-2.2, -1.4, -0.7, 0.5, 1.1, 1.6, 2.1, -1.8, 0.9, -1.1), start=1):
            s = torch.zeros(1, d)
            s[0, 1] = val
            s[0, 2] = 1.0
            y = torch.zeros(1, d)
            y[0, 0] = 2.4 * math.tanh(val)
            episodes_1.append(dict(episode_id=k, source=s[0].numpy(), action=s[0].numpy(), mother_next=y[0].numpy()))
    rel1 = propose_and_validate(engine, episodes_1, ridge=0.05)
    assert rel1 is not None and rel1['id'] == 'disc_rel:1'

    # Step 2: pure 2nd-order law depending on tanh(disc_rel:1(s)) * (a - s) with zero marginal linear or action-only signal.
    episodes_2 = []
    with torch.no_grad():
        pairs = [
            (-1.8, 0.9), (-1.2, -0.9), (1.7, 0.8), (1.3, -0.8), (-2.0, 1.1),
            (2.1, -1.1), (-0.8, -0.7), (0.9, 0.7), (-1.5, 1.0), (1.5, -1.0),
            (-1.0, 1.2), (1.0, -1.2),
        ]
        for k, (val, act_delta) in enumerate(pairs, start=30):
            s = torch.zeros(1, d)
            s[0, 1] = val
            s[0, 2] = 1.0
            a = s.clone()
            a[0, 5] += act_delta
            f1 = predict_discovered(model, archive, s, a)[0]
            g_mod = float(torch.tanh(f1[0])) * act_delta
            y = f1.clone()
            y[6] = 2.5 * (g_mod / math.sqrt(g_mod * g_mod + 1e-4))
            episodes_2.append(dict(episode_id=k, source=s[0].numpy(), action=a[0].numpy(), mother_next=y.numpy()))

    rel2 = propose_and_validate(engine, episodes_2, ridge=0.05)
    assert rel2 is not None and rel2['id'] == 'disc_rel:2'
    assert rel2['parent_ids'] == ['disc_rel:1']
    assert 'parent_modulation' in rel2['supported_roles']
    assert 'composed_parents' in rel2['supported_roles']
    assert rel2['val_mse_after'] < rel2['val_mse_before'] * 0.5

    q_s = torch.zeros(1, d)
    q_s[0, 1] = 1.6
    q_s[0, 2] = 1.0
    q_a = q_s.clone()
    q_a[0, 5] += 0.9
    pred_active = predict_discovered(model, archive, q_s, q_a)
    assert abs(float(pred_active[0, 6])) > 0.5

    # Revoking disc_rel:1 must automatically gate off child relation disc_rel:2.
    from scripts.ib_local.relation_discovery import _load_records, _save_record
    r1 = [r for r in _load_records(archive, active_only=False) if r['id'] == 'disc_rel:1'][0]
    r1['status'] = 'revoked'
    _save_record(archive, r1)
    assert float(predict_discovered(model, archive, q_s, q_a).norm()) == 0.0
    archive.close()
