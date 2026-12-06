"""S04 Body Elimination & Nativization tests:
1. Per-law PastPresentField anchor isolation & bijective non-positional slot_id (-uid) + version-checked GDN read credit.
2. Zero global optimizer LR dampening from local law compression.
3. Elimination of _disc_eval_legacy/_disc_eval_masked/_disc_parents_ok & unified D_exec discovery grammar (including genuine higher-order VersionRef law combinators).
4. Continuous multi-step meta-learning L_1 -> L_2 -> L_3 -> L_4 (tighten + relax).
5. Commit-first GenerativeBank.commit rollback safety, pure rebuild_projections_from_lifecore reconstruction, and migrate_archive_to_s04.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from scripts.ib_local import alif_executive as alif
from scripts.ib_local.causal_archive import CausalArchive
from scripts.ib_local.causal_relation_program import Evidence, Port
from scripts.ib_local.generative_relations import GenerativeBank, replace_bank
from scripts.ib_local.lifecore_change import (
    CONSEQUENCE_LEARNER_ID,
    _closure_has_legacy_host_ops,
    commit_lifecore_change,
    get_lifecore_store,
    migrate_archive_to_s04,
    object_net_worth,
    rebuild_projections_from_lifecore,
)
from scripts.ib_local.lifecore_exec import (
    ClosureVal,
    EditSpec,
    LifecycleState,
    Value,
)
from scripts.ib_local.navigation_read_credit import ReadParticipation, configure_read_credit, settle_read_credit
from scripts.ib_local.past_present_coevolution import PastPresentField, refresh_workset
from scripts.ib_local.relation_discovery import (
    _load_records,
    _save_record,
    compile_discovered_record_to_dexec,
    ensure_tables,
    evaluate_relations,
    observe_consequence,
    predict_discovered,
    propose_and_validate,
)
from scripts.ib_local.revision_rules import Revision


class _S04Memory(nn.Module):
    def __init__(self, cap: int = 16, width: int = 6):
        super().__init__()
        self.capacity = cap
        self.long = cap
        self.topk = 4
        self.width = width
        self.clock = 200
        self.pending_count = 0
        self.register_buffer("source", torch.zeros(cap, width))
        self.register_buffer("action", torch.zeros(cap, width))
        self.register_buffer("successor", torch.zeros(cap, width))
        self.register_buffer("long_successor", torch.zeros(cap, width))
        self.register_buffer("mother_next", torch.zeros(cap, width))
        self.register_buffer("internal_next", torch.zeros(cap, width))
        self.register_buffer("occupied", torch.zeros(cap, dtype=torch.bool))
        self.register_buffer("count", torch.zeros(cap, dtype=torch.long))
        self.register_buffer("last_write", torch.zeros(cap, dtype=torch.long))
        self.register_buffer("birth", torch.zeros(cap, dtype=torch.long))
        self.register_buffer("last_touch", torch.zeros(cap, dtype=torch.long))
        self.register_buffer("mother_valid", torch.zeros(cap, dtype=torch.bool))
        self.register_buffer("mother_stamp", torch.zeros(cap, dtype=torch.long))
        self.register_buffer("internal_valid", torch.zeros(cap, dtype=torch.bool))
        self.register_buffer("internal_stamp", torch.zeros(cap, dtype=torch.long))
        self.register_buffer("read_credit_version", torch.ones(cap, dtype=torch.long))
        self.register_buffer("read_credit_count", torch.zeros(cap, dtype=torch.long))
        self.register_buffer("read_credit_mean", torch.zeros(cap))
        self.register_buffer("pending", torch.zeros(1, width))
        self.read_credit_enabled = False
        self._read_credit_active = False
        self._read_credit_entries = 0
        self._read_participation = []
        self.consolidation_enabled = False
        self.consolidation_rule = "off"

    def read_encoded(self, q, encoder, topk: int = 4):
        idx = torch.arange(min(int(topk), self.capacity), dtype=torch.long)
        return SimpleNamespace(slots=idx.unsqueeze(0))


def _s04_engine(tmp_path, *, d_lat: int = 6, cap: int = 16):
    torch.manual_seed(23)
    encoder = nn.Linear(d_lat, d_lat, bias=False)
    with torch.no_grad():
        encoder.weight.copy_(torch.eye(d_lat))
    lp = nn.Sequential(nn.Linear(2 * d_lat, d_lat, bias=False), nn.SiLU(), nn.Linear(d_lat, d_lat, bias=False))
    with torch.no_grad():
        lp[0].weight.zero_()
        lp[2].weight.zero_()
    mfb = nn.Linear(d_lat, d_lat, bias=False)
    with torch.no_grad():
        mfb.weight.zero_()
    mem = _S04Memory(cap=cap, width=d_lat)
    bank = GenerativeBank(d_lat, d_lat, capacity=8, evidence_budget=8, hypotheses=4, device=torch.device("cpu"), dtype=torch.float32)
    retrieval = nn.Module()
    retrieval.register_buffer("words", torch.zeros(cap, 8, dtype=torch.uint8))

    arch_dir = tmp_path / "causal"
    arch_dir.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(arch_dir / "s04.sqlite")
    db.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")

    def _meta(k, default=None):
        row = db.execute("SELECT value FROM meta WHERE key=?", (str(k),)).fetchone()
        return default if row is None else json.loads(row[0])

    def _set_meta(k, v):
        with db:
            db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (str(k), json.dumps(v)))

    arch = object.__new__(CausalArchive)
    arch.path = arch_dir / "s04.sqlite"
    arch.db = db
    arch._meta = _meta
    arch._set_meta = _set_meta
    arch._episode_payload_cache = {}
    arch._unknown_evidence_cache = {}
    arch._retention_cache = {}
    arch._relation_vars_cache = {}
    arch._best_relation_cache = None
    arch._hot_meta_cache = None
    arch.hot = {}
    arch.budgets = dict(episodes=256, relations=256, max_bytes=16 * 1024 * 1024)
    arch.sync = lambda *args, **kwargs: None

    layer0 = SimpleNamespace(state_size=d_lat)
    body = SimpleNamespace()
    model = SimpleNamespace(
        encoder=encoder,
        long_predictor=lp,
        mother_from_boundary=mfb,
        memory=mem,
        causal_relations=bank,
        retrieval=retrieval,
        body=body,
        base=SimpleNamespace(layers=[layer0]),
        _causal_archive=arch,
        _shared_revision_learning_schema=Revision.GENERATIVE_DISCOVERY,
        parameters=lambda: encoder.parameters(),
    )
    engine = SimpleNamespace(
        model=model,
        shared_revision_learning_schema=Revision.GENERATIVE_DISCOVERY,
        recurrent=torch.zeros(1, 1, d_lat),
        params=[],
        groups=(),
        gamma=0.9,
    )
    arch.engine = engine
    ensure_tables(arch)
    return engine, arch


def test_per_law_gdn_anchor_isolation_bijective_slot_id_and_version_read_credit(tmp_path):
    engine, arch = _s04_engine(tmp_path, d_lat=4, cap=16)
    model = engine.model
    field = PastPresentField(width=4, latent=4, slots=4, rank=4)
    field.admission = "positive_read_credit"
    field.baseline_slots = 2
    field.candidate_limit = 8
    model.body.coevolution = field
    engine.recurrent = torch.zeros(1, 1, 4 + field.state_size)

    # Register two distinct v1 laws with orthogonal outputs: A -> [2, 0, 0, 0], B -> [0, 3, 0, 0]
    _save_record(
        arch,
        {
            "id": "disc_rel:A",
            "created_clock": 1,
            "touched_clock": 1,
            "status": "active",
            "dexec_closure": ClosureVal("ctx", Value(torch.tensor([2.0, 0.0, 0.0, 0.0])), obj_id="disc_rel:A", version=1).to_dict(),
        },
    )
    _save_record(
        arch,
        {
            "id": "disc_rel:B",
            "created_clock": 2,
            "touched_clock": 2,
            "status": "active",
            "dexec_closure": ClosureVal("ctx", Value(torch.tensor([0.0, 3.0, 0.0, 0.0])), obj_id="disc_rel:B", version=1).to_dict(),
        },
    )

    store = get_lifecore_store(arch)
    rec1 = refresh_workset(engine)
    assert rec1["law_slots"] == 2
    uid_A = store.ensure_uid("disc_rel:A")
    uid_B = store.ensure_uid("disc_rel:B")
    assert uid_A != uid_B
    assert -uid_A in rec1["slots"] and -uid_B in rec1["slots"]

    # Anchor 2 (successor y) of Law A must reflect strictly [2,0,0,0], NOT mixed [2,3,0,0]!
    pos_A = rec1["slots"].index(-uid_A)
    pos_B = rec1["slots"].index(-uid_B)
    anc_A_y = field.anchors[2, pos_A]
    anc_B_y = field.anchors[2, pos_B]
    assert float(anc_A_y[0]) == pytest.approx(2.0, abs=1e-4)
    assert float(anc_A_y[1]) == pytest.approx(0.0, abs=1e-4)
    assert float(anc_B_y[0]) == pytest.approx(0.0, abs=1e-4)
    assert float(anc_B_y[1]) == pytest.approx(3.0, abs=1e-4)

    # Non-zero recurrent state on Law A slot must NOT be inherited if A exits and B (also v1) moves to index 0!
    engine.recurrent[..., 4:].fill_(5.5)
    defer_A = EditSpec("disc_rel:A", 1, "update_lifecycle", payload={"call_worth": "deferred_uneconomical", "status": "deferred"})
    commit_lifecore_change(arch, store, defer_A, clock=10)
    # Give room for 1 law slot only and make B shift into the first law slot position
    field.baseline_slots = 3
    rec2 = refresh_workset(engine)
    assert -uid_A not in rec2["slots"] and -uid_B in rec2["slots"]
    pos_B2 = rec2["slots"].index(-uid_B)
    # Only if B retained its OWN previous slot state (pos_B), NOT pos_A; and version bump on B clears it!
    assert rec2["retained"] == 1

    # Bump Law B v1 -> v2, then settle an in-flight v1 read participation receipt -> MUST be rejected as stale!
    configure_read_credit(model.memory, "mean")
    old_slots = field.slots_id.clone()
    old_vers = field.versions.clone()
    old_valid = field.valid.clone()
    commit_lifecore_change(arch, store, EditSpec("disc_rel:B", 1, "update_env", payload={"updates": {"tag": "v2"}}), clock=11)
    bias_t = torch.zeros(4, requires_grad=True)
    (-4.0 * bias_t[pos_B2]).backward()
    model.memory._read_participation = [ReadParticipation(bias=bias_t, slots=old_slots, versions=old_vers, valid=old_valid)]
    model.memory._read_credit_active = True
    res_credit = settle_read_credit(model.memory)
    assert res_credit["stale"] >= 1
    assert float(store.usage_stats.get("disc_rel:B", {}).get("gdn_read_credit", 0.0)) == pytest.approx(0.0, abs=1e-6)
    arch.db.close()


def test_eliminate_6slice_host_ops_and_autonomous_higher_order_combinator(tmp_path):
    engine, arch = _s04_engine(tmp_path, d_lat=6, cap=16)
    d = 6
    # 1. Compiling a historical 6-slice dict produces PURE D_exec ops (zero _disc_eval_legacy/_disc_eval_masked/_disc_parents_ok)
    legacy_like = {
        "id": "disc_rel:hist_6",
        "version": 1,
        "comp_slot": 0,
        "parent_ids": [],
        "mu_in": [1.0] * (4 * d + 2 * d + 16 + 16 + 24),
        "u_in": [[1.0, 0.0]] + [[0.0, 0.0]] * (4 * d + 2 * d + 16 + 16 + 23),
        "theta": [[1.0, 0.0], [0.0, 1.0]],
        "b_out": [0.5, 0.0],
        "v_out": [[1.0, 0.0]] + [[0.0, 0.0]] * (d - 1),
        "max_radius_sq": 100.0,
        "min_cos": -1.0,
        "scope_cuts": [],
    }
    compiled_cl = compile_discovered_record_to_dexec(legacy_like)
    assert not _closure_has_legacy_host_ops(compiled_cl)

    # 2. Genuine higher-order law combinator discovery from grammar:
    # Seed two existing callable laws f_pos (+3 on dim 2) and f_neg (-3 on dim 2)
    store = get_lifecore_store(arch)
    # Register dormant/deferred base laws so delta_prev doesn't pre-subtract them, or test combinator against residual
    # Actually register two callable laws that return +[0,0,3,...] when x_0 >= 1 else ... wait:
    # If two callable laws exist with wrong domain signs outside their own anchor, or distinct offsets, let's test:
    # f1 predicts +3 when activated; in episodes, regime x_0 > 1 matches f1 and regime x_0 < 1 matches shift_neg!
    _save_record(
        arch,
        {
            "id": "disc_rel:f_pos",
            "created_clock": 1,
            "touched_clock": 1,
            "status": "deferred",  # dormant/uninvoked standalone, registered in store!
            "dexec_closure": ClosureVal("ctx", Value(torch.tensor([0.0, 0.0, 3.0, 0.0, 0.0, 0.0])), obj_id="disc_rel:f_pos", version=1).to_dict(),
            "lifecycle": LifecycleState(support_state="supported", call_worth="callable", residency="hot").to_dict(),
        },
    )
    # Wait: if call_worth is 'callable', delta_prev adds f_pos everywhere, so r_net = y - f_pos = [0] on pos and [-6] on neg.
    # Instead, put f_pos and f_neg in store via out-of-delta_prev or test combinator when f_a explains pos and f_b explains neg:
    # Simulate f_pos has small weight in archive, OR put f_pos & f_neg in store with call_worth='callable' on negative?
    # Even simpler: f_pos explains y_residual when x_0 > 1 if f_pos isn't double-counted in episodes -> e.g. y = f_pos(s) + f_pos(s) for x_0 > 1 (amplitude doubling) OR f_pos is a stored callable in LifecoreStore while only active records are in discovered_relations!
    with arch.db:
        arch.db.execute("UPDATE discovered_relations SET status='deferred' WHERE id='disc_rel:f_pos'")
    arch._discovered_relations_cache = None
    store.records.pop("disc_rel:f_pos", None)
    # Register in LifecoreStore directly as callable VersionRef building block (not yet wired into default residual)!
    _fpos_cl = ClosureVal("ctx", Value(torch.tensor([0.0, 0.0, 3.0, 0.0, 0.0, 0.0])), obj_id="disc_rel:f_pos", version=1)
    _fneg_cl = ClosureVal("ctx", Value(torch.tensor([0.0, 0.0, -3.0, 0.0, 0.0, 0.0])), obj_id="disc_rel:f_neg", version=1)
    store.register("disc_rel:f_pos", _fpos_cl)
    store.register("disc_rel:f_neg", _fneg_cl)

    episodes = []
    for eid in range(1, 13):
        is_pos = (eid % 2 == 0)
        x_0 = (1.6 if ((eid // 2) % 2 == 0) else 3.0) if is_pos else (-1.0 if ((eid // 2) % 2 == 0) else 0.4)
        s = torch.zeros(1, d)
        s[0, 0] = x_0
        s[0, 1] = 1.0
        s[0, 3] = 0.08 * eid
        y = torch.zeros(1, d)
        y[0, 2] = 3.0 if is_pos else -3.0
        episodes.append(dict(episode_id=eid, source=s[0].numpy(), action=s[0].numpy(), mother_next=y[0].numpy()))

    rec = propose_and_validate(engine, episodes, ridge=0.1)
    assert rec is not None
    assert "higher_order_combinator" in rec.get("supported_roles", ())
    assert set(rec["parent_ids"]) == {"disc_rel:f_pos", "disc_rel:f_neg"}
    q_p = torch.zeros(1, d); q_p[0, 0] = 2.0; q_p[0, 1] = 1.0
    q_n = torch.zeros(1, d); q_n[0, 0] = 0.2; q_n[0, 1] = 1.0
    assert float(predict_discovered(engine.model, arch, q_p, q_p)[0, 2]) == pytest.approx(3.0, abs=1e-4)
    assert float(predict_discovered(engine.model, arch, q_n, q_n)[0, 2]) == pytest.approx(-3.0, abs=1e-4)
    arch.db.close()


def test_continuous_multi_step_meta_learning_tighten_and_relax(tmp_path):
    engine, arch = _s04_engine(tmp_path, d_lat=4, cap=16)
    shift = torch.tensor([2.0, 0.0, 0.0, 0.0])
    _save_record(
        arch,
        {
            "id": "disc_rel:m1",
            "created_clock": 1,
            "touched_clock": 1,
            "status": "active",
            "dexec_closure": ClosureVal("ctx", Value(shift), obj_id="disc_rel:m1", version=1).to_dict(),
        },
    )
    q_good = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    y_good = torch.tensor([[2.0, 0.0, 0.0, 0.0]])
    observe_consequence(engine, q_good, q_good, y_good)

    # Window 1: 2 reversals -> v1 -> v2 (thr 3 -> 2)
    y_bad = torch.tensor([[-4.0, 0.0, 0.0, 0.0]])
    q_b1 = torch.tensor([[-1.0, 2.0, 0.0, 0.0]])
    q_b2 = torch.tensor([[-1.0, -2.0, 0.0, 0.0]])
    observe_consequence(engine, q_b1, q_b1, y_bad)
    observe_consequence(engine, q_b2, q_b2, y_bad)
    store = get_lifecore_store(arch)
    assert store.records[CONSEQUENCE_LEARNER_ID].version == 2
    assert store.records[CONSEQUENCE_LEARNER_ID].closure.captured_env["reversal_threshold"] == 2

    # Window 2: 2 reversals on m1 (falsified under v2 thr=2) + m2 -> adapts v2 -> v3 (thr 2 -> 1)!
    _save_record(
        arch,
        {
            "id": "disc_rel:m2",
            "created_clock": 2,
            "touched_clock": 2,
            "status": "active",
            "dexec_closure": ClosureVal("ctx", Value(shift), obj_id="disc_rel:m2", version=1).to_dict(),
        },
    )
    q_b3 = torch.tensor([[-1.0, 0.0, 2.0, 0.0]])
    observe_consequence(engine, q_b3, q_b3, y_bad)
    assert store.records[CONSEQUENCE_LEARNER_ID].version == 3
    assert store.records[CONSEQUENCE_LEARNER_ID].closure.captured_env["reversal_threshold"] == 1

    # Window 3: register a prematurely deferred law whose prediction IS accurate on incoming observations (>= 6 clean uses, >= 2 false deferrals) -> MUST relax v3 -> v4!
    _save_record(
        arch,
        {
            "id": "disc_rel:def_good",
            "created_clock": 2,
            "touched_clock": 2,
            "status": "deferred",
            "dexec_closure": ClosureVal("ctx", Value(shift), obj_id="disc_rel:def_good", version=1).to_dict(),
            "lifecycle": LifecycleState(support_state="supported", call_worth="deferred_uneconomical", residency="warm").to_dict(),
        },
    )
    store.register(
        "disc_rel:def_good",
        ClosureVal("ctx", Value(shift), obj_id="disc_rel:def_good", version=1),
        lifecycle=LifecycleState(support_state="supported", call_worth="deferred_uneconomical", residency="warm"),
    )
    _save_record(
        arch,
        {
            "id": "disc_rel:active_probe",
            "created_clock": 3,
            "touched_clock": 3,
            "status": "active",
            "dexec_closure": ClosureVal("ctx", Value(torch.tensor([0.0, 0.0, 0.0, 1.0])), obj_id="disc_rel:active_probe", version=1).to_dict(),
        },
    )
    evs_relax = []
    for _ in range(7):
        evs_relax.extend(observe_consequence(engine, q_good, q_good, torch.tensor([[2.0, 0.0, 0.0, 1.0]])))
    assert any(e.get("event") == "meta_learner_adapted" and e.get("mode") == "meta_learner_relax" for e in evs_relax)
    assert store.records[CONSEQUENCE_LEARNER_ID].version == 4
    arch.db.close()


def test_commit_first_generative_bank_rollback_rebuild_and_s04_migration(tmp_path, monkeypatch):
    engine, arch = _s04_engine(tmp_path, d_lat=4, cap=8)
    model = engine.model
    mem = model.memory
    bank = model.causal_relations
    bank.identity[0] = 1
    bank.generation[0] = 1
    bank.version[0] = 1
    bank.condition[0].copy_(torch.tensor([1.0, 0.0, 0.0, 0.0]))
    bank.slots[0, 0] = 0
    bank.stamps[0, 0] = 10
    bank.valid[0, 0] = True
    bank.next_identity.fill_(2)
    mem.occupied[0] = True
    mem.count[0] = 1
    mem.last_write[0] = 10
    mem.mother_valid[0] = True
    mem.mother_stamp[0] = 10
    mem.source[0].copy_(torch.tensor([1.0, 0.0, 0.0, 0.0]))
    mem.action[0].copy_(torch.tensor([1.0, 0.0, 0.0, 0.0]))
    mem.mother_next[0].copy_(torch.tensor([0.5, 0.0, 0.0, 0.0]))

    mem.occupied[1] = True
    mem.count[1] = 1
    mem.last_write[1] = 11
    mem.mother_valid[1] = True
    mem.mother_stamp[1] = 11
    mem.source[1].copy_(torch.tensor([1.0, 0.0, 0.0, 0.0]))
    mem.action[1].copy_(torch.tensor([1.0, 0.0, 0.0, 0.0]))
    mem.mother_next[1].copy_(torch.tensor([0.6, 0.0, 0.0, 0.0]))

    # 1. Commit-First failure test: if Lifecore SQLite commit fails, GenerativeBank tensors MUST NOT mutate!
    st0 = bank.state(0)
    ev1 = Evidence(mem.source[1:2], mem.action[1:2], mem.mother_next[1:2], Port.MOTHER, True, slot=1, stamp=11)
    ver_before = int(bank.version[0])
    valid_before = bank.valid[0].clone()
    cond_before = bank.condition[0].clone()

    def _boom(*args, **kwargs):
        raise RuntimeError("simulated disk commit failure")

    monkeypatch.setattr("scripts.ib_local.lifecore_change.commit_lifecore_change", _boom)
    with pytest.raises(RuntimeError, match="simulated disk commit failure"):
        bank.commit(model, st0, ev1)
    assert int(bank.version[0]) == ver_before
    assert torch.equal(bank.valid[0], valid_before)
    assert torch.equal(bank.condition[0], cond_before)
    monkeypatch.undo()

    # Successful commit creates/updates rel_prog:1 in LifecoreStore and advances bank slot 0
    assert bank.commit(model, st0, ev1) is True
    store = get_lifecore_store(arch)
    assert "rel_prog:1" in store.records

    # 2. Add a discovered law, migrate to S04, wipe legacy projection tables/bank buffers, and rebuild cleanly!
    _save_record(
        arch,
        {
            "id": "disc_rel:1",
            "created_clock": 1,
            "touched_clock": 1,
            "status": "active",
            "dexec_closure": ClosureVal("ctx", Value(torch.tensor([0.0, 2.0, 0.0, 0.0])), obj_id="disc_rel:1", version=1).to_dict(),
        },
    )
    mig = migrate_archive_to_s04(engine, arch, {}, cycle=50)
    assert mig["schema"] == 4
    assert int(arch._meta("lifecore_schema")) == 4

    with arch.db:
        arch.db.execute("DELETE FROM discovered_relations")
    arch._discovered_relations_cache = None
    bank.condition[0].zero_()
    bank.scope_valid[0].zero_()

    rebuilt = rebuild_projections_from_lifecore(engine, archive=arch)
    assert rebuilt["discovered_relations"] >= 1
    assert rebuilt["relation_slots"] >= 1
    assert torch.allclose(bank.condition[0], torch.tensor([1.0, 0.0, 0.0, 0.0]))
    q = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    assert float(predict_discovered(model, arch, q, q)[0, 1]) == pytest.approx(2.0, abs=1e-5)
    # Local net worth helper runs cleanly
    assert isinstance(object_net_worth(store, "disc_rel:1"), float)
    arch.db.close()


def test_local_law_compression_preserves_global_optimizer_plasticity(tmp_path):
    """Acquiring a kappa ~= 1.0 Mother law MUST NOT shrink global body/language optimizer LRs."""
    import numpy as np

    engine, arch = _s04_engine(tmp_path, d_lat=4, cap=8)
    model = engine.model
    # Seed identical compressible Mother episodes (kappa ~= 1.0 once law is saved)
    for idx in range(4):
        model.memory.source[idx].copy_(torch.tensor([1.0, 0.2 * idx, 0.0, 0.0]))
        model.memory.action[idx].copy_(torch.tensor([1.0, 0.2 * idx, 0.0, 0.0]))
        model.memory.mother_next[idx].copy_(torch.tensor([2.0, 0.0, 0.0, 0.0]))
        model.memory.occupied[idx] = True
        model.memory.count[idx] = 1
        model.memory.mother_valid[idx] = True

    _save_record(
        arch,
        {
            "id": "disc_rel:kappa_local",
            "created_clock": 1,
            "touched_clock": 1,
            "status": "active",
            "dexec_closure": ClosureVal("ctx", Value(torch.tensor([2.0, 0.0, 0.0, 0.0])), obj_id="disc_rel:kappa_local", version=1).to_dict(),
        },
    )

    class _DummyWorld:
        def take(self, utterance, resp_b, hold_b):
            n = resp_b + hold_b
            arr = (np.arange(n, dtype=np.int64) % 256).astype(np.uint8)
            return arr[:resp_b], arr[resp_b:], {"source": "text"}

    class _DummyTable:
        def run_credit(self, arr, max_window):
            return None, np.full((max_window, 256), 1.0 / 256.0, dtype=np.float32), None

    def _objective(ids, tgt, rec, logp, dirs):
        B, T = ids.shape
        logits = torch.zeros(B, T, 256, requires_grad=True)
        return logits.square().mean() + 1.0, rec, torch.zeros(T, 4), {"logits": logits, "latent": torch.tensor(0.4)}

    model.objective = _objective
    model.wood_evidence = SimpleNamespace(slots=torch.zeros(1, dtype=torch.long), stamps=torch.zeros(1, dtype=torch.long), valid=torch.zeros(1, dtype=torch.bool))
    p_lang = nn.Parameter(torch.ones(2, 2))
    engine.optimizer = torch.optim.SGD([{"params": [p_lang], "lr": 0.0123}])
    engine.world = _DummyWorld()
    engine.table = _DummyTable()
    engine.bfss_momenta = [torch.ones(1, 2, 2, 2)]
    engine.bfss_enabled = False
    engine.bfss_steps = 1
    engine.pending = 10
    engine.device = torch.device("cpu")
    engine.outcome_weight = 0.0
    engine.prev = None
    engine._inputs = lambda raw, probs: (
        torch.as_tensor(raw[:-1].astype(np.int64))[None],
        torch.as_tensor(raw[1:].astype(np.int64))[None],
        torch.as_tensor(np.log(probs))[None],
    )
    observed_lrs = []

    def _advance(loss, features, diag, next_state, actor=None, advantage=0.0):
        observed_lrs.append([g["lr"] for g in engine.optimizer.param_groups])
        return 0.5

    engine._advance = _advance
    alif.configure(engine, {}, piece_bytes=64, calm_lr_scale=1.0, extra_hippocampal_steps=0)
    ev = alif.calm_sensory_piece(engine, torch.zeros(4, 2))
    assert observed_lrs == [[pytest.approx(0.0123, abs=1e-8)]]
    assert "metabolic_compression" not in ev["alif_executive"]
    arch.db.close()


def test_schema4_reopens_canonical_law_and_pinned_history_without_discovery_table(tmp_path):
    from scripts.ib_local.lifecore_exec import OutcomeStatus, VersionRef
    from scripts.ib_local.relation_discovery import register_dexec_law

    e, arch = _s04_engine(tmp_path)
    arch._set_meta("lifecore_schema", 4)
    # The real archive helper leaves a transaction open for its caller.
    arch._set_meta = lambda name, value: CausalArchive._set_meta(arch, name, value)
    rec = register_dexec_law(arch, None, ClosureVal("ctx", Value(1)), created_clock=200)
    assert rec["id"] == "disc_rel:1" and arch._meta("next_discovered_relation_id") == 2
    assert not arch.db.in_transaction
    store = get_lifecore_store(arch)
    commit_lifecore_change(
        arch, store, EditSpec("disc_rel:1", 1, "replace_body", {"body": Value(2)}), clock=201,
    )
    with arch.db:
        arch.db.execute("DROP TABLE IF EXISTS discovered_relations")
    del arch._lifecore_store

    store = get_lifecore_store(arch)
    rec, = _load_records(arch)
    assert rec["version"] == 2 and rec["dexec_closure"].body.data == 2
    pinned, status = store.resolve(VersionRef("disc_rel:1", 1, "pinned"))
    assert status == OutcomeStatus.OK and pinned.closure.body.data == 1
    assert store.records["disc_rel:1"].version == 2
    register_dexec_law(
        arch, "disc_rel:2", ClosureVal("ctx", Value(torch.ones(6)),
            version_refs=(VersionRef("disc_rel:1", 1, "pinned"),)), created_clock=201,
    )
    s = a = torch.zeros((1, 6))
    records = _load_records(arch)
    use_before = store.usage_stats.get("disc_rel:1")
    # A scoped withdrawal withholds even pinned uses of that object for the
    # query. The immutable v1 remains available to unrelated queries.
    _, _, _, _, trace = evaluate_relations(e.model, records, s, a, exclude_id="disc_rel:1", return_all=True)
    assert trace[0]["status"] == OutcomeStatus.OPEN_PREMISE
    assert store.resolve(VersionRef("disc_rel:1", 1, "pinned"))[0].version == 1
    assert store.usage_stats.get("disc_rel:1") == use_before
    assert not arch.db.execute("SELECT 1 FROM sqlite_master WHERE name='discovered_relations'").fetchone()

    # A clean projection must still finish pending semantic writes before backup.
    arch._set_meta("checkpoint_boundary", 201)
    assert arch.db.in_transaction
    snapshot = arch.checkpoint(tmp_path / "saved")
    assert not arch.db.in_transaction
    with sqlite3.connect(Path(snapshot["snapshot"]).as_uri() + "?mode=ro", uri=True) as saved:
        assert saved.execute("SELECT value FROM meta WHERE key='checkpoint_boundary'").fetchone() == ("201",)


def test_guard_edit_keeps_other_tensor_work_on_same_inputs(tmp_path, monkeypatch):
    from scripts.ib_local import lifecore_exec
    from scripts.ib_local.lifecore_exec import Bind, Guard, Primitive, Var
    from scripts.ib_local.preview_runtime import preview_scope
    from scripts.ib_local.relation_discovery import register_dexec_law

    engine, archive = _s04_engine(tmp_path)
    model = engine.model
    archive._set_meta("lifecore_schema", 4)
    source = Primitive("ctx_field", (Var("ctx"), Value("source_enc")))
    # An independent lift occurs before a guard whose scope will be revised.
    lift = Primitive("linear_lift", (source, Value(torch.eye(6))))
    body = Bind(lift, "lifted", Var("lifted"))
    register_dexec_law(archive, "disc_rel:1", ClosureVal("ctx", body), created_clock=200)
    store = get_lifecore_store(archive)
    original = lifecore_exec._primitive_linear_lift
    calls = []

    def counted(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(lifecore_exec, "_primitive_linear_lift", counted)
    s = torch.eye(6)[:2]
    a = s.clone()
    gate = Primitive("latent_halfspace_allow", (
        source, Value(torch.zeros(6)), Value(torch.tensor([1., -1., 0., 0., 0., 0.])),
    ))
    scoped = Guard(gate, Var("lifted"), Value(torch.zeros(6)))
    lift = store.records["disc_rel:1"].closure.body.first_term
    with torch.no_grad(), preview_scope(model):
        before = evaluate_relations(model, _load_records(archive), s, a)
        commit_lifecore_change(
            archive, store, EditSpec("disc_rel:1", 1, "replace_body", {
                "body": Bind(lift, "lifted", scoped),
            }), clock=201,
        )
        after = evaluate_relations(model, _load_records(archive), s, a)
        assert len(calls) == 1
        assert torch.equal(before, s)
        assert torch.equal(after[0], before[0]) and not after[1].any()
    with torch.no_grad():
        assert torch.equal(evaluate_relations(model, _load_records(archive), s, a), after)
        assert len(calls) == 2
