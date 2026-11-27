"""Tests for Stage IV: deadlock-free zero-output growth (+ dual-zero deadlock counterexample),
covariant coordinate transport, moving-metric drift audit, selective anchor reorganization,
and Stage V complexity scaling slope.
"""
from __future__ import annotations

import math

import torch

from scripts.ib_local import encoder_subspace_metric as esm
from scripts.ib_local import stage4_transport_and_growth as st4
from scripts.ib_local.causal_archive import CausalArchive
from scripts.ib_local.test_v20_dialogue_and_admission import _v20_body


def test_deadlock_free_branch_zero_perturbation_and_two_step_gradient_flow(tmp_path):
    torch.manual_seed(9)
    engine, archive = _v20_body(tmp_path / 'body')
    try:
        dim = int(engine.model.encoder.out_features)
        x = torch.randn(4, int(engine.model.memory.source.shape[-1]))
        h_before = engine.model.encoder(x).detach().clone()

        st4.configure(engine, growth_rank=8, attach_branch=True)
        branch = engine.model.stage4_latent_branch

        # 1. Exact function preservation at attachment: Delta h' < 1e-6.
        h_after = engine.model.encoder(x)
        assert float((h_after - h_before).abs().max()) < 1e-6

        # 2. Step-1 backward gives non-zero grad on w_out (even though w_out == 0).
        target = h_before + 0.5
        opt = torch.optim.SGD(branch.parameters(), lr=0.1)
        opt.zero_grad()
        loss1 = 0.5 * (engine.model.encoder(x) - target).square().sum()
        loss1.backward()
        assert float(branch.w_out.weight.grad.norm()) > 0.0
        opt.step()

        # 3. Step-2 backward immediately unlocks non-zero gradient on inner v_in!
        opt.zero_grad()
        loss2 = 0.5 * (engine.model.encoder(x) - target).square().sum()
        loss2.backward()
        assert float(branch.v_in.weight.grad.norm()) > 0.0

        # 4. Counterexample: simultaneous scalar gate alpha=0 AND W_out=0 produces exact deadlock (both grads == 0).
        dead = st4.DeadlockedCounterexampleBranch(dim, 8)
        h_in = torch.randn(4, dim)
        loss_dead = 0.5 * (dead(h_in) - (h_in + 0.5)).square().sum()
        loss_dead.backward()
        assert float(dead.alpha.grad.abs().max()) == 0.0
        assert float(dead.w_out.weight.grad.abs().max()) == 0.0
        assert float(dead.v_in.weight.grad.abs().max()) == 0.0
    finally:
        archive.close()


def test_covariant_transport_pairing_invariance_and_diagonal_noncovariance():
    # Invertible non-orthogonal Jacobian J_T
    j = torch.tensor([[1.2, -0.4], [0.3, 0.9]], dtype=torch.float64)
    e = torch.tensor([1.5, -0.7], dtype=torch.float64)
    g = torch.tensor([-0.8, 2.1], dtype=torch.float64)
    p = torch.tensor([[0.5, 0.1], [0.1, 0.8]], dtype=torch.float64)
    v_diag = torch.tensor([1.0, 4.0], dtype=torch.float64)  # anisotropic

    tr = st4.transport_coordinate_geometry(j, sensitivity_e=e, grad_g=g, precond_p=p, diag_second_moment=v_diag)
    assert tr['pairing_error'] < 1e-10
    assert tr['offdiag_mixing_norm'] > 0.1
    assert tr['requires_diag_reset'] is True

    # Exact covector second moment law V' = J^(-T) V J^(-1) (distinct from contravariant P' = J P J^T).
    j_inv_t = torch.linalg.inv(j).T
    expected_v = j_inv_t @ torch.diag(v_diag) @ j_inv_t.T
    wrong_v = j @ torch.diag(v_diag) @ j.T
    torch.testing.assert_close(tr['rotated_second_moment'], expected_v, rtol=1e-10, atol=1e-10)
    assert float((tr['rotated_second_moment'] - wrong_v).abs().max()) > 0.5
    torch.testing.assert_close(tr['precond_p'], j @ p @ j.T, rtol=1e-10, atol=1e-10)

    # Deterministic dynamics commutation check for z' = A z
    A = j.float()
    F_old = lambda z: 0.7 * z
    F_new = lambda z_p: A @ (0.7 * (torch.linalg.inv(A) @ z_p))
    O_old = lambda z: z.sum(-1)
    O_new = lambda z_p: (torch.linalg.inv(A) @ z_p).sum(-1)
    zs = torch.randn(5, 2)
    # Apply row-wise transform T(z) = (A @ z^T)^T
    comm = st4.verify_coordinate_commutation(
        lambda z: z @ A.T,
        F_old,
        lambda z_p: (torch.linalg.inv(A) @ (0.7 * z_p.T)).T @ A.T,
        O_old,
        lambda z_p: (z_p @ torch.linalg.inv(A).T).sum(-1),
        zs,
    )
    assert comm['exact'] is True


def test_moving_metric_energy_audit_detects_fake_norm_shrinkage():
    delta = torch.tensor([1.0, 1.0])
    m = torch.eye(2)
    p = torch.eye(2) * 0.5
    # Good real improvement: static M (M_dot = 0) -> net_dissipative=True
    good = st4.moving_metric_energy_audit(delta, m, torch.zeros(2, 2), p)
    assert good['net_dissipative'] is True
    assert good['fake_shrinkage_alert'] is False

    # Fake latent shrinkage: M shrinks rapidly (-3 I) masking P -> fake_shrinkage_alert=True
    fake = st4.moving_metric_energy_audit(delta, m, -3.0 * torch.eye(2), p)
    assert fake['fake_shrinkage_alert'] is True


def test_controlled_anchor_reorganization_releases_only_conflicted_unknown(tmp_path):
    engine, archive = _v20_body(tmp_path / 'body')
    try:
        esm.configure(engine, damping=0.25, drift_budget=1e-4, seed_anchors=False)
        raw_dim = int(engine.model.memory.source.shape[-1])
        x_keep = torch.zeros(1, raw_dim); x_keep[0, 0] = 1.0
        x_conf = torch.zeros(1, raw_dim); x_conf[0, 1] = 1.0

        # Seed two orthogonal anchors: one unrelated ('unknown:safe'), one conflicted ('unknown:conflicted')
        esm.register_anchor(engine, x_keep, unknown_id='unknown:safe')
        esm.register_anchor(engine, x_conf, unknown_id='unknown:conflicted')

        st4.configure(engine, contradiction_threshold=1.5)
        with archive.db:
            archive.db.execute(
                'CREATE TABLE IF NOT EXISTS unknown_progress (unknown_id TEXT PRIMARY KEY, payload TEXT NOT NULL)'
            )
            archive.db.execute(
                'INSERT OR REPLACE INTO unknown_bindings VALUES (?,?,?,?,?,?)',
                ('unknown:conflicted', 'sig_c', '{}', 1, 1, None),
            )
            archive.db.execute(
                'INSERT OR REPLACE INTO unknown_progress VALUES (?,?)',
                ('unknown:conflicted', '{"contradiction_pressure": 3.0}'),
            )
        reorg = st4.controlled_anchor_reorganization(engine, archive)
        assert 'unknown:conflicted' in reorg['reviewed']
        assert 'unknown:safe' not in reorg['reviewed']
        assert reorg['revised'] >= 1
    finally:
        archive.close()


def test_stage4_full_state_roundtrip_and_complexity_slope(tmp_path):
    engine, archive = _v20_body(tmp_path / 'body')
    try:
        st4.configure(engine, growth_rank=4, attach_branch=True)
        MemoryRec = st4.MemoryTierLedger.record_transfer(
            archive, model=engine.model, tier_from='ssd', tier_to='vram', bytes_moved=4096, elapsed_ms=1.5, clock=10
        )
        assert MemoryRec['replay_bytes'] == 4096

        slope = st4.measure_solver_complexity_scaling(engine, sizes=(2, 4, 8))
        assert slope['sample_count'] == 3
        assert slope['k_eff'] is not None and math.isfinite(slope['k_eff'])

        snap_dir = tmp_path / 'snap_stage4'
        manifest = archive.checkpoint(snap_dir)
        b = manifest['budgets']
        restored = CausalArchive(
            engine,
            tmp_path / 'restored_stage4',
            manifest=manifest,
            episode_capacity=b['episodes'],
            relation_capacity=b['relations'],
            max_bytes=b['max_bytes'],
        )
        try:
            cnt = restored.db.execute("SELECT COUNT(*) FROM use_ledger WHERE used_at_decision='tier:ssd->vram'").fetchone()[0]
            assert cnt == 1
        finally:
            restored.close()
    finally:
        archive.close()


def test_stage4_cpd_waking_geometry_reset_and_strict_restore(tmp_path):
    from information_boltzmann.cgb_cpd_optimizer import ClosedLoopPlasticityAdamW
    from scripts.ib_local.run_causal_water_reply import configure_components

    torch.manual_seed(19)
    engine, archive = _v20_body(tmp_path / 'body')
    try:
        dim = int(engine.model.encoder.out_features)
        x = torch.randn(4, int(engine.model.memory.source.shape[-1]))
        h_before = engine.model.encoder(x).detach().clone()

        cpd_opt = ClosedLoopPlasticityAdamW(
            [dict(params=list(engine.model.parameters()), lr=0.05)],
            tile_size=2,
            cooling=True,
            allocation=True,
            fused=False,
        )
        engine.optimizer = cpd_opt
        s4_cfg = st4.configure(engine, growth_rank=8, attach_branch=True)
        branch = engine.model.stage4_latent_branch

        # Step 0: exact zero perturbation before optimization
        assert float((engine.model.encoder(x) - h_before).abs().max()) < 1e-6

        target = h_before + 0.5
        w_out_init = branch.w_out.weight.detach().clone()
        v_in_init = branch.v_in.weight.detach().clone()

        # Run coherent gradient steps through production ClosedLoopPlasticityAdamW.
        step1_vin_grad = None
        for step_idx in range(3):
            cpd_opt.zero_grad()
            loss = 0.5 * (engine.model.encoder(x) - target).square().sum()
            loss.backward()
            if step_idx == 0:
                step1_vin_grad = float(branch.v_in.weight.grad.norm())
                assert float(branch.w_out.weight.grad.norm()) > 0.0
            cpd_opt.step()

        assert step1_vin_grad == 0.0
        assert float((branch.w_out.weight - w_out_init).abs().max()) > 0.0
        assert float(branch.v_in.weight.grad.norm()) > 0.0
        assert float((branch.v_in.weight - v_in_init).abs().max()) > 0.0

        # Geometry reset clears BOTH exp_avg_sq and cpd_phase as well as momentum buffers.
        st_wout = cpd_opt.state[branch.w_out.weight]
        st_wout['cpd_phase'].fill_(0.25)
        st_wout['exp_avg_sq'].fill_(3.0)
        reset_cnt = st4.reset_transformed_optimizer_geometry(cpd_opt, [branch.w_out.weight])
        assert reset_cnt == 1
        assert float(st_wout['cpd_phase'].abs().max()) == 0.0
        torch.testing.assert_close(st_wout['exp_avg_sq'], torch.ones_like(st_wout['exp_avg_sq']))

        # Strict state_dict roundtrip via configure_components(..., initialize=False)
        import copy
        saved_model = copy.deepcopy(engine.model.state_dict())
        saved_opt = copy.deepcopy(cpd_opt.state_dict())

        engine2, archive2 = _v20_body(tmp_path / 'body2')
        try:
            engine2.optimizer = ClosedLoopPlasticityAdamW(
                [dict(params=list(engine2.model.parameters()), lr=0.05)],
                tile_size=2,
                cooling=True,
                allocation=True,
                fused=False,
            )
            configure_components(engine2, {'stage4_transport_growth': s4_cfg})
            engine2.model.load_state_dict(saved_model, strict=True)
            engine2.optimizer.load_state_dict(saved_opt)
            h_restored = engine2.model.encoder(x).detach()
            h_orig = engine.model.encoder(x).detach()
            torch.testing.assert_close(h_restored, h_orig, rtol=1e-6, atol=1e-6)
        finally:
            archive2.close()
    finally:
        archive.close()
