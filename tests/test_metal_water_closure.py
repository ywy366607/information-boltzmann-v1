"""Step 2 Metal->Water closure unit tests: scale-neutral inheritance contact and tempered calibration."""
from dataclasses import replace
import math
from types import SimpleNamespace

import pytest
import torch

from scripts.ib_local import finite_use_value as finite
from scripts.ib_local import selective_inheritance as si
from scripts.ib_local.causal_use_value import queries
from test_open_relation_applications import body
from test_sub_power_law_closure import _collect_facts


def test_selective_inheritance_contact_eliminates_variance_dominance():
    shared = dict(
        mean=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        scale2=torch.full((1, 4), 0.1),
        df=4.0,
    )
    local = dict(
        mean=torch.tensor([[-1.0, 0.0, 0.0, 0.0]]),
        scale2=torch.full((1, 4), 0.5),
        df=4.0,
    )
    assert bool(si._bin(shared, local, shared['mean']).item()) is True
    assert bool(si._bin(shared, local, local['mean']).item()) is False

    _, p = si._contact(SimpleNamespace(), shared, local)
    assert p.shape == (1, 2, 2)
    assert float(p[0, 0, 1]) > 0.5
    assert float(p[0, 1, 1]) < 0.5
    torch.testing.assert_close(p.sum(dim=-1), torch.ones(1, 2))

    # Even with 5x variance mismatch, identical means must give exact 0.5 for both modes.
    local_same_mean = dict(local, mean=shared['mean'].clone())
    _, p_eq = si._contact(SimpleNamespace(), shared, local_same_mean)
    torch.testing.assert_close(p_eq, torch.full((1, 2, 2), 0.5))


def test_selective_inheritance_observe_updates_odds_bidirectionally():
    shared = dict(mean=torch.tensor([[1.0, 0.0]]), scale2=torch.full((1, 2), 0.1), df=4.0)
    local = dict(mean=torch.tensor([[-1.0, 0.0]]), scale2=torch.full((1, 2), 0.5), df=4.0)
    _, p = si._contact(SimpleNamespace(), shared, local)
    receipt = dict(
        shared=shared,
        local=local,
        probability=p[0].detach().clone(),
        weight=torch.eye(2),
        bias=None,
    )
    p_row0 = receipt['probability'][0]
    p_row1 = receipt['probability'][1]
    out_shared = int(si._bin(shared, local, shared['mean']).item())
    out_local = int(si._bin(shared, local, local['mean']).item())
    assert out_shared == 1 and out_local == 0
    llr_shared = math.log(float(p_row0[out_shared])) - math.log(float(p_row1[out_shared]))
    llr_local = math.log(float(p_row0[out_local])) - math.log(float(p_row1[out_local]))
    assert llr_shared > 0.0
    assert llr_local < 0.0


def test_tempered_centered_information_zero_false_positive_and_concavity():
    k = 4
    zero = torch.zeros((k, k), dtype=torch.float64)
    info_zero, beta_zero = finite._tempered_centered_information(zero)
    assert info_zero == 0.0 and beta_zero == 0.0

    # Worse-than-chance off-diagonal dominance must return 0.0, never false positive.
    inverted = torch.tensor([[0.0, 5.0], [5.0, 0.0]], dtype=torch.float64)
    inverted_c = finite._marginal_centered_scores(inverted)
    info_inv, beta_inv = finite._tempered_centered_information(inverted_c)
    assert info_inv == 0.0 and beta_inv == 0.0

    # High-amplitude correlated matrix: un-tempered beta=1 fails (negative info),
    # while optimal beta in (0, 1) recovers strictly positive bounded information.
    corr = torch.tensor([
        [4.0, 20.0, 0.0, 0.0],
        [0.0, 22.0, 0.0, 0.0],
        [0.0, 0.0, 5.0, 0.0],
        [0.0, 0.0, 0.0, 5.0],
    ], dtype=torch.float64)
    corr_c = finite._marginal_centered_scores(corr)
    assert float((corr_c.log_softmax(-1).diagonal() + math.log(k)).mean()) < 0.0
    info_corr, beta_corr = finite._tempered_centered_information(corr_c)
    assert 0.0 < beta_corr < 1.0
    assert 0.0 < info_corr <= math.log(k)

    # Clean diagonal separation keeps full beta = 1.0.
    clean = 6.0 * torch.eye(k, dtype=torch.float64)
    clean_c = finite._marginal_centered_scores(clean)
    info_clean, beta_clean = finite._tempered_centered_information(clean_c)
    assert beta_clean == 1.0
    assert 0.9 * math.log(k) < info_clean <= math.log(k)


def test_common_scale_response_calibration_recovers_heterogeneous_scale_signal(tmp_path, monkeypatch):
    torch.manual_seed(20261204)
    engine, archive, _ = body(tmp_path, schema=8)
    try:
        state, facts = _collect_facts(engine, archive, steps=4)
        facts = [f for f in facts if f.observed and not f.encoded and f.fact_id][:4]
        assert len(facts) >= 2
        k = len(facts)

        with torch.no_grad():
            real_targets = engine.model.encoder(torch.cat([f.outcome for f in facts])).detach()

        def fake_causal_dists(_eng, _st, f_list):
            dists = []
            for idx, _ in enumerate(f_list):
                m = real_targets[idx:idx + 1]
                # Row-heterogeneous scales that would otherwise break column centering
                s2 = torch.full_like(m, 0.05 * (idx + 1))
                dists.append(dict(mean=m, base=m, scale2=s2, df=4.0))
            return dists, list(range(len(f_list)))

        monkeypatch.setattr(finite, 'causal_replay_distributions', fake_causal_dists)
        monkeypatch.setattr(engine, 'relation_ridge', engine.relation_ridge + 2e-5)
        cal = finite.response_calibration(engine, state, facts)
        assert 0.1 < cal['weight'] <= 1.0
        assert 0.0 < cal['temperature_beta'] <= 1.0

        # Identical blind means with heterogeneous scales must stay strictly 0.0.
        def fake_blind_dists(_eng, _st, f_list):
            dists = []
            mean0 = real_targets.mean(dim=0, keepdim=True)
            for idx, _ in enumerate(f_list):
                s2 = torch.full_like(mean0, 0.05 * (idx + 1))
                dists.append(dict(mean=mean0, base=mean0, scale2=s2, df=4.0))
            return dists, list(range(len(f_list)))

        monkeypatch.setattr(finite, 'causal_replay_distributions', fake_blind_dists)
        monkeypatch.setattr(engine, 'relation_ridge', engine.relation_ridge + 3e-5)
        blind = finite.response_calibration(engine, state, facts)
        assert blind['weight'] == 0.0
        assert blind['temperature_beta'] == 0.0
    finally:
        archive.close()
