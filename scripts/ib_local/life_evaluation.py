"""Fixed MengLi evaluation protocol for live runs and saved checkpoints."""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from scripts.ib_local.life_runtime import load_text_engine
from scripts.ib_local.life_card import sha256_file

PROJECT = Path(__file__).resolve().parents[2]
FRESH_FACTS = (PROJECT / 'data/eval/locked_eval_facts_64.pt').resolve()
VAL_PATH = (PROJECT / 'data/cgb_natural_text_20261115/validation.bin').resolve()

FRESH_TEXT_SPEC = dict(
    path=str(VAL_PATH),
    sha256='b09c3879960cab5b5bbe3d3282059d472d7ee140925c58d7550b7fedebfbee93',
    starts=[4096, 98304, 155648, 221184],
    bytes_per_segment=2048,
    total_scored_bytes=8192,
)
CLASSIC_TEXT_SPEC = dict(
    path=str(VAL_PATH),
    sha256='b09c3879960cab5b5bbe3d3282059d472d7ee140925c58d7550b7fedebfbee93',
    starts=[0, 95629, 191258, 286887],
    bytes_per_segment=2048,
    total_scored_bytes=8192,
)


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf8')


def evaluate_checkpoint(ckpt: Path, work: Path, *, chinese_val_file: Path | None = None) -> dict:
    """Evaluate one saved checkpoint on locked 16,384B FineWeb (+ optional Chinese 8KB) + 64 Old Facts + restore check."""
    work.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='eval-', dir=work, ignore_cleanup_errors=True) as temporary:
        try:
            return _evaluate_saved_body(ckpt, Path(temporary), chinese_val_file)
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def _evaluate_saved_body(ckpt, temporary, chinese_val_file):
    from scripts.ib_local.wood_policy_measurement import segments, score
    from scripts.ib_local.learnable_precision_scales import diagnostics as scale_diag

    t0 = time.perf_counter()
    loaded = load_text_engine(ckpt, temporary / 'body', table_storage=temporary / 'table',
                              causal_storage=temporary / 'causal')
    load_s = time.perf_counter() - t0
    engine = loaded.engine

    fresh_segs = segments(FRESH_TEXT_SPEC)
    classic_segs = segments(CLASSIC_TEXT_SPEC)
    cn_segs = None
    if chinese_val_file is not None and Path(chinese_val_file).exists():
        cn_path = Path(chinese_val_file).resolve()
        cn_size = cn_path.stat().st_size
        if cn_size >= 2049:
            step = max(2048, (cn_size - 2049) // 4)
            cn_spec = dict(
                path=str(cn_path),
                sha256=sha256_file(cn_path),
                starts=[0, step, 2 * step, 3 * step],
                bytes_per_segment=2048,
                total_scored_bytes=8192,
            )
            cn_segs = segments(cn_spec)
    facts_path = FRESH_FACTS if FRESH_FACTS.exists() else (PROJECT / 'data/eval/locked_eval_facts_64.pt')
    facts_payload = torch.load(facts_path, map_location=engine.device, weights_only=False)
    with torch.no_grad():
        fresh_res = score(engine, fresh_segs)
        classic_res = score(engine, classic_segs)
        cn_res = (score(engine, cn_segs) if cn_segs is not None else None)
        facts_res = evaluate_facts(engine, facts_payload)
    combined_nll = 0.5 * (fresh_res['mean_nll'] + classic_res['mean_nll'])

    # Verify optimizer gates & ALIF state restored cleanly.
    gates = []
    alive = 0
    total_el = 0
    for st in engine.optimizer.state.values():
        g = st.get('cpd_gate') if 'cpd_gate' in st else st.get('budget_gate')
        if torch.is_tensor(g):
            gf = g.detach().float()
            gates.append(float(gf.mean()))
            alive += int((gf > 0.05).sum())
            total_el += int(gf.numel())

    alif_state = getattr(engine, 'alif_executive_state', None)
    alif_restored = None if alif_state is None else dict(
        v=float(alif_state['v']),
        a=float(alif_state['a']),
        executive_spikes=int(alif_state['executive_spikes']),
        calm_pieces=int(alif_state['calm_pieces']),
        total_external_bytes=int(alif_state['total_external_bytes']),
        total_learned_bytes=int(alif_state['total_learned_bytes']),
        pending_spike=bool(alif_state['pending_spike']),
    )

    out = dict(
        checkpoint=str(ckpt),
        cycle=int(loaded.cycle),
        load_seconds=round(load_s, 3),
        fresh_8192_nll=fresh_res,
        classic_8192_nll=classic_res,
        chinese_8192_nll=cn_res,
        combined_16384_mean_nll=combined_nll,
        fresh_64_facts=dict(mean_score=float(facts_res['mean_score']), mean_mse=float(facts_res['mean_mse'])),
        scale_diagnostics=scale_diag(engine),
        optimizer_mean_gate=float(np.mean(gates)) if gates else None,
        optimizer_alive_frac=(alive / total_el) if total_el else None,
        alif_restored=alif_restored,
    )
    return out


def evaluate_facts(engine, material):
    from scripts.ib_local.causal_relation_program import mechanism, log_score
    scores = []
    with torch.no_grad():
        for state, fact in material:
            d = mechanism(engine.model, state, fact.source, fact.action,
                          exclude_fact=fact.fact_id, ridge=engine.relation_ridge)
            target = engine.model.encoder(fact.outcome)
            scores.append(dict(relation=state.identity, query=fact.fact_id,
                score=float(log_score(d, target).mean()),
                mse=float((target-d['mean']).square().mean())))
    return dict(queries=scores, mean_score=sum(r['score'] for r in scores)/max(len(scores), 1),
                mean_mse=sum(r['mse'] for r in scores)/max(len(scores), 1))
