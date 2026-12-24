"""C_k verdict for R.N02 (frozen v2, 2026-12-22, after the body and world reviews and before any
G25 data; changing this file after the main run starts voids the round).

Question: does having lived a family whose structure is shared with later families make the later
families cheaper for MengLi-N? Two worlds, same interface, same labels, dials, moduli and splits at
each family id: ``shared`` (one-step maps from a small algebra) and ``private`` (one-step maps are
private random permutations); answers are the map iterated ``step`` times in both. One world
seed; five lives per world, family orders from five rows of the world's Latin square.

Cut arm (#93, recognition by intervention, at the level of lived experience): fork the shared life
at the start of segment ``CUT_SEG`` and live that family's own private version (same id, same
labels and dial, only the rule differs) for the ticks the parent lived there; then continue.
Cut lives are run only if the slope test passes (no attribution question otherwise).

Primary cost column: ticks to mastery (the first of two consecutive passes; probes every 5 ticks
up to 25, then every 25; cap 200). Body seconds and contacts get the same slope analysis and are
reported, never folded in. A capped segment counts at its cap.

Input: one JSON per life (``ck_life.py``): ``{"seed", "world": "shared"|"private"|"cut",
"costs": [...], "novel": [per segment: components of that family supplied, among the families
lived before it, only by the cut family (cut and shared lives)], "cap"}``.
"""
from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

CUT_SEG = 1                  # the second family is the cut target
SLOPE_MARGIN = -0.03         # mean paired slope difference must be at most this (log units per family)
POWER_AT = -0.08             # a negative witness needs power >= POWER_MIN against this effect
POWER_MIN = 0.8
CUT_MARGIN = math.log(1.10)  # mean cut effect must be at least this
CENSOR_LIMIT = 0.5           # more than half capped, or more than half passed at the first probe: unresolved
FIRST_PROBE = 5
ALPHA = 0.05
MEASURED = ('measured', 'mastery')
SIMS = 2000


def _f(column: str):
    return math.log1p if column == 'asks' else (lambda v: math.log(max(v, 1e-9)))  # asks can be zero


def residuals(lives: dict, column: str = 'ticks') -> dict:
    """log C per (seed, position) minus that family's mean over the world's lives (family fixed
    effect: every family appears at several positions across the Latin-square rows)."""
    f, by_fam = _f(column), {}
    for life in lives.values():
        for c in life['costs']:
            if c['mode'] in MEASURED:
                by_fam.setdefault(c['family'], []).append(f(c[column]))
    mean = {fam: float(np.mean(v)) for fam, v in by_fam.items()}
    return {s: [(k, f(c[column]) - mean[c['family']]) for k, c in enumerate(life['costs'], start=1)
                if c['mode'] in MEASURED] for s, life in lives.items()}


def slope(rows: list[tuple]) -> float:
    k, y = (np.array(v, dtype=float) for v in zip(*rows))
    return float(np.polyfit(k, y, 1)[0])


def sign_flip_p(d: list[float]) -> float:
    """One-sided exact sign-flip permutation p for mean(d) < 0."""
    d = np.asarray(d, dtype=float)
    obs = d.mean()
    flips = [np.mean(d * np.array(s)) for s in itertools.product((1, -1), repeat=len(d))]
    return float(np.mean([f <= obs + 1e-12 for f in flips]))


def passes(d: list[float], extended: bool) -> bool:
    return sign_flip_p(d) <= ALPHA and float(np.mean(d)) <= SLOPE_MARGIN and (extended or all(x < 0 for x in d))


def power(effect: float, sigma: float, n_seeds: int, k: int, extended: bool = False, seed: int = 0) -> float:
    """Monte Carlo power of the frozen pass rule: per seed and world, residual log costs over k
    positions with noise ``sigma``; the shared world's slope is lower by ``effect``."""
    rng, ks, hits = np.random.default_rng(seed), np.arange(1, k + 1), 0
    for _ in range(SIMS):
        d = [np.polyfit(ks, effect * ks + rng.normal(0, sigma, k), 1)[0] - np.polyfit(ks, rng.normal(0, sigma, k), 1)[0]
             for _ in range(n_seeds)]
        hits += passes(d, extended)
    return hits / SIMS


def unresolved(lives: list[dict]) -> dict:
    rows = [c for life in lives for c in life['costs'] if c['mode'] in MEASURED]
    n = max(1, len(rows))
    return {'capped': sum(c['censored'] for c in rows) / n,
            'first_probe': sum((not c['censored']) and c['ticks'] <= FIRST_PROBE for c in rows) / n}


def slope_verdict(shared: dict, private: dict, column: str = 'ticks', extended: bool = False) -> dict:
    seeds = sorted(set(shared) & set(private))
    rs, rp = residuals({s: shared[s] for s in seeds}, column), residuals({s: private[s] for s in seeds}, column)
    d = [slope(rs[s]) - slope(rp[s]) for s in seeds]
    k = len(rs[seeds[0]])
    resid = [y - (np.polyval(np.polyfit(*zip(*r), 1), x)) for r in list(rs.values()) + list(rp.values()) for x, y in r]
    n_fam = len({c['family'] for w in (shared, private) for s in seeds for c in w[s]['costs'] if c['mode'] in MEASURED})
    dof = len(resid) - 2 * (n_fam + 2 * len(seeds) - 1)  # per world: family means, and a line per seed
    sigma = math.sqrt(sum(r * r for r in resid) / dof) if dof > 0 else float('nan')  # integrator review: no ddof=1
    pw = power(POWER_AT, sigma, len(seeds), k, extended)
    mde = next((e for e in np.arange(0.02, 0.41, 0.02) if power(-e, sigma, len(seeds), k, extended) >= POWER_MIN), None)
    unres = {'shared': unresolved([shared[s] for s in seeds]), 'private': unresolved([private[s] for s in seeds])}
    neg, mean = sum(x < 0 for x in d), float(np.mean(d))
    flat = all(len({c[column] for c in w[s]['costs'] if c['mode'] in MEASURED}) == 1
               for w in (shared, private) for s in seeds)
    if flat:
        verdict = 'no_data'      # e.g. no questions asked in any life: nothing to compare
    elif max(max(u.values()) for u in unres.values()) > CENSOR_LIMIT:
        verdict = 'unresolved'
    elif passes(d, extended):
        verdict = 'pass'
    elif not extended and mean < 0 and neg >= len(d) / 2:
        verdict = 'extend'       # one limited continuation: +3 seeds (Latin-square rows), extended rule decides
    elif mean >= 0 and pw >= POWER_MIN:
        verdict = 'negative'     # no effect, and the design would have seen POWER_AT
    else:
        verdict = 'not_detected'
    return {'column': column, 'seeds': seeds, 'diff': d, 'negative_seeds': neg, 'mean': mean,
            'p': sign_flip_p(d), 'sigma': sigma, 'power_at': {POWER_AT: pw}, 'mde': None if mde is None else float(mde),
            'unresolved': unres, 'verdict': verdict}


def cut_effect(main: dict, cut: dict) -> tuple[float | None, int]:
    """Mean log-cost rise on successors with at least one component supplied before them only by
    the cut family, minus the rise on successors with none (integrator review: novel counts are
    mostly 0 or 1, a median split is fragile); and the number capped in both arms."""
    succ = list(range(CUT_SEG + 1, min(len(main['costs']), len(cut['costs']))))
    r = {k: math.log(cut['costs'][k]['ticks']) - math.log(main['costs'][k]['ticks']) for k in succ}
    both_capped = sum(main['costs'][k]['censored'] and cut['costs'][k]['censored'] for k in succ)
    hi = [r[k] for k in succ if main['novel'][k] >= 1]
    lo = [r[k] for k in succ if main['novel'][k] == 0]
    return (float(np.mean(hi) - np.mean(lo)) if hi and lo else None), both_capped


def cut_verdict(shared: dict, cut: dict) -> dict:
    res = {s: cut_effect(shared[s], cut[s]) for s in sorted(set(shared) & set(cut))}
    usable = [v for v, _ in res.values() if v is not None]
    pos = sum(v > 0 for v in usable)
    if len(usable) < 4:
        verdict = 'unresolved_split'
    elif pos >= len(usable) - 1 and float(np.mean(usable)) >= CUT_MARGIN:
        verdict = 'pass'
    else:
        verdict = 'not_detected'
    return {'effects': {s: v for s, (v, _) in res.items()}, 'both_capped': {s: b for s, (_, b) in res.items()},
            'usable': len(usable), 'positive': pos, 'mean': float(np.mean(usable)) if usable else None,
            'verdict': verdict}


def engineering_verdict(sv: dict, cv: dict | None) -> str:
    """Map the tests onto the property graph (written before the data)."""
    v = sv['verdict']
    if v == 'unresolved':
        return 'limited continuation once: cap x1.5 if capped, finer probing if passed at the first probe; else blocked on world calibration'
    if v == 'extend':
        return 'limited continuation: +3 seeds once'
    if v == 'no_data':
        return 'no data in this column'
    if v == 'negative':
        return ('R.N02 negative witness for MengLi-N, for effects of at least 8% per family, under these world '
                'conditions only: G25-shared, no budget pressure (unlimited material), passive reading (no public '
                'answering channel, no obligations), fixed 200-tick segments')
    if v == 'not_detected':
        return f"R.N02 not detected (minimum detectable effect {sv['mde']}); no witness either way; eliminated as a construction target this round"
    if cv is None:
        return 'slope passes: run the cut lives'
    if cv['verdict'] == 'unresolved_split':
        return 'slope passes; cut unresolved (fewer than 4 seeds with successors on both sides): R.N02 stays candidate'
    if cv['verdict'] == 'pass':
        return ('R.N02 verified for MengLi-N in G25-shared: some carrier in her depends on having lived the cut '
                'family (recognition by intervention on experience, not located in a component)')
    return ('cheaper-later holds beyond the private control, but no saving is attributed to operations or constants '
            'supplied only by the cut family. Not tested by this design: the layer every shared family has in common '
            '(arithmetic on a dial) and components redundant across families. R.N02 stays candidate')


def load(paths: list[Path]) -> dict:
    lives = {'shared': {}, 'private': {}, 'cut': {}}
    for p in paths:
        d = json.loads(Path(p).read_text(encoding='utf-8'))
        lives[d['world']][d['seed']] = d
    return lives


def main(paths: list[str], extended: bool = False) -> dict:
    lives = load([Path(p) for p in paths])
    sv = {c: slope_verdict(lives['shared'], lives['private'], c, extended) for c in ('ticks', 'secs', 'asks')}
    cv = cut_verdict(lives['shared'], lives['cut']) if lives['cut'] else None
    return {'slope': sv, 'cut': cv, 'verdict': engineering_verdict(sv['ticks'], cv)}


if __name__ == '__main__':
    print(json.dumps(main(sys.argv[1:], extended='--extended' in sys.argv), indent=1, ensure_ascii=False))
