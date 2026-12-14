"""Observe empirical branches after payment without leaking a receipt into the prior.

An extra mark of zero mass leaves the ex ante law unchanged. Its conditional
program tells us what the same finite solver does at this specific realization.
All extra computations are isolated audits, never a source of free actions.
"""
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import argparse
import json

from . import future_use as fu, future_use_study as fs, unified_body as ub
from .strict_budget_partition import ComputeMeter


def replay():
    ref = fs.ROOT/'results/published/lifecore_paid_visits_20261214.json'
    report = json.loads(ref.read_bytes())
    for file, digest in report['files'].items():
        assert sha256((fs.ROOT/file).read_bytes()).hexdigest() == digest
    rows = []
    solve = ub.solve_renewal_cut
    empirical = fu.empirical_postuse_distribution
    packet = None

    def collect(*args, **kw):
        nonlocal packet
        plan = solve(*args, **kw)
        if plan['verify_sources']:
            # Freeze the last public cut before any reading changes the organs.
            packet = (args[:19] + deepcopy(args[19:]), kw.copy(), plan)
        return plan

    def condition(self, f, p, **opts):
        result = sign(self, f, p, **opts)
        bp = (opts.get('verify_policy') or {}).get('branch_policy', {})
        if bp.get('mode') != 'verified_branches':
            return result
        a, kw, plan = packet
        assert f['seed'] == a[26] and not f['formation'].get('verify_skipped')
        src, = plan['verify_sources']
        org, = [o for o in plan['kept_orgs'] if o.payload['source'] == src and
                o.domain['proposal']['eq'] == a[11] and o.domain['direction']['eq'] == a[12]]
        scores = tuple(F(s) for s in org.payload['scores'])
        key = fu.pack(list(map(str, scores)))
        mark = (a[11], a[12], src)

        def extended(samples, prop, dr, s):
            dist, count = empirical(samples, prop, dr, s)
            if (prop, dr, s) == mark and key not in bp['by_scores']:
                assert dist and count
                dist = dist + ((F(0), scores, org.payload['span']),)
            return dist, count

        def full():
            return solve(*a, **dict(kw, meter=ComputeMeter(10**7)))

        base = full()
        with patch.object(fu, 'empirical_postuse_distribution', extended):
            alt = full()
        def terms(plan):
            return (plan['form_choice'], plan['plan_need'], plan['verify_sources'], plan['avail_idx'],
                    sorted(o.origin for o in plan['kept_orgs']))
        assert base['total_value'] == alt['total_value'] and terms(base) == terms(alt)
        same = terms(base) == terms(plan)
        expected = alt['branch_policy'].get('by_scores', {}).get(key)
        if same:
            assert expected is not None
        rows.append(dict(regime=run['regime'], seed=run['seed'], mode=run['mode'], ticket=a[26],
                         origin=org.origin, scores=key, on_support=key in bp['by_scores'],
                         fallback=bp['fallback'], actual=p.action(), same_terms=same,
                         conditional=expected['action'] if expected else None,
                         same_action=(expected['action'] == list(p.action())) if same else None))
        return result

    with TemporaryDirectory() as tmp:
        root, _ = fs.unpack(Path(tmp))
        rt = fs.unified_body_type(root)
        rt[2].P.torch.set_num_threads(1)
        body = rt[0]
        sign = body._sign_program
        slices = []
        for src in fs.SOURCES:
            spec = fs.HELDOUT_SLICES[src]
            data = (fs.ROOT/spec['path']).read_bytes()[spec['start']:spec['end']]
            assert sha256(data).hexdigest() == spec['sha256']
            f = Path(tmp)/src
            f.write_bytes(data)
            slices.append(f)
        with patch.object(ub, 'solve_renewal_cut', collect), patch.object(body, '_sign_program', condition):
            for run in report['runs']:
                n = run['counts'].get('verified', 0)
                if not n:
                    continue
                start = len(rows)
                tight = 'tight' in run['regime']
                paths = slices if run['regime'].startswith('heldout') else (fs.EN_CORPUS, fs.ZH_CORPUS)
                res = fs.run(rt, run['seed'], run['mode'], wallet=430 if tight else None,
                             grant=190 if tight else 360, corpus_paths=paths)
                assert len(rows) - start == n
                for name in ('actions', 'cost', 'stream', 'realized_score'):
                    assert res[name] == run[name], name
                print(run['regime'], run['seed'], run['mode'], len(rows), flush=True)
    return dict(source_sha256=sha256(ref.read_bytes()).hexdigest(), marks=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    out = parser.parse_args().output
    if out.exists():
        raise FileExistsError(out)
    out.write_text(json.dumps(replay(), ensure_ascii=False, indent=2)+'\n', encoding='utf8', newline='\n')
