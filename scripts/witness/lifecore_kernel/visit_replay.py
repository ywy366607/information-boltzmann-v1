"""Revisit frozen public cuts under the pinned previous solver's actual trajectory.

Run from the repository root as a module, passing a new JSON path.
The previous solver alone determines actions, evidence and available money.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output
from tempfile import TemporaryDirectory
from types import ModuleType
import sys
from unittest.mock import patch

from . import future_use as current, future_use_study as fs, unified_body as body
from .strict_budget_partition import ComputeMeter, BudgetExhausted
from .visit_study import signature

BASE = '9b8e3ae3'


def archived_solver():
    name = __package__ + '._archived_visit'
    module = ModuleType(name)
    module.__package__ = __package__
    path = Path(current.__file__).relative_to(fs.ROOT).as_posix()
    src = check_output(['git', 'show', BASE + ':' + path], cwd=fs.ROOT)
    with patch.dict(sys.modules, {name: module}):
        exec(compile(src, path, 'exec'), module.__dict__)
    return module.solve_renewal_cut


def replay():
    prev = archived_solver()
    rows = []
    old = json.loads((fs.ROOT/'results/published/lifecore_continuation_stage_def_20261214.json').read_bytes())

    def watch(*args, **kw):
        meter = kw['meter']

        def run(solve, quota, cold=False, once=False):
            inputs = list(args)
            if cold:
                inputs[21] = {}
            m = ComputeMeter(quota)
            try:
                plan = solve(*inputs, **dict(kw, revoke_after_use=once, meter=m))
            except BudgetExhausted:
                return None, None
            return plan, dict(action=plan['chosen_program'].action(), form=plan['form_choice'],
                              value=plan['total_value'], cash=m.cash_fee(), work=m.spent,
                              hits=plan['surv_cert_hits'], truncated=bool(m.exhaustions))

        if args[19]:
            r = dict(regime=regime, seed=seed, ticket=args[26], quota=meter.quota)
            for label, solve in [('old', prev), ('current', current.solve_renewal_cut)]:
                online, r[label] = run(solve, meter.quota)
                _, r[label+'_cold'] = run(solve, meter.quota, True)
                full, r[label+'_full'] = run(solve, 10**7)
                cold, r[label+'_cold_full'] = run(solve, 10**7, True)
                assert signature(cold) == signature(full)
                _, r[label+'_once'] = run(solve, 10**7, True, True)
                if online and not r[label]['truncated']:
                    assert signature(online) == signature(full)
                if label == 'current' and online:
                    r['first'] = online['first_offer']
            rows.append(r)
        return prev(*args, **kw)

    with patch.object(body, 'solve_renewal_cut', watch), TemporaryDirectory() as tmp:
        root, _ = fs.unpack(Path(tmp))
        rt = fs.unified_body_type(root)
        rt[2].P.torch.set_num_threads(1)
        for regime in ('dev_standard_runs', 'dev_tight_runs', 'heldout_tight_runs'):
            paths = [fs.EN_CORPUS, fs.ZH_CORPUS]
            if regime.startswith('heldout'):
                for i, source in enumerate(fs.SOURCES):
                    spec = fs.HELDOUT_SLICES[source]
                    paths[i] = Path(tmp)/source
                    data = (fs.ROOT/spec['path']).read_bytes()[spec['start']:spec['end']]
                    assert sha256(data).hexdigest() == spec['sha256']
                    paths[i].write_bytes(data)
            for ref in old[regime]:
                if ref['mode'] != 'renewal':
                    continue
                seed = ref['seed']
                tight = 'tight' in regime
                res = fs.run(rt, seed, 'renewal', wallet=430 if tight else None,
                             grant=190 if tight else 360, corpus_paths=paths)
                for name in ('cost','counts','actions','stream','use_events','realized_score'):
                    assert ref[name] == res[name], (name,seed,regime)
                print(regime, seed, len(rows), flush=True)
    return dict(reference=BASE, cuts=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    out = parser.parse_args().output
    if out.exists():
        raise FileExistsError(out)
    out.write_text(json.dumps(replay(), ensure_ascii=False, indent=2)+'\n', encoding='utf8', newline='\n')
