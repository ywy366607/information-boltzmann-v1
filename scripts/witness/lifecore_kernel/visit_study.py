"""Same-cut visit refinement, cold replay and authentic file-port continuations.

Run with python -B -m scripts.witness.lifecore_kernel.visit_study OUTPUT.json
from the repository root. All shadow evaluations have separate meters and
are excluded from the body's decisions and from its reported cash.
"""
from collections import Counter
from contextlib import contextmanager
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time
from unittest.mock import patch
import argparse
import json

from . import future_use as fu, future_use_study as fs, unified_body as ub
from .strict_budget_partition import ComputeMeter, BudgetExhausted


def signature(plan):
    return (plan['total_value'], plan['chosen_program'].action(), plan['form_choice'],
            sorted(o.origin for o in plan['kept_orgs']), sorted(o.origin for o in plan['released_orgs']),
            plan['verify_sources'], plan['plan_need'], plan['branch_policy'])


@contextmanager
def checked_solver(shadow):
    solve = ub.solve_renewal_cut
    layers = fu._visit_layers
    audit = Counter()
    operations = Counter()
    witnesses = []

    def dense(*args, **kw):
        return layers(*args, **dict(kw, compress=False))

    def check(*args, **kw):
        meter = kw['meter']
        audit['calls'] += 1
        started = process_time()
        try:
            plan = solve(*args, **kw)
        except BudgetExhausted:
            audit['pre_frontier_exit'] += 1
            raise
        finally:
            audit['online_cpu'] += process_time() - started
            audit['solver_cash'] += meter.cash_fee()
            audit['work'] += meter.spent
            operations.update(meter.by_op)
        if meter.exhaustions:
            audit['partial'] += 1
        first = plan['first_offer']
        if first:
            audit['first_funded'] += 1
            assert Fraction(first['value']) <= Fraction(plan['total_value'])
            audit['refined_choice'] += int(first['choice'] != plan['form_choice'])
            audit['refined_action'] += int(first['action'] != list(plan['chosen_program'].action()))
        if shadow:
            # Exactly the same wallet, posterior and public menu. Measure
            # cold, warm and direct-clock values without feeding any back.
            def full(cold):
                inp = list(args)
                if cold:
                    inp[21] = {}
                return solve(*inp, **dict(kw, meter=ComputeMeter(10**7)))
            started = process_time()
            warm = full(False)
            audit['warm_cpu'] += process_time() - started
            cold = full(True) if args[21] else warm
            started = process_time()
            with patch.object(fu, '_visit_layers', dense):
                unrolled = full(True)
            audit['dense_cpu'] += process_time() - started
            assert signature(warm) == signature(cold) == signature(unrolled), args[26]
            audit['same_cut_exact'] += 1
            audit['certificate_hits'] += warm['surv_cert_hits']
            if not meter.exhaustions:
                assert signature(warm) == signature(plan)
            else:
                audit['partial_changed_action'] += int(warm['chosen_program'].action() != plan['chosen_program'].action())
                assert Fraction(plan['total_value']) <= Fraction(warm['total_value'])
            if args[19]:
                once = solve(*args, **dict(kw, revoke_after_use=True, meter=ComputeMeter(10**7)))
                audit['with_cases'] += 1
                audit['below_once_estimate'] += int(Fraction(plan['total_value']) < Fraction(once['total_value']))
                audit['below_once_full'] += int(Fraction(warm['total_value']) < Fraction(once['total_value']))
            if args[26] == 'body:25' or (meter.exhaustions and len(witnesses) < 2):
                witnesses.append(dict(ticket=args[26], first=first, chosen=list(plan['chosen_program'].action()),
                                     full=list(warm['chosen_program'].action()), value=plan['total_value'],
                                     full_value=warm['total_value'], work=meter.spent, quota=meter.quota))
        return plan

    with patch.object(ub, 'solve_renewal_cut', check):
        yield audit, operations, witnesses


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    out = parser.parse_args().output
    if out.exists():
        raise FileExistsError(out)
    baseline = fs.ROOT/'results/published/lifecore_continuation_stage_def_20261214.json'
    old = json.loads(baseline.read_bytes())
    files = [Path(__file__), Path(fu.__file__), Path(ub.__file__), Path(fs.__file__),
             Path(fu.__file__).with_name('joint_public_oracle.py'), fs.EN_CORPUS, fs.ZH_CORPUS, baseline]
    def hashes():
        return {f.relative_to(fs.ROOT).as_posix(): sha256(f.read_bytes()).hexdigest() for f in files}
    report = dict(files=hashes(), reference='9b8e3ae3', runs=[])
    with TemporaryDirectory() as tmp:
        root, _ = fs.unpack(Path(tmp))
        rt = fs.unified_body_type(root)
        rt[2].P.torch.set_num_threads(1)
        slices = []
        for src in fs.SOURCES:
            spec = fs.HELDOUT_SLICES[src]
            data = (fs.ROOT/spec['path']).read_bytes()[spec['start']:spec['end']]
            assert sha256(data).hexdigest() == spec['sha256']
            f = Path(tmp)/src
            f.write_bytes(data)
            slices.append(f)
        for regime in ('dev_standard_runs','dev_tight_runs','heldout_tight_runs'):
            tight = 'tight' in regime
            for ref in old[regime]:
                mode, seed = ref['mode'], ref['seed']
                if mode not in ('never','renewal','renewal_once'):
                    continue
                with checked_solver(mode == 'renewal') as (audit, ops, witnesses):
                    res = fs.run(rt, seed, mode, wallet=430 if tight else None, grant=190 if tight else 360,
                                 corpus_paths=slices if regime.startswith('heldout') else (fs.EN_CORPUS,fs.ZH_CORPUS))
                assert res['counts']['original_duties'] == 6
                assert not res['program_audit'].get('late_refused_wallet', 0)
                if mode == 'never':
                    assert all(res[k] == ref[k] for k in ('actions','stream','cost','realized_score'))
                assert abs(res['realized_score'] - (4*res['counts']['completed']+res['edit_term']-res['cost']/256)) < 1e-9
                result = {k:res[k] for k in ('seed','mode','counts','cost','costs','balance','minimum','actions',
                                               'stream','realized_score','edit_term','program_audit','use_events')}
                result.update(regime=regime,audit=dict(audit),ops=dict(ops),witnesses=witnesses)
                report['runs'].append(result)
                print(regime,seed,mode,res['counts']['completed'],round(res['realized_score'],3),
                      'work', audit['work'], 'exact',audit['same_cut_exact'], flush=True)
        report['stepping_stone'] = fs.audit_stage_e_stepping_stone(rt)
        report['v219'] = fs.audit_v219_dp_oracle(rt)
    assert hashes() == report['files']
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n', encoding='utf8', newline='\n')


if __name__ == '__main__':
    main()
