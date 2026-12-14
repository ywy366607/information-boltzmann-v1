"""Paired real-body study of an opt-in LC18/20/21 continuation read.

Run in the repository root:
python -m scripts.witness.lifecore_kernel.paid_substate_study /tmp/paid_substates.json
Add --all to run all nine original contexts (both renewal modes by default).
No changes to the frozen historical study, pricing, grants, or body factory.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from . import future_use as fu, future_use_study as fs, unified_body as ub

BASE = 'af105f1e929569a88989b32f5c6e415d8947728e'


def run_study(output, all_contexts=False):
    rows = []
    with TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        root, _ = fs.unpack(tmp/'unpack')
        rt = fs.unified_body_type(root)
        rt[2].P.torch.set_num_threads(1)
        heldout = []
        for src in fs.SOURCES:
            spec = fs.HELDOUT_SLICES[src]
            data = (fs.ROOT/spec['path']).read_bytes()[spec['start']:spec['end']]
            assert sha256(data).hexdigest() == spec['sha256']
            p = tmp/(src+'.bin'); p.write_bytes(data); heldout.append(p)
        dev = (35, 135, 235) if all_contexts else (35,)
        test = (335, 435, 535) if all_contexts else (335,)
        contexts = [('dev_standard', dev, None, 360, (fs.EN_CORPUS, fs.ZH_CORPUS)),
                    ('dev_tight', dev, 430, 190, (fs.EN_CORPUS, fs.ZH_CORPUS)),
                    ('heldout_tight', test, 430, 190, tuple(heldout))]
        original_solve = fu.solve_renewal_cut
        original_read = fu._read_paid_substate_bound
        for regime, seeds, wallet, grant, corpora in contexts:
            for seed in seeds:
                for mode in ('renewal', 'renewal_once'):
                    results = {}
                    for enabled in (False, True):
                        stats = Counter()
                        def tracker(memo, key, d, lim, meter):
                            before = meter.spent
                            got = original_read(memo, key, d, lim, meter)
                            stats['calls'] += 1
                            stats['hits'] += int(got is not None)
                            stats['probe_work'] += meter.spent-before
                            return got
                        def solver(*args, **kwargs):
                            return original_solve(*args, **dict(kwargs, share_paid_substates=enabled))
                        with patch.object(fu, '_read_paid_substate_bound', tracker), patch.object(ub, 'solve_renewal_cut', solver):
                            res = fs.run(rt, seed, mode, wallet=wallet, grant=grant, corpus_paths=corpora)
                        assert res['counts']['original_duties'] == 6
                        assert not res['program_audit'].get('late_refused_wallet', 0)
                        results['shared' if enabled else 'baseline'] = dict(
                            score=res['realized_score'], cost=res['cost'], completed=res['counts']['completed'],
                            duties=res['counts']['original_duties'], edit=res['edit_term'],
                            work=res['role_costs']['work'], cash=res['role_costs']['cash'],
                            stops=res['stop_kinds'], actions=res['actions'], stream=res['stream'],
                            probes=dict(stats), program_audit=res['program_audit'],
                            formal_cpu_s=res.get('formal_cpu_seconds'), shadow_audit_cpu_s=res.get('shadow_audit_cpu_seconds'),
                        )
                    a,b=results['baseline'],results['shared']
                    delta=b['score']-a['score']
                    decomposition=4*(b['completed']-a['completed'])+(b['edit']-a['edit'])-(b['cost']-a['cost'])/256
                    assert abs(delta-decomposition)<1e-8
                    row=dict(regime=regime,seed=seed,mode=mode,**results,delta_score=delta,
                             delta_cost=b['cost']-a['cost'],delta_completed=b['completed']-a['completed'],
                             delta_work=sum(b['work'].values())-sum(a['work'].values()),
                             first_action_divergence=next((i for i,(x,y) in enumerate(zip(a['actions'],b['actions'])) if x!=y),None))
                    rows.append(row)
                    print(regime,seed,mode,'Δscore',delta,'Δcost',row['delta_cost'],'probes',b['probes'],flush=True)
                    output.parent.mkdir(parents=True,exist_ok=True)
                    output.write_text(json.dumps(dict(base=BASE,complete=False,rows=rows),indent=2)+'\n',encoding='utf-8')
    output.write_text(json.dumps(dict(base=BASE,complete=True,rows=rows),indent=2)+'\n',encoding='utf-8')
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('output',type=Path); p.add_argument('--all',action='store_true')
    args=p.parse_args(); run_study(args.output,args.all)
