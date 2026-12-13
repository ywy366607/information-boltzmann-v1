import json
from pathlib import Path

import pytest

from scripts.witness.v_gob.production import Step, choose, derive, replies
from scripts.witness.v_gob.requirements import Phase, Stock, one
from scripts.witness.v_gob.generated_credit import certificate, run
from scripts.witness.v_gob.production_report import finance


def test_public_failure_cannot_be_ignored():
    ok = Step('probe', 1, Phase(6, 2), 2, None)
    fail = Step('probe', 1, Phase(6, 2), 0, None)
    assert replies([(ok, one(2, 3)), (fail, one(2, 7))]) == one(3, 9)
    with pytest.raises(ValueError):
        replies([])


def test_shared_producer_once_and_no_free_cycle():
    rules = [Step('produce',1,Phase(5,2),2,lambda x: x+1),
             Step('left',2,Phase(1,1),4,lambda x: 2*x),
             Step('right',2,Phase(1,1),8,lambda x: 3*x),
             Step('cycle',4,Phase(1,1),1,lambda x:x)]
    plans = derive(Stock(12,2), rules)
    assert choose(plans, Stock(0,100)) is None
    assert choose(plans, Stock(1,5)) is None
    stock = Stock(1,6)
    env, trace = choose(plans, stock).run(stock,{1:1})
    assert (env[4],env[8],trace[-1][1]) == (4,6,2)
    assert sum(k=='produce' for k,_ in trace)==1


def test_stale_relation():
    with pytest.raises(ValueError):
        certificate([1,0,-1])


def test_compiled_interventions():
    old = json.loads((Path(__file__).resolve().parents[1]/'results/published/v_gob_edit_cut_20261212.json').read_bytes())
    streams = run()
    assert len(streams)==4
    for s in streams:
        prior = next(c for c in old['cases'] if Path(c['path']).name==s['file'])
        assert s['tight_cuts']==[2,8] and s['known_cuts']==[6,8]
        for u,v in zip(s['comparisons'],prior['comparisons'],strict=True):
            assert (u['origin'],u['first'])==(v['source'],v['first_read'])
            assert abs(u['gain']-v['alpha'])<3e-11


def test_credit_is_not_its_reader():
    wallets = finance()
    low = wallets['22']['total']
    assert (low['expire'],low['can_protect_update'],low['shadow_with_later_reader'])==(521,337,0)
    assert wallets['28']['total']['shadow_with_later_reader'] == 1388
