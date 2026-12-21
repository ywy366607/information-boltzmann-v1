"""CPU-only host audit. Expires 2026-12-24. Blind caller passes black boxes in memory."""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import random
from statistics import median
import sys
import time
import psutil
from material import History, Problem, ABC, WIDTHS, kernels, route


def stream(seed,slot,count):
    rng = random.Random(f"material/{seed}/{slot}")
    seen = set()
    while len(seen)<count:
        x = "".join(rng.choices(ABC,k=rng.choice(WIDTHS)))
        if x not in seen:
            seen.add(x)
            yield x


def episode(h,pairs):
    b = Problem(h)
    hits = []
    contacts = wrong = reused = 0
    first = paid = None
    open_prior = (h.outside+1)/(h.total+2)
    for i,(x,y) in enumerate(pairs):
        before = b.uses
        guess,risk = b.quote(x)
        hits.append(guess==y)
        if guess is None:
            contacts += 1
            b.update(x,y)
        elif guess!=y:
            wrong += 1
            b.reject(x,guess)
        else:
            reused += int(before<b.uses)
            b.update(x,guess)
        if first is None and len(hits)>=5 and sum(hits[-5:])>=4:
            first,paid = i+1,contacts
    solved = first is not None
    h.finish(b,solved)
    return dict(qualified=solved,at=first,contacts=paid,spent=contacts,wrong=wrong,
                outside=not b.h,prior=open_prior,available=b.opportunities,
                prior_reads=b.uses,uses_on_hit=reused,tail_hits=sum(hits[96:]))


def matched(kind,boxes,orders):
    data = []
    for seed,order in enumerate(orders,1):
        arms = [History(kind,warm) for warm in (False,True)]
        rows = []
        for slot,f in enumerate(order):
            pairs = [(x,boxes[f](x)) for x in stream(seed,slot,128)]
            cold,warm = [episode(h,pairs) for h in arms]
            rows.append(dict(f=f,cold=cold,warm=warm))
        data.append(dict(seed=seed,rows=rows,work=[dict(h.work) for h in arms]))
    return data


def compatible(kind,answer):
    # Independent sample compatibility only. No new predicate is fitted to the test sample.
    b = Problem(History(kind,False))
    for n in WIDTHS:
        for c in ABC:
            x = c*n
            b.update(x,answer(x))
            if not b.h:
                return False
    for x in stream(0,0,2048):
        b.update(x,answer(x))
        if not b.h:
            return False
    return bool(b.h)


def summary(data,covered):
    rows = [r for d in data for r in d["rows"]]
    exp = [r for r in rows if r["f"] in covered]
    cold = [r["cold"]["contacts"] for r in exp if r["cold"]["qualified"]]
    both = [r for r in rows if r["cold"]["qualified"] and r["warm"]["qualified"]]
    stats = dict(coverage=len(covered),eligible=len(exp),cold_success=len(cold),
                 median=median(cold) if cold else None,
                 orders_using=sum(any(r["warm"]["uses_on_hit"] for r in d["rows"]) for d in data),
                 paired_saved=sum(r["cold"]["contacts"]-r["warm"]["contacts"] for r in both))
    for a in ("cold","warm"):
        stats[a] = {k:sum(r[a][k] for r in rows) for k in
                    ("spent","wrong","qualified","prior_reads","uses_on_hit","tail_hits")}
    return stats


def blind(boxes):
    """Gemini only. Integer-indexed sequence of functions str -> str. Returns totals only."""
    result = {}
    orders = [random.Random(s).sample(range(len(boxes)),len(boxes)) for s in range(1,9)]
    for kind in (1,2,3):
        covered = {i for i,answer in enumerate(boxes) if compatible(kind,answer)}
        result[kind] = summary(matched(kind,boxes,orders),covered)
    return dict(n=len(boxes),sample_only=True,totals=result)


def public(kind):
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0,str(root))
    from scripts.exam.families import read_registry,apply_relation
    from scripts.exam.autocat import family_order
    path = root/"scripts/exam/public_families.json"
    digest = sha256(path.read_bytes()).hexdigest()
    assert digest=="569511408525be96fba246fc32deb0b0e07230d29e2f0b74a8d13b7bb687dcee"
    boxes = {f:lambda x,s=s:apply_relation(s,x) for f,s in read_registry(path).items()}
    orders = [family_order(str(path),s,10) for s in range(1,9)]
    covered = {f for f,fn in boxes.items() if compatible(kind,fn)}
    pub = root/"results/published"
    base = json.loads((pub/"b_shared_side_20261223.json").read_text())
    assert covered==set(base["covered"])
    # Positive inclusion of earlier certified programs. P04 violates length.
    # P10: constants force shift+2; its inverse gives non-monotone wiring.
    assert len(boxes["P04"]("1abc"))!=4
    inv = lambda x:"".join(ABC[(ABC.index(c)-2)%36] for c in boxes["P10"](x))
    assert all(inv(c*4)==c*4 for c in ABC)
    assert inv("0zaa")[1]>inv("azaa")[1]
    data = matched(kind,boxes,orders)
    stats = summary(data,covered)
    passed = (len(covered)>=8 and {"P06","P09"}<=covered and stats["cold_success"]>=.9*stats["eligible"]
              and stats["median"]>=4 and stats["orders_using"]>=2 and stats["paired_saved"]>0
              and stats["warm"]["qualified"]>=stats["cold"]["qualified"]
              and stats["warm"]["wrong"]<=stats["cold"]["wrong"])
    cpu = time.process_time()
    peak = psutil.Process().memory_info().peak_wset/2**20
    assert cpu<300 and peak<512
    out = dict(kind=kind,registry=digest,kernels=len(kernels()),covered=sorted(covered),
               totals=stats,orders=data,cpu_s=cpu,peak_mib=peak,passed=passed,
               source={f:sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
                       for f in ("audit.py","material.py")})
    print(kind,stats,passed,cpu,peak,flush=True)
    (pub/f"material_{kind}_20261224.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    public(int(sys.argv[1]))
