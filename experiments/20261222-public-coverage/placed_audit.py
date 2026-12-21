"""Public level 1 only. Certificates, never a seed or world dependency. Expires 2026-12-25."""
from hashlib import sha256
from itertools import product
import json
from math import hypot, log2, dist
import time
import psutil
from coverage_report import ROOT, PUBLIC, WIDTHS, DIGEST
from scripts.exam.families import ALNUM, read_registry, apply_relation
from scripts.exam.autocat import family_order

Q = len(ALNUM)
SPEC = "FC7DE88AD8C7D606D6695EE1AE865F107CEF0237D251658F8C88FB24EDF385CC"


def compose(first, second):
    p, k = first
    r, l = second
    return tuple(p[i] for i in r), (k+l) % Q


def algebra(spec, n):
    # Expand only unconditional public definitions for the positive proof.
    p = tuple(range(n))
    kind = spec["type"]
    if kind == "reverse":
        return p[::-1], 0
    if kind == "rotate":
        k = spec["k"] % n
        return p[k:]+p[:k], 0
    if kind == "swap_pairs":
        return tuple((i^1) if (i^1)<n else i for i in p), 0
    if kind == "shift":
        return p, spec["k"] % Q
    if kind == "pipeline":
        g = p, 0
        for child in spec["steps"]:
            g = compose(g, algebra(child,n))
        return g
    assert kind in ("cond","sort")
    return None


def audit(spec, n):
    examples = {x[:n]:apply_relation(spec,x[:n]) for x in
                ("aaaaaa","abcdef","bacdef","1abcde","d1bfec","aaaaa1","fedcba","1bcdef","acbdef","bbbbbb","abbbbb","babbbb","bbaabb")}
    fixed = all(len(y)==n for y in examples.values())
    slots = [[i for i in range(n) if all(x[i]==y[j] for x,y in examples.items())]
             for j in range(n)] if fixed else []
    # Even arbitrary per-output symbol maps require one source per output.
    compatible = [[i for i in range(n) if len({(x[i],y[j]) for x,y in examples.items()})
                   ==len({x[i] for x in examples})] for j in range(n)] if fixed else []
    form = algebra(spec,n)
    if form is None:
        assert not fixed or not all(compatible), (spec,n,compatible)
        if spec["type"]=="sort":
            # Sorted disjoint contiguous blocks in Python character order.
            sizes = [Q//n + int(i<Q%n) for i in range(n)]
            restriction = "sorted alphabet blocks, one per slot"
        elif spec["test"]=="has_digit":
            sizes = [26]*n
            restriction = "letters only, reverse"
        else:
            sizes = [10]+[Q]*(n-1)
            restriction = "first digit, uniform shift"
        indices = list(range(n))
        if sizes[0]==26:
            indices.reverse()
        return dict(A=False,B=False,examples=examples,compatible=compatible,
                    restriction=restriction,restricted_q=sizes,
                    lower=sum(log2(q)*hypot(i-j,1) for j,(i,q) in enumerate(zip(indices,sizes))))
    p,k = form
    assert sorted(p)==list(range(n))
    for x,y in examples.items():
        assert y=="".join(ALNUM[(ALNUM.index(x[i])+k)%Q] for i in p)
    affine = [(a,b) for a,b in product(range(n),repeat=2)
              if all((a+b*j)%n==i for j,i in enumerate(p))]
    assert (k==0)==all(slots)
    upper = sum(dist((i,0),(j,1))*log2(Q) for j,i in enumerate(p))
    # Undo the symbol permutation locally, yielding the independent wire product.
    lower = sum(hypot(p.index(i)-i,1) for i in range(n))*log2(Q)
    assert abs(upper-lower)<1e-9
    return dict(A=k==0,B=bool(affine),form=form,affine=affine,lower=lower,upper=upper)


def main():
    assert sha256(PUBLIC.read_bytes()).hexdigest()==DIGEST and Q==36
    table = {f:[audit(s,n) for n in WIDTHS] for f,s in read_registry(PUBLIC).items()}
    results = {}
    for kind in ("A","B"):
        available = {f:[r["form"] for r in rows] for f,rows in table.items() if all(r[kind] for r in rows)}
        seeds = {}
        for seed in range(1,9):
            order = family_order(str(PUBLIC),seed,10)
            assert set(order)==set(table)
            prior, hits = [], []
            for f in order:
                if f not in available:
                    continue
                for a,b in product(prior,repeat=2):
                    if [compose(x,y) for x,y in zip(available[a],available[b])]==available[f]:
                        hits.append([a,b,f])
                prior.append(f)
            seeds[seed] = dict(order=order,hits=hits)
        opportunities = sum(bool(v["hits"]) for v in seeds.values())
        results[kind] = dict(all_widths=list(available),orders=seeds,seeds_with_chain=opportunities)
        print(kind,list(available),opportunities,sorted({tuple(h) for v in seeds.values() for h in v["hits"]}))
    for n in WIDTHS:
        straight = n*log2(Q)
        assert abs(table["P02"][n-4]["lower"]-straight)<1e-9
        assert apply_relation(read_registry(PUBLIC)["P02"],"a"*n)!="a"*n
    points = [(0,0),(0,.5),(0,1)]
    delta = (sum(dist(x,y) for x,y in zip(points,points[1:]+points[:1]))/2-1)*log2(Q)
    assert delta==0
    proc = psutil.Process()
    cpu = time.process_time()
    peak = proc.memory_info().peak_wset/2**20
    assert cpu<120 and peak<256
    print(cpu,peak)
    data = dict(spec_before_results=SPEC,registry=DIGEST,widths=WIDTHS,table=table,
                results=results,extra_basis_copy_delta=delta,extra_materialized_legs=1,
                pricing_alone=False,advance=False,cpu_seconds_to_check=cpu,peak_MiB_to_check=peak)
    (ROOT/"results/published/s1_placed_audit_20261222.json").write_text(
        json.dumps(data,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
