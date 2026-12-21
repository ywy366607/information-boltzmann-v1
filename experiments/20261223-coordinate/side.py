"""Level 1 only, public audit. No runtime imports. Expires 2026-12-24."""
from hashlib import sha256
from itertools import product
import json
from math import hypot, log2
from pathlib import Path
import sys
import time
import psutil

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.exam.families import ALNUM, apply_relation, read_registry
from scripts.exam.autocat import family_order

REG = ROOT/"scripts/exam/public_families.json"
PUB = ROOT/"results/published"
OLD = json.loads((PUB/"s1_placed_audit_20261222.json").read_text())
N = (4,5,6)


def run(word,x):
    key, sign, start, depth = word
    a = list(enumerate(x))
    work = 0
    for t in range(depth or len(a)):
        for i in range((start+t)%2,len(a)-1,2):
            left,right = a[i],a[i+1]
            work += 1
            if (left[key] > right[key] if sign==1 else left[key] < right[key]):
                a[i],a[i+1] = right,left
    return "".join(y for _,y in a),work


def prove(word, spec):
    # Position schedules induce fixed permutations. For comparisons on values,
    # thresholding commutes with each min/max; a bad order has a binary witness.
    for n in N:
        if word[0]==0:
            if spec["type"]=="sort":
                return False
            xs = [ALNUM[:n]]
        else:
            xs = map("".join,product("ab",repeat=n))
        if any(run(word,x)[0]!=apply_relation(spec,x) for x in xs):
            return False
    return True


def main():
    assert sha256(REG.read_bytes()).hexdigest()==OLD["registry"]
    registry = read_registry(REG)
    words = list(product((0,1),(1,-1),(0,1),(1,2,3,4,None)))
    result = {}
    for f in ("P06","P09"):
        hits = [w for w in words if prove(w,registry[f])]
        work = lambda w:[run(w,ALNUM[:n])[1] for n in N]
        chosen = min(hits,key=lambda w:sum(work(w)))
        bound = [OLD["table"][f][n-4]["lower"] for n in N]
        result[f] = dict(certificates=hits,chosen=chosen,comparisons=work(chosen),
                         lower=bound,exact=f=="P06")
    covered = OLD["results"]["B"]["all_widths"]+list(result)
    # Only composition of previously certified whole families. For permutations
    # with local shifts, basis input and its constant image identify both factors.
    # Any path containing sort is non-injective and cannot equal another bijection.
    # Any path without sort is injective and cannot equal sort.
    def hits(a,b,f):
        if "P09" in (a,b,f):
            return False
        for n in N:
            for x in ("a"*n,ALNUM[:n]):
                y = apply_relation(registry[b],apply_relation(registry[a],x))
                if y!=apply_relation(registry[f],x):
                    return False
        return True
    chains = {}
    for s in range(1,9):
        order = [f for f in family_order(str(REG),s,10) if f in covered]
        chains[s] = [(a,b,f) for k,f in enumerate(order)
                     for a,b in product(order[:k],repeat=2) if hits(a,b,f)]
    cpu = time.process_time()
    peak = psutil.Process().memory_info().peak_wset/2**20
    assert cpu<120 and peak<256
    data = dict(witnesses=result,orders=chains,previous=OLD["registry"],
                covered=covered,search_size=len(words),widths=N,cpu_s=cpu,peak_mib=peak)
    (PUB/"b_shared_side_20261223.json").write_text(json.dumps(data,indent=2)+"\n")
    print(result,chains,cpu,peak)


if __name__=="__main__":
    main()
