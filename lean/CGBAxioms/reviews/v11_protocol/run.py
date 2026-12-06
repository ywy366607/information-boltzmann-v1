"""Reproducible isolated protocol test. No network or live tools."""
from pathlib import Path
from random import Random
from statistics import median
import json
import sys
from protocol import Model, Meter, discover, exact_counterexample, words, required_role
from convention import verify_convention

HERE = Path(__file__).resolve().parent

def randomized(seed):
    rng = Random(713137 + seed)
    A = tuple(f"op-{rng.randrange(10000,99999)}" for _ in range(3))
    assert len(set(A)) == 3
    n = 2 + seed % 5
    # A cycle ensures reachable hidden states. Extra switches are random, and
    # emitted observations deliberately share values across distinct states.
    T = {}
    rotate = rng.randrange(3)
    for q in range(n):
        for j,a in enumerate(A):
            nxt = (q+1) % n if j == rotate else rng.randrange(n)
            v = ("empty","same","page")[rng.randrange(3)]
            T[q,a] = nxt, v
    return Model(A,T,n)

def delayed():
    A = ("signal","next","status")
    edge = {(q,a): (q,"empty") for q in range(5) for a in A}
    for q in range(4):
        edge[q,"next"] = q+1,"empty"
        edge[q,"signal"] = 0,"empty"
    edge[4,"status"] = 4,"ready"
    edge[4,"signal"] = 0,"empty"
    return Model(A,edge,5)

def page_backend(path, variant):
    # A real immutable file, read in slices. Per-session cursor is local.
    # Deliberately diverse sandbox wrappers. Learner receives none of this.
    lines = path.read_text(encoding="utf-8").splitlines()[:4]
    if not lines:
        raise ValueError("missing file content")
    A = ("g17","m22","s21")
    def start():
        i, pending = 0, variant == 1
        def step(a):
            nonlocal i,pending
            if a == A[0]:
                if pending:
                    return "empty"
                if 0 <= i < len(lines):
                    return f"len:{len(lines[i])}" if lines[i] else "empty"
                return "empty" if variant != 2 else "end"
            if a == A[1]:
                if pending:
                    pending = False
                elif variant == 2:
                    i = (i+1) % len(lines)
                else:
                    i = min(len(lines),i+1)
                return "ok"
            if a == A[2]:
                if variant == 0:
                    return "ready" if i < len(lines) else "end"
                if variant == 1:
                    return "wait" if pending else "ready" if i < len(lines) else "end"
                return "ready"
            raise ValueError("not on the allowed session interface")
        return step
    return A,start

def external_trace(start,word):
    step = start()
    return tuple(step(a) for a in word)

def one(seed, M, check_depth=5):
    m = Meter(M.alphabet,M.session,150_000)
    r = discover(m,state_cap=M.size,check_depth=check_depth)
    assert r.model is not None and r.status == "bounded", (seed,r)
    witness = exact_counterexample(M,r.model)
    rng = Random(13150 + seed)
    test = [tuple(rng.choices(M.alphabet,k=rng.randrange(11,25))) for _ in range(256)]
    assert all(w not in m.cache for w in test), (seed, "overlap with training")
    good = sum(r.model.trace(w) == M.trace(w) for w in test)
    assert witness is None and good == len(test), (seed,witness,r)
    return {"id":seed,"hidden_states":M.size,"learned_states":r.model.size,
            "paid_actions_plus_sessions":r.cost,"sessions":r.sessions,
            "counterexamples":[list(x) for x in r.counterexamples],"heldout":len(test),
            "heldout_correct":good,"external_exact":witness is None,
            "memo_hits":m.cache_hits},r.model

def file_one(path, seed):
    A,start = page_backend(path,seed)
    m=Meter(A,start,150_000)
    r=discover(m,state_cap=7,check_depth=5)
    assert r.model is not None
    audit = list(words(A,7))
    rng = Random(3030+seed)
    extended = [tuple(rng.choices(A,k=rng.randrange(12,35))) for _ in range(128)]
    assert all(w not in m.cache for w in extended), path
    for w in audit + extended:
        assert external_trace(start,w) == r.model.trace(w), (path,w)
    return {"file":path.name,"learned_states":r.model.size,"paid_actions_plus_sessions":r.cost,
        "bounded_audit":len(audit),"deep_heldout":len(extended),
        "initial_read":start()(A[0]),"counterexamples":[list(x) for x in r.counterexamples]},r.model

def negative():
    visible = Model(("look","advance"),{(0,"look"):(0,"empty"),(0,"advance"):(0,"empty")},1)
    worlds = [("end",visible.session),("waiting",visible.session)]
    results = []
    for hidden,sess in worlds:
        m = Meter(visible.alphabet,sess,2000)
        out = discover(m,state_cap=2,check_depth=4)
        assert out.model is not None
        assert required_role(out.model,"confirm",visible.alphabet) == "defer"
        results.append((hidden,m.cache,out.model))
    assert results[0][1] == results[1][1]
    assert exact_counterexample(results[0][2],results[1][2]) is None
    m = Meter(visible.alphabet,visible.session,1)
    r = discover(m,state_cap=2,check_depth=4)
    assert r.status == "defer:budget" and r.model is None and r.cost <= 1
    try:
        m.trace(("confirm",))
        raise AssertionError("disallowed action reached the endpoint")
    except ValueError:
        pass
    drift = iter(("empty","changed"))
    mm = Meter(visible.alphabet,lambda: lambda _a: next(drift),100)
    mm.trace(("look",))
    try:
        mm.trace(("look","advance"))
        raise AssertionError("non-repeatable observation accepted")
    except ValueError:
        pass
    return {"non_repeatable_prefix":"blocked by consistency check","unidentifiable_worlds":2,"identical_observation_words":len(results[0][1]),
            "unsupported_operation":"defer","insufficient_budget":r.status,
            "outside_allowlist":"blocked before invoking host"}

def lean_fixture(out, M, oracle):
    # Use a frozen post-training automaton. Observation codes are bijective
    # for emitted symbols. A host-free Lean replay verifies the compiled ABI.
    vocab = {x:i for i,x in enumerate(sorted({v for _,v in M.edge.values()}))}
    tab = []
    for (q,a),(target,v) in sorted(M.edge.items()):
        tab.append((q,M.alphabet.index(a),target,vocab[v]))
    rng=Random(31948)
    tests=[]
    for _ in range(64):
        w=tuple(rng.choices(M.alphabet,k=rng.randrange(11,24)))
        tests.append(([M.alphabet.index(a) for a in w],[vocab[v] for v in oracle.trace(w)]))
    Z=lambda xs:"["+",".join(map(str,xs))+"]"
    src="def learnedEdges : List (Int × Int × Int × Int) := ["+",".join(f"({a},{b},{c},{d})" for a,b,c,d in tab)+"]\n"
    src+="def replayExamples : List (List Int × List Int) := ["+",".join(f"({Z(a)},{Z(b)})" for a,b in tests)+"]\n"
    out.write_text(src)

def main():
    sample = []
    d, picked = one(777,delayed(),5)
    assert d["counterexamples"], d
    for i in range(24):
        report,_ = one(i,randomized(i),5)
        sample.append(report)
    root = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[3]
    files = [file_one(root/p,i)[0] for i,p in enumerate(
        ("README.md","lean/CGBAxioms/README.md","lean/CGBAxioms/lake-manifest.json"))]
    result = {"generated_tools":sample,"late_disambiguation":d,"actual_files":files,
        "negative_checks":negative(),"negotiation":verify_convention(),
        "summary":{"exact_audited_transition_systems":len(sample)+1,
                   "heldout_generated_traces":(len(sample)+1)*256,
                   "median_paid_work":median(x["paid_actions_plus_sessions"] for x in sample),
                   "real_files":len(files),
                   "external_file_audit_words":sum(f["bounded_audit"]+f["deep_heldout"] for f in files)}}
    (HERE/"report.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    lean_fixture(HERE/"learned_fields.lean.txt",picked,delayed())
    print(json.dumps(result["summary"],indent=2))
    print(json.dumps({k:result[k] for k in ("late_disambiguation","actual_files","negative_checks","negotiation")},indent=2))

if __name__ == "__main__":
    main()
