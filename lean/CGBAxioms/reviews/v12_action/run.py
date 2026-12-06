"""Paired sandbox benchmark with actual file payloads and no remote actions."""
from itertools import permutations, product
from pathlib import Path
from statistics import median
from collections import deque
from dataclasses import asdict
from time import perf_counter
from functools import lru_cache
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v11_protocol"))
from protocol import Model, discover, words, BudgetExhausted
from goal_planner import Reading, Outcome, Sandbox, Finished, CapReached, MinimaxGoal, compile_policy

HERE = Path(__file__).resolve().parent
A = ("p07","p31","p68")
GOALS = ("record:0","record:1","record:2")

def make_flow(spec):
    ordering, gate, consume, wrap = spec
    read, move, inspect = ordering
    machine = {}
    for q in range(5):
        for a in A:
            if a == inspect:
                machine[q,a] = q, ("pending" if q == 4 else "end" if q == 3 else "ready")
            elif a == move:
                nxt = 0 if q == 4 else ((q+1)%3 if wrap else min(3,q+1))
                machine[q,a] = nxt,"ok"
            elif q == 4:
                machine[q,a] = q,"empty"
            elif q == 3:
                machine[q,a] = q,"end"
            else:
                machine[q,a] = ((q+1)%3 if wrap else q+1) if consume else q, GOALS[q]
    return Model(A,machine,5,4 if gate else 0)

SPECS = tuple(product(permutations(A), (False,True), (False,True), (False,True)))
MODELS = tuple(make_flow(x) for x in SPECS)

def backend(spec, data):
    # Independent implementation of the sandbox tool; no planner sees spec here.
    read, move, inspect = spec[0]
    gated, consume, wrap = spec[1:]
    def fresh():
        pending, index = gated,0
        def advance(index):
            return (index+1)%len(data) if wrap else min(index+1,len(data))
        def call(a):
            nonlocal pending,index
            if a == inspect:
                return Reading("pending" if pending else "end" if index == len(data) else "ready")
            if a == move:
                if pending:
                    pending = False
                else:
                    index = advance(index)
                return Reading("ok")
            if a != read:
                raise AssertionError("host received an undeclared operation")
            if pending:
                return Reading("empty")
            if index == len(data):
                return Reading("end")
            answer = Reading(f"record:{index}",data[index])
            if consume:
                index = advance(index)
            return answer
        return call
    return fresh

class EarliestGoalMeter:
    """V11 evidence strategy, with the benefit of stopping on any goal hit."""
    def __init__(self, sandbox):
        self.box = sandbox
        self.alphabet = sandbox.alphabet
        self.cache = {(): ()}
        self.cache_hits = 0

    @property
    def cost(self): return self.box.cost
    @property
    def sessions(self): return self.box.sessions

    def trace(self, w):
        if w in self.cache:
            self.cache_hits += 1
            return self.cache[w]
        try:
            self.box.start()
            out = ()
            for k,a in enumerate(w):
                out += (self.box.act(a),)
                t = w[:k+1]
                if t in self.cache and self.cache[t] != out:
                    raise ValueError("inconsistent prefix")
                self.cache[t] = out
        except CapReached as e:
            raise BudgetExhausted from e
        return out

def path_to(m, goal):
    visited = {m.start}
    todo = deque([(m.start,())])
    while todo:
        s,w = todo.popleft()
        for a in m.alphabet:
            q,label = m.edge[s,a]
            if label == goal:
                return w+(a,)
            if q not in visited:
                visited.add(q)
                todo.append((q,w+(a,)))
    return None

def v11_control(box):
    meter = EarliestGoalMeter(box)
    try:
        r = discover(meter, state_cap=5, check_depth=5)
        if r.model is not None:
            w = path_to(r.model,box.goal)
            if w is not None:
                meter.trace(w)
        return Outcome("defer:protocol-or-goal",box.cost,box.sessions,box.events)
    except Finished as e:
        return Outcome("success",box.cost,box.sessions,box.events,e.reading)
    except BudgetExhausted:
        return Outcome("defer:budget",box.cost,box.sessions,box.events)

@lru_cache
def same_prior_open_loop(goal, depth):
    """Strong fixed-script control: all prior worlds, allow early success."""
    for w in words(A,depth):
        if w and all(goal in m.trace(w) for m in MODELS):
            return w
    return None

def fixed_control(box, depth):
    w = same_prior_open_loop(box.goal,depth)
    if not w:
        return Outcome("defer:no-fixed-plan",0,0,[])
    try:
        box.start()
        for a in w:
            box.act(a)
    except Finished as e:
        return Outcome("success",box.cost,box.sessions,box.events,e.reading)
    except CapReached:
        pass
    return Outcome("defer:no-observed-goal",box.cost,box.sessions,box.events)

def verify_outcome(result, expected, hint):
    assert result.status == "success" and result.reading.payload == expected, (hint,result)
    assert result.paid == sum(a != "<sandbox-reset>" for a,_ in result.trace) + result.started, result
    assert all(a in (*A,"<sandbox-reset>") for a,_ in result.trace)

def first_records(p):
    return tuple(x for x in p.read_text(encoding="utf-8").splitlines() if x.strip())[:3]

def quant(data, controls):
    paired = [(x[controls[0]]["paid"],x[controls[1]]["paid"]) for x in data]
    return {"policy_first":controls[0],"policy_second":controls[1],
       "first_total":sum(x for x,_ in paired),"second_total":sum(y for _,y in paired),
       "first_median":median(x for x,_ in paired),"second_median":median(y for _,y in paired),
       "wins":sum(x<y for x,y in paired),"ties":sum(x==y for x,y in paired),
       "losses":sum(x>y for x,y in paired)}

def negative(planner):
    def surprising():
        return lambda _:Reading("not-predicted-by-any-model")
    r = planner.run(Sandbox(A,surprising,150,planner.goal),9)
    assert r.status=="defer:model-mismatch" and r.paid == 2
    low = planner.run(Sandbox(A,backend(SPECS[0],("a","b","c")),1,planner.goal),9)
    assert low.status=="defer:no-certified-plan" and low.paid==0
    danger = Sandbox(A,lambda:(_ for _ in ()).throw(AssertionError("opened")),150,planner.goal)
    try:
        danger.act("delete document")
    except ValueError: pass
    else: raise AssertionError("outside action not blocked")
    assert danger.cost == danger.sessions == 0
    payloadless = Sandbox(A,lambda:lambda _: Reading(planner.goal),150,planner.goal)
    missing = planner.run(payloadless,9)
    assert missing.status=="defer:missing-goal-payload"
    return {"drift":r.status,"drift_paid":r.paid,"too_little_budget":low.status,
        "outside_scope":"blocked before opening","no_payload":missing.status}

def recover_from_unmodeled_handshake(planner, data):
    # A new read-only protocol has one extra handshake action. The previous
    # adapter cannot explain its first observation. Continue only in the same
    # sandbox budget, using the V11 learner rather than inventing a new effect.
    original = backend(SPECS[9],data)
    def fresh():
        base = original()
        greeted = False
        def op(a):
            nonlocal greeted
            if not greeted:
                greeted = True
                return Reading("calibrating")
            return base(a)
        return op
    box = Sandbox(A,fresh,4096,planner.goal)
    initial = planner.run(box,12)
    assert initial.status == "defer:model-mismatch"
    before = box.cost
    result = v11_control(box)
    assert result.status == "success" and result.reading.payload == data[2], result
    assert result.paid > before
    return {"first_status":initial.status,"initial_cost":before,"combined_cost":result.paid,
            "fallback_status":result.status,"same_budget":result.paid<=box.cap}

def main():
    root=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else HERE.parents[3]
    files=[root/n for n in ("README.md","lean/CGBAxioms/README.md","lean/CGBAxioms/lake-manifest.json")]
    allrows, elapsed=[],{}
    t=perf_counter()
    planners={g:MinimaxGoal(MODELS,A,g) for g in GOALS}
    h=12
    cert={g:next((x for n in range(1,h+1) if (x:=planners[g].plan(planners[g].start_states(),n)) is not None),None) for g in GOALS}
    print("computed minimax",cert,file=sys.stderr,flush=True)
    compiled={g:compile_policy(planners[g],h) for g in GOALS}
    assert all(compiled[g].bound == cert[g][0] for g in GOALS)
    fixed={g:same_prior_open_loop(g,8) for g in GOALS}
    print("computed fixed",fixed,file=sys.stderr,flush=True)
    assert all(v is not None for v in cert.values()), cert
    # If no short fixed plan can cover every variation, compare this coverage explicitly.
    elapsed["one_time_planning_and_fixed_enumeration_sec"]=round(perf_counter()-t,6)
    for file in files:
        print("starting",file.name,file=sys.stderr,flush=True)
        records=first_records(file)
        assert len(records)==3
        for i, spec in enumerate(SPECS):
            for j,g in enumerate(GOALS):
                control = {}
                for name, policy in (
                    ("goal",lambda b:compiled[g].run(b)),
                    ("online_plan",lambda b:planners[g].run(b,h)),
                    ("v11",v11_control),
                    ("fixed",lambda b:fixed_control(b,8))):
                    t=perf_counter()
                    r=policy(Sandbox(A,backend(spec,records),4096,g))
                    elapsed[name]=elapsed.get(name,0) + perf_counter()-t
                    if name != "fixed" or fixed[g] is not None:
                        verify_outcome(r,records[j],(file.name,i,g,name))
                    control[name]=asdict(r)
                    control[name].pop("reading")  # do not export file contents
                assert control["goal"]["trace"] == control["online_plan"]["trace"]
                allrows.append(dict(file=str(file.relative_to(root)),fixture=i,target=g,**control))
    checks=negative(planners[GOALS[2]])
    r={
      "scope":{"cases":len(allrows),"files":len(files),"protocol_variants":len(SPECS),
        "goals":len(GOALS),"prior":"declared 48-variant grammar, no target ID exposed",
        "meter":"one per fresh session and actual action, includes replay", "wall_cpu_sec":elapsed},
      "coverage":{k:sum(row[k]["status"]=="success" for row in allrows) for k in ("goal","online_plan","v11","fixed")},
      "goal_vs_v11":quant(allrows,("goal","v11")),
      "same_prior_fixed":{"max_length":8,"universal_scripts":fixed},
      "minimax_bounds_excluding_initial_open":cert,
      "compiled_policy_nodes":{k:len(v.nodes) for k,v in compiled.items()},
      "negative":checks,
      "unmodeled_recovery":recover_from_unmodeled_handshake(planners[GOALS[2]],first_records(files[0])),
      "details":allrows,
    }
    if r["coverage"]["fixed"] == len(allrows):
        r["goal_vs_fixed"]=quant(allrows,("goal","fixed"))
    (HERE/"report.json").write_text(json.dumps(r,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({k:v for k,v in r.items() if k!="details"},ensure_ascii=False,indent=2))
if __name__=="__main__": main()
