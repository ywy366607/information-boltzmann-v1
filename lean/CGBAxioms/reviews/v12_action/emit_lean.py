"""Emit scoped V12 policy tables for independent typed replay in Lean."""
from run import MODELS,A,GOALS
from goal_planner import compile_policy, MinimaxGoal, RESET, RESET_OBS

O=sorted({x for m in MODELS for _,x in m.edge.values()}|{RESET_OBS})
actions=(*A,RESET)
L=lambda xs:"["+",".join(xs)+"]"
tup=lambda *xs:"("+",".join(map(str,xs))+")"

print("import CGBAxioms")
print("namespace CGB.GenerativeCausalDomain.V12.Replay")
print("open V8Change V10")
print("def fixtures : List (Int × List (Int × Int × Int × Int)) := "+L(
    [tup(m.start,L([tup(q,actions.index(a),n,O.index(o)) for (q,a),(n,o) in m.edge.items()])) for m in MODELS]))
print("def policies : List (Int × Nat × List (Int × List (Int × Nat))) := "+L([
    tup(O.index(g),p.bound,L([tup(actions.index(a),L([tup(O.index(o),i) for o,i in kv.items()])) for a,kv in p.nodes]))
    for g in GOALS for p in [compile_policy(MinimaxGoal(MODELS,A,g),12)]]))
print("def resetObs : Int := "+str(O.index(RESET_OBS)))
