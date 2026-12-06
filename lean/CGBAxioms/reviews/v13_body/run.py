"""Deterministic body-shadow and decision-layer verification, no live effects."""
from dataclasses import asdict
from fractions import Fraction
from itertools import product
from pathlib import Path
from time import perf_counter
import sys
import json

from body_port import Frame, Offer, admit, bind, gate_checks
from decision import World, Problem, WeightPolicy, ACTIONS, TOOLS, run

HERE=Path(__file__).resolve().parent

def meanings():
    cases={
      "clear": [World("A",False,True,True,True,1)],
      "must-ask": [World(x,False,True,True,True,1) for x in "AB"],
      "tool-knows": [World(x,True,True,True,True,1) for x in "AB"],
      "hide-from-both": [World(x,False,True,True,False,1) for x in "AB"],
      "readability-is-evidence": [World("A",False,True,False,True,3),
                                   World("B",False,False,True,True,2)],
      "only-person-sometimes-replies": [World(x,False,True,True,y,w)
                       for (x,y,w) in (("A",True,3),("B",True,2),("A",False,1),("B",False,1))],
      "mixed-public-clue": [World(x,y,True,True,True,wt)
                       for x,y,wt in (("A",True,4),("A",False,1),("B",True,3),("B",False,1))],
      "confirmed-but-tool-unavailable": [World(x,False,False,False,True,1) for x in "AB"],
    }
    return cases

def capture_frame(problem,s,version=9,budget=50):
    visible=[]
    for a in s.remaining:
        visible.append(Offer(a,"ask" if a=="ask" else "read",problem.prices[a],a))
    for k in ("A","B"):
        visible.append(Offer(f"answer:{k}","answer",0,f"doc:{k}"))
    visible.append(Offer("defer","defer",0,"none"))
    return Frame("candidate-only",version,budget,tuple(visible),s.seen)

def main():
    root=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else HERE.parents[3]
    docs={"A":(root/"README.md").read_text(encoding="utf8"),
          "B":(root/"lean/CGBAxioms/README.md").read_text(encoding="utf8")}
    assert docs["A"] and docs["B"] and docs["A"]!=docs["B"]
    tests=0
    exact_states=0
    largest_weight_layer=0
    novel_signatures=0
    compile_sec=0.0
    totals={m:dict(cost=0,actual=0,defers=0,solved=0,asks=0,reads=0) for m in ("hybrid","only-tools","ask-first")}
    contracts={}
    choices={}
    findings=[]
    ask_prices=(2,5,9,15)
    defers=(12,28)
    for family,ask,penalty in product(meanings(),ask_prices,defers):
        worlds=meanings()[family]
        prices=dict(zip((*TOOLS,"ask"),(3,2,2,ask)))
        p=Problem(worlds,prices,penalty,(*TOOLS,"ask"))
        only=Problem(worlds,prices,penalty,TOOLS)
        t=perf_counter()
        weights=WeightPolicy(p)
        largest_weight_layer=max(largest_weight_layer,len(weights.layers))
        compile_sec += perf_counter()-t
        for s in p.all_consistent_states():
            expected=p.decide(s)[1]
            predicted=weights(s)
            assert predicted==expected
            frame=capture_frame(p,s)
            assert admit(frame,bind(frame,predicted))==admit(frame,bind(frame,expected))
            if predicted.startswith("answer:"):
                assert p.proved_answer(s)==predicted
            exact_states+=1
        assert weights.call_bits((0,)*(weights.n_worlds+6))=="defer"
        novel_signatures+=1
        if ask==5 and penalty==28:
            choices[family]=p.decide(p.initial)[1]
        family_out={k:[] for k in totals}
        for w in worlds:
            tests+=1
            prob=w.weight/sum(x.weight for x in worlds)
            weighted=run(p,w,docs,"hybrid",weights)
            plain=run(p,w,docs,"hybrid")
            assert weighted==plain
            for mode, outcome in (("hybrid",plain),("only-tools",run(only,w,docs,"only-tools")),
                                  ("ask-first",run(p,w,docs,"ask-first"))):
                z=totals[mode]
                z["cost"]+=Fraction(outcome["cost"]*w.weight,sum(x.weight for x in worlds))
                z["actual"]+=Fraction(outcome["interaction"]*w.weight,sum(x.weight for x in worlds))
                z["solved"]+=int(outcome["outcome"]=="solved")
                z["defers"]+=int(outcome["outcome"]!="solved")
                z["asks"]+=sum(a=="ask" for a,_ in outcome["trace"])
                z["reads"]+=sum(a in TOOLS for a,_ in outcome["trace"])
                family_out[mode].append((w.weight,outcome["cost"]))
        expected={k:Fraction(sum(w*x for w,x in obs),sum(w for w,_ in obs)) for k,obs in family_out.items()}
        assert expected["hybrid"] == p.decide(p.initial)[0]
        assert expected["hybrid"]<=min(expected["only-tools"],expected["ask-first"])
        findings.append({"family":family,"ask":ask,"defer_penalty":penalty,
                         "first":p.decide(p.initial)[1],
                         "expected":{k:float(v) for k,v in expected.items()}})
    assert choices["clear"]=="read:A" and choices["must-ask"]=="ask"
    assert choices["tool-knows"]=="catalogue" and choices["hide-from-both"]=="defer"
    assert choices["confirmed-but-tool-unavailable"]=="defer"
    # This offer can be proposed by weights, but authority is always checked after prediction.
    z=Problem(meanings()["must-ask"],{"catalogue":3,"read:A":2,"read:B":2,"ask":5},28,(*TOOLS,"ask"))
    assert WeightPolicy(z)(z.initial)=="ask"
    no_external=Frame("research",1,99,tuple(o for o in capture_frame(z,z.initial).offers if o.kind!="ask"),())
    assert admit(no_external,bind(no_external,WeightPolicy(z)(z.initial)))[0]=="defer:no-proposal"
    # Strict coverage check: raise the same endpoint deferral cost for both
    # arms, preserving priorities, then compare at the same achieved coverage.
    strict={m:{"solved":0,"asks":0,"cost":Fraction(0),"interaction":Fraction(0)}
            for m in ("hybrid","ask-first")}
    for worlds,ask in product(meanings().values(),ask_prices):
        p=Problem(worlds,dict(zip((*TOOLS,"ask"),(3,2,2,ask))),120,(*TOOLS,"ask"))
        for w in worlds:
            pair={m:run(p,w,docs,m) for m in strict}
            assert pair["hybrid"]["outcome"]==pair["ask-first"]["outcome"]
            for mode,z in strict.items():
                outcome=pair[mode]
                z["solved"]+=int(outcome["outcome"]=="solved")
                z["asks"]+=sum(a=="ask" for a,_ in outcome["trace"])
                for k,measure in (("cost","cost"),("interaction","interaction")):
                    z[k]+=Fraction(outcome[measure]*w.weight,sum(x.weight for x in worlds))
    strict={m:{k:float(v) if isinstance(v,Fraction) else v for k,v in z.items()} for m,z in strict.items()}
    gates=gate_checks()
    result={
      "world_outcomes":tests,"scenario_cost_pairs":len(findings),"exact_weight_state_checks":exact_states,
      "max_threshold_units":largest_weight_layer,"unseen_signature_deferrals":novel_signatures,"weight_compile_seconds":compile_sec,
      "policy_choices_at_ask_5_defer_28":choices,
      "totals":{m:{k:float(v) if isinstance(v,Fraction) else v for k,v in z.items()}
                 for m,z in totals.items()},
      "strict_deferral_120":strict,
      "weight_cannot_grant_permission":True,"shadow_gate":gates,"cases":findings}
    (HERE/"report.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k!="cases"},indent=2))
if __name__=="__main__": main()
