"""An exact two-bit posterior compared with invalid independent recatalysis.
All numeric outputs are from rational arithmetic; derived beliefs are not receipts.
"""
from fractions import Fraction as F
from itertools import product
import json,sys

def witness():
    e=F(1,10);states=list(product((0,1),repeat=2))
    # Noisy real observations A=0, A xor B=0; independent channel noise.
    joint={s:F(1,4)*(1-e if s[0]==0 else e)*(1-e if s[0]^s[1]==0 else e) for s in states}
    z=sum(joint.values());joint={s:v/z for s,v in joint.items()}
    pA=sum(v for s,v in joint.items() if s[0]==0);pB=sum(v for s,v in joint.items() if s[1]==0)
    # Incorrectly use the derived B marginal together with the same parity receipt
    # as independent new evidence about A. This feeds the original observation back.
    odds=pA/(1-pA);trace=[]
    for _ in range(6):
        odds*=((1-e)*pB+e*(1-pB))/(e*pB+(1-e)*(1-pB))
        trace.append(odds/(1+odds))
    return dict(exact_A=str(pA),exact_B=str(pB),exact_joint={str(k):str(v) for k,v in joint.items()},invalid_reuse_A=[float(x) for x in trace],true_new_receipts=0)
if __name__=='__main__':open(sys.argv[1],'w').write(json.dumps(witness(),sort_keys=True,indent=2)+'\n')
