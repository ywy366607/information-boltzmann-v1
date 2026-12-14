"""Historical LC07/09/15/21 cross-route witness, not a runtime policy.
Reuse V21.31 actual receipts and the original threeway finite-change operators.
A future-use-like constant-theta suffix leaves an alternate terminal state.
Check whether this already computed state can seed the ordinary post-use
contrast of the SAME edit at a later issued read. No new external evidence.
"""
from pathlib import Path
from collections import Counter
import argparse, gzip, hashlib, json, sys, zipfile
import numpy as np


def audit(root, archive):
    sys.path.insert(0, str(root/'threeway'))
    import temporal as T
    from assembly import cold_reference, theta_for
    totals=Counter(); reports={}; maxerr=0.; worst=None
    Q=np.zeros((2,0))
    def frozen(r): return np.array(json.loads(r['frozen']['theta']))
    def lifted(S):
        x=T.zero(0); x[:,:,:T.D]=S; return x
    def extend(x, rows, edit):
        for r in rows:
            x=T.apply(x,T.packet(r,Q,theta_for(r,[edit],(1,))))
        return x
    def compare(x,y):
        nonlocal maxerr
        err=float(np.max(np.abs(x-y),initial=0));maxerr=max(maxerr,err)
        assert err<3e-11, err
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if not name.endswith('_merged.json.gz'): continue
            rows=json.loads(gzip.decompress(z.read(name)))['rows']; by={T.num(r):r for r in rows}
            history={0:()}; snaps={0:np.zeros((T.H,T.D,T.D))}; known=[]; edits=[]
            for i,r in enumerate(rows,1):
                assert i==r['event']['version']
                known.append(T.num(r)); history[i]=tuple(sorted(known)); snaps[i]=np.array(r['actual']['S'])
                c=r['credit']
                if c['reason']=='edit':
                    th0=np.array(json.loads(c['theta_before'])); th1=np.array(json.loads(c['theta_after']))
                    edits.append((i,th0,th1))
            count=Counter(); examples=[]
            for v,th0,th1 in edits:
                count['actual_edits']+=1; edit=(v,th1-th0)
                # Exactly one appended, nonempty, frozen post-edit packet.
                # This tests a strict sufficient condition, not all possible transfers.
                if v>=len(rows): count['no_later_settlement']+=1;continue
                r=rows[v]; pre=history[v]; end=history[v+1]
                if not (T.issued(r)==v and end==pre+(T.num(r),) and T.data(r) and np.array_equal(frozen(r),th1)):
                    count['no_serial_frozen_suffix']+=1;continue
                count['eligible_suffixes']+=1
                alt=extend(lifted(snaps[v]),[r],edit)
                end_rows=[by[k] for k in end]
                ref,_=cold_reference(end_rows,[edit],(1,));compare(T.state(alt),ref)
                # Only a real later issued receipt is a candidate new readout.
                targets=sorted((j,x) for j,x in by.items() if T.issued(x)>=v+1 and T.data(x))
                if not targets: count['no_later_read']+=1;continue
                accepted=None; extended=None
                for j,x in targets:
                    cut=T.issued(x); word=history[cut]; rr=[by[k] for k in word]
                    if word[:len(end)]!=end:
                        count['later_prefix_rejects']+=1
                        if worst is None:
                            # Naive append would omit an insertion into the old prefix.
                            if all(np.max(abs(theta_for(y,[edit],(1,))))<=2+1e-12 for y in rr):
                                naive=extend(alt,[by[k] for k in word if k not in end],edit)
                                cold,_=cold_reference(rr,[edit],(1,))
                                worst=dict(flow=Path(name).name,edit=v,reader=j,state_error=float(np.max(abs(T.state(naive)-cold))))
                        continue
                    if any(np.max(abs(theta_for(y,[edit],(1,))))>2+1e-12 for y in rr):
                        count['later_domain_rejects']+=1;continue
                    count['later_compatible_reads']+=1
                    if accepted is None: accepted=(j,x,word,rr)
                    if extended is None and len(word)>len(end): extended=(j,x,word,rr)
                if accepted is None: count['no_compatible_later_read']+=1;continue
                j,x,word,rr=accepted; suffix=[by[k] for k in word[len(end):]]
                resumed=extend(alt,suffix,edit); ref,nb=cold_reference(rr,[edit],(1,))
                compare(T.state(resumed),ref)
                q=x['request']; b=T.data(x)[0]
                factual=T.loss(T.logit(snaps[T.issued(x)],q),b)
                compare(T.sigmoid(T.logit(snaps[T.issued(x)],q)),x['prediction'])
                a=T.loss(T.logit(T.state(resumed),q),b)-factual
                b_ref=T.loss(T.logit(ref,q),b)-factual
                compare(a,b_ref)
                count['first_compatible_later_reads_verified']+=1
                count['cold_packets']+=len(rr); count['resumed_packets']+=len(suffix)
                count['cold_bytes']+=nb; count['resumed_bytes']+=sum(len(T.data(y)) for y in suffix)
                count['positive']+=a>1e-12;count['negative']+=a< -1e-12;count['zero']+=abs(a)<=1e-12
                if len(examples)<2:examples.append(dict(edit=v,donor_end=v+1,reader=j,reader_cut=T.issued(x),cold_packets=len(rr),resumed_packets=len(suffix),gain=a))
                if extended is not None:
                    j,x,word,rr=extended; suffix=[by[k] for k in word[len(end):]]
                    resumed=extend(alt,suffix,edit); ref,nb=cold_reference(rr,[edit],(1,))
                    compare(T.state(resumed),ref)
                    q=x['request']; b=T.data(x)[0]
                    factual=T.loss(T.logit(snaps[T.issued(x)],q),b)
                    compare(T.sigmoid(T.logit(snaps[T.issued(x)],q)),x['prediction'])
                    compare(T.loss(T.logit(T.state(resumed),q),b)-factual,T.loss(T.logit(ref,q),b)-factual)
                    count['strict_extension_verified']+=1
                    count['extension_cold_bytes']+=nb
                    count['extension_resumed_bytes']+=sum(len(T.data(y)) for y in suffix)
                    count['extension_cross_source']+=x['request']['source']!=r['request']['source']
                    count['extension_after_new_edit']+=any(v<ev<=T.issued(x) for ev,_,_ in edits)
            reports[Path(name).name]=dict(counts=dict(count),examples=examples); totals.update(count)
    return dict(archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),scope='historical-only strict one-packet bridge; no wallet or new evidence',totals=dict(totals),max_abs_error=maxerr,late_insertion_negative_control=worst,flows=reports)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    r=audit(a.root,a.root/'inputs/MengLi-V21.31-causal-continuation-delta.zip');a.output.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({k:v for k,v in r.items() if k!='flows'},indent=2))
