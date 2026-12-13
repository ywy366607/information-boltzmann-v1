"""Independent ledger/support replay; no policy optimality assumption."""
import common as C,json,gzip,statistics,hashlib
from pathlib import Path
S=C.S;HERE=Path(__file__).resolve().parent

def replay(f):
    world,mode=f['world'],f['mode'];build,read,grant,permit=C.WORLDS[world];tools=permit and mode in ('tool','joint','myopic','joint_uncoupled');internal=mode in ('internal','joint','myopic','joint_uncoupled');shared=mode!='joint_uncoupled';wallet=4;ids={};org=0;bits=None;lastid=0;tickets=set();certs=0;events=0;catalysts=0;cross=0;born={};minimum=16
    for t,row in enumerate(f['rows']):
        assert row['t']==t and row['entry']==[sorted(ids),org];wallet=min(16,wallet+grant);assert row['opening']==wallet;wallet-=1;possible=set(range(8));ftrue=row['f'];g=row['g'];cue=row['cue'];k=0;done=False
        for j,e in enumerate(row['events']):
            assert not done;typ=e[0];events+=1
            if typ in ('cue','read'):
                _,tick,ver,m,y=e[:5];assert tick not in tickets and ver==t and y==(ftrue&m).bit_count()%2;tickets.add(tick)
                if typ=='cue':assert j==0 and cue==m
                else:
                    k+=1;assert m in (1,2,4) or m in ids;ext=3 if m in (1,2,4) else read;comp=0 if org==m else 2;assert e[5:7]==[ext,comp] and e[8]==ids.get(m,0);wallet-=ext+comp;assert wallet==e[7]
                    if m in ids:cross+=int(born[ids[m]]<t)
                    if org==m:assert bits==tuple((x&m).bit_count()%2 for x in range(8))
                possible={x for x in possible if (x&m).bit_count()%2==y};assert ftrue in possible
            elif typ=='compile':
                k+=1;_,m,parent,fee,r=e;assert internal and m in {*ids,1,2,4,g} and m!=org;expected=1 if shared and org and (org^m) in (1,2,4) else 2;assert fee==expected and parent==(org if expected==1 else 0);wallet-=fee;assert wallet==r;catalysts+=int(expected==1);org=m;bits=tuple((x&m).bit_count()%2 for x in range(8))
            elif typ=='build':
                k+=1;_,m,a,b,i,parents,fee,r=e;assert tools and len(ids)<2 and a!=b and a^b==m and m not in {*ids,1,2,4} and a in {*ids,1,2,4} and b in {*ids,1,2,4};assert parents==[ids.get(a,0),ids.get(b,0)] and i==lastid+1 and fee==build;lastid=i;ids[m]=i;born[i]=t;wallet-=fee;assert wallet==r
            elif typ=='drop':
                k+=1;_,m,i,r=e;assert ids.pop(m)==i and r==wallet
            elif typ=='finish':
                _,keep,o,cert,fee,r=e;assert set(keep)<=ids.keys() and o in (0,org);ys={(x&g).bit_count()%2 for x in possible};expected=next(iter(ys)) if len(ys)==1 else None;assert cert==expected;ok=int(cert is not None);certs+=ok;assert fee==len(keep)+bool(o);wallet=min(16,wallet+ok-fee);assert wallet==r;ids={m:ids[m] for m in keep};org=o;bits=bits if o else None;done=True
            else:raise AssertionError(typ)
            assert wallet>=1 and k<=5;minimum=min(minimum,wallet)
        assert done and wallet==row['wallet'];assert bool(cue)==(row['events'][0][0]=='cue')
    return dict(tasks=len(f['rows']),events=events,tickets=len(tickets),certs=certs,catalysts=catalysts,cross_version=cross,minimum=minimum)

def main():
    total=[];summary={}
    for w in ('rich','scarce'):
        p=HERE/(w+'.json.gz');fs=json.load(gzip.open(p));assert len(fs)==24;summary[w]={}
        for m in C.MODES:
            ss=[C.stats(f) for f in fs if f['mode']==m];summary[w][m]={k:statistics.mean(s[k] for s in ss) for k in ss[0]}
        for f in fs:total.append(replay(f))
        # same exogenous tasks within matched seed
        for seed in range(27200,27204):
            a=[[(r['f'],r['cue'],r['g']) for r in f['rows']] for f in fs if f['seed']==seed];assert all(x==a[0] for x in a)
    out={k:sum(a[k] for a in total) for k in total[0] if k!='minimum'};out['minimum']=min(a['minimum'] for a in total);out['flows']=len(total)
    print(out);(HERE/'summary.json').write_text(json.dumps({'audit':out,'worlds':summary},indent=2))
if __name__=='__main__':main()
