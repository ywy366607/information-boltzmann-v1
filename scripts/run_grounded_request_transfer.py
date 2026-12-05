"""Private grounded language task. Unseen reader intent; real questions and source passages."""
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
import torch
from torch import nn
from scripts.ib_local.life_runtime import load_strict_engine
from scripts.ib_local.navigation_live_witness import frozen_table_logp


SOURCES=('reader','note')
PAID=(*SOURCES,'search','read')

def sentences(text):
    return [(m.start(),m.end(),m.group()) for m in re.finditer(r'\S.*?(?:[.!?](?=\s|$)|$)',text,re.S)]


def prepare(p):
    spans=sentences(p['context']); chosen=[]; used=set()
    for q in p['qa']:
        i=next((i for i,(lo,hi,_) in enumerate(spans) if lo<=q['answer_start'] and q['answer_start']+len(q['answer'])<=hi),None)
        if i is not None and i not in used:
            chosen.append((q,i));used.add(i)
    return chosen[:2] if len(chosen)>=2 else None


class ObservableSources(nn.Module):
    def __init__(self):
        super().__init__();self.register_buffer('counts',torch.ones(2,2,dtype=torch.int32))

    def learn(self,source,resolves):
        self.counts[SOURCES.index(source),int(resolves)]+=1

    def choose(self,known,page,pending,tried,budget):
        prob=self.counts[:,1].numpy()/self.counts.numpy().sum(1)
        @lru_cache(None)
        def plan(k,b,p,t,n):
            value=(1. if k else .5) if b else 0.; action='answer'
            if n:
                moves=[]
                for i,name in enumerate(SOURCES):
                    if not k and not t&(1<<i):
                        nt=t|(1<<i);moves.append((name,prob[i]*plan(True,b,p,nt,n-1)[0]+(1-prob[i])*plan(False,b,p,nt,n-1)[0]))
                if not b:
                    if p:moves.append(('read',plan(k,True,False,t,n-1)[0]))
                    else:moves.append(('search',plan(k,False,True,t,n-1)[0]))
                for op,v in moves:
                    if v-.08>value+1e-10: value,action=v-.08,op
            return value,action
        return plan(known,page,pending,tried,budget)[1]


STOP=set('what when where which how why who whom did does do is was are were in on of to from for and a an the this that as it by at has had have'.split())
def terms(text):return set(re.findall('[a-z0-9]+',text.lower()))-STOP


@torch.no_grad()
def run(source,task,work):
    tick=time.perf_counter();work.mkdir(parents=True,exist_ok=False)
    raw=task.read_bytes(); material=json.loads(raw)['paragraphs'];material=[(p,prepare(p)) for p in material if prepare(p)]
    split=2*(len(material)//4); history,test=material[:split],material[split:];l=load_strict_engine(source,work,temp_dir=work/'tmp',warm_runtime=False);e=l.engine;m=e.model
    try:
        m.eval();root=e.recurrent.detach().clone()
        def consume(text,state):
            arr=np.frombuffer(text.encode(),np.uint8).copy(); lp=torch.as_tensor(frozen_table_logp(e.table,arr),device=e.device)[None];ids=torch.tensor(arr.astype('int64'),device=e.device)[None]
            for pos in range(0,len(arr),m.max_chunk):
                sl=slice(pos,pos+m.max_chunk);_,state,_,h,_=m.predict_observed(ids[:,sl],state,lp[:,sl],decode=False)
            return state.detach(),m.encoder(h.reshape(-1,m.memory.width)[-1:]).detach()

        def episode(p,choices,who,wanted,stock,teaching,state,policy):
            start=time.perf_counter();qs=[q['question'] for q,_ in choices];title=p['title'].replace('_',' ')
            prompt=f'Find evidence about {title}. I need one of these questions answered: '+ ' Or: '.join(qs)
            state,_=consume(prompt,state);known=None; page=None; pending=stock;tried=0;log=[]; traffic=len(prompt.encode())
            while True:
                op=((*SOURCES,'search','read','answer')[len(log)] if teaching else policy.choose(known is not None,page is not None,pending,tried,4-len(log)))
                if op=='answer':break
                if op in SOURCES:
                    i=SOURCES.index(op);tried|=1<<i
                    utter='Which of the two questions is wanted?' if i==0 else 'Read the request note.'
                    obs=('The request is: '+qs[wanted]) if i==who else 'It does not say which one here.'
                    # Decode the observed content, never consult the private wanted index here.
                    matches=[j for j,q in enumerate(qs) if q in obs];policy.learn(op,bool(matches))
                    if matches:known=matches[0]
                elif op=='search':
                    utter='Look up '+title+'.';pending=True;obs='A page is waiting.'
                elif op=='read' and pending:
                    utter='Read the waiting page.';obs=p['context'];page=obs;pending=False
                else:raise ValueError(op)
                state,_=consume(utter+'\n'+obs,state);traffic+=len((utter+'\n'+obs).encode());log.append(op)
            # Only material that has crossed the boundary can supply a citation.
            picked=-1; native=-1; lex=-1; quote='I do not have supporting evidence.'
            if page is not None:
                q=qs[0 if known is None else known];_,qz=consume(q,state.clone()); spans=sentences(page); w=terms(q);scores=[]
                for _,_,sentence in spans:
                    _,sz=consume(sentence,state.clone()); sw=terms(sentence);overlap=len(w&sw)/max(len(w|sw),1)
                    similarity=torch.nn.functional.cosine_similarity(qz,sz).item();scores.append((overlap,similarity))
                lex=max(range(len(scores)),key=lambda i:scores[i][0]);native=max(range(len(scores)),key=lambda i:scores[i][1]);picked=max(range(len(scores)),key=lambda i:scores[i][0]+.1*scores[i][1]);quote=spans[picked][2]
            state,_=consume(quote,state);traffic+=len(quote.encode()); gold=choices[wanted][1]
            return state,dict(title=title, contacts=len(log),path=log,wire_bytes=traffic,clarified=known==wanted,
                        success=picked==gold,native_citation_correct=native==gold,lexical_citation_correct=lex==gold,
                        quote=quote,question=qs[wanted],pending_at_start=stock,seconds=time.perf_counter()-start)
        arms={};load=time.perf_counter()-tick
        for role in range(2):
            for related in (False,True):
                name=f'{SOURCES[role]}_{"related" if related else "unrelated"}';m.source_predictions=ObservableSources();state=root.clone();trainrows=[];testrows=[]
                for i,(p,cs) in enumerate(history):
                    state,r=episode(p,cs,role if related else role^(i%2),i%2,False,True,state,m.source_predictions);trainrows.append(r)
                for i,(p,cs) in enumerate(test):
                    state,r=episode(p,cs,role,(i//2+role)%2,i%2==0,False,state,m.source_predictions);testrows.append(r)
                arms[name]=dict(history=trainrows,test=testrows)
        return dict(source_sha=l.source_sha,cycle=l.cycle,material_sha=hashlib.sha256(raw).hexdigest(),load_seconds=load,total_seconds=time.perf_counter()-tick,arms=arms)
    finally:m._causal_archive.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('task',type=Path);p.add_argument('work',type=Path);a=p.parse_args();j=run(a.source,a.task,a.work)
    (a.work/'result.json').write_text(json.dumps(j,indent=2),encoding='utf8')
    for name,v in j['arms'].items():print(name,[(r['title'],r['contacts'],r['success']) for r in v['test']],flush=True)
