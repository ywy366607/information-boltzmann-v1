"""Record a short, provider-free CT on a private copy of a complete v21 boundary."""
import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import fields, is_dataclass
import inspect
import json
import math
from pathlib import Path
import random
import sys

import numpy as np
import torch

from scripts.ib_local import alif_executive, causal_relation_program as relation, causal_use_value as use
from scripts.ib_local import event_world_runtime as event, hnet_chunking, latent_navigation_v3
from scripts.ib_local import navigation_live_witness, past_present_coevolution, shared_unknown_bindings
from scripts.ib_local.life_runtime import load_strict_engine
from scripts.ib_local.unified_world_port import UnifiedWorldPort


def snapshot(x, width, depth=0):
    if isinstance(x, (torch.Tensor, np.ndarray)):
        flat = x.detach().flatten() if isinstance(x, torch.Tensor) else x.ravel()
        vals = flat[:width].tolist()
        return {'shape': list(x.shape), 'dtype': str(x.dtype), 'flat_0': [v if math.isfinite(v) else str(v) for v in vals]}
    if x is None or isinstance(x, (str, int, bool)): return x
    if isinstance(x, float): return x if math.isfinite(x) else str(x)
    if isinstance(x, bytes): return {'bytes': len(x), 'hex_0': x[:width].hex()}
    if depth < 3:
        if is_dataclass(x): x = {f.name: getattr(x, f.name) for f in fields(x)}
        if isinstance(x, dict): return {str(k): snapshot(v, width, depth+1) for k,v in list(x.items())[:16]}
        if isinstance(x, (tuple,list)): return [snapshot(v,width,depth+1) for v in x[:8]]
    return {'type': type(x).__name__}


class Capture:
    def __init__(self, model, width, limit):
        self.width, self.limit = width, limit
        self.targets = {}
        self.names = dict((id(v), k) for k,v in model.named_modules())
        def track(label, fn, args=None, instance=None):
            fn = inspect.unwrap(fn)
            self.targets.setdefault(fn.__code__, []).append((label,args,instance))
        for label,fn,args in [
            ('table',navigation_live_witness.frozen_table_logp,'ids'),
            ('field',past_present_coevolution.PastPresentField.exchange,'layer hidden incoming previous'),
            ('memory',latent_navigation_v3.ExperienceMemory.read_encoded,'latent topk'),
            ('relation',relation.mechanism,'source action kind mother'),('posterior',relation.posterior,'x y query ridge'),
            ('imagine',relation.response_hypotheses,'distribution'),('value',use.utility,'source actions'),
            ('unknown',shared_unknown_bindings.select,'proposal state'),('settle',use.settle,'text_gain slot merged'),
            ('gaze',event.select_input,'budget now'),('send',event.transport_take,'utterance'),
            ('restore',event.restore_reply_context,'pending'),('revision',relation.revise,'state evidence'),
            ('hnet',hnet_chunking.HNetChunker.route,'x') if hasattr(hnet_chunking,'HNetChunker') else ('rhythm',alif_executive.step_neuron,'piece_nll burst_nll short_loss p_rms')]:
            track(label,fn,args.split())
        for name,m in model.named_modules():
            leaf=name.split('.')[-1]; cls=type(m).__name__
            if leaf in ('encoder','long_predictor','mother_from_boundary') and '.' not in name:
                track(leaf,m.forward,None,id(m))
            if cls=='GatedDeltaNetLayer': track('trunk',m.forward,None,id(m))
            if hasattr(m,'route') and 'hnet' in name.lower(): track('hnet',m.route,['x'],id(m))
        self.active={}

    @contextmanager
    def cycle(self):
        self.calls=[]; self.count=Counter(); old=sys.getprofile()
        def observe(f,ev,result):
            if ev not in ('call','return'): return
            choices=self.targets.get(f.f_code)
            if not choices:return
            if ev=='return':
                row=self.active.pop(id(f),None)
                if row is not None:row['out']=snapshot(result,self.width)
                return
            loc=f.f_locals; obj=id(loc.get('self')); module=self.names.get(obj,'')
            for node,args,inst in choices:
                if inst is not None and inst!=obj:continue
                unit=module if node=='trunk' else self.names.get(id(loc.get('layer')),'') if node=='field' else ''
                key=node+('/'+unit if unit else '');self.count[key]+=1
                if self.count[key]>self.limit:break
                keys=args or [k for k in f.f_code.co_varnames[:f.f_code.co_argcount] if k!='self']
                row={'node':node,'unit':unit,'call':self.count[key],'in':{k:(unit if k=='layer' else snapshot(loc[k],self.width)) for k in keys if k in loc and k!='pending'}}
                if node=='restore':row['in']={'action_id':loc['pending']['action_id']}
                self.calls.append(row);self.active[id(f)]=row;break
        sys.setprofile(observe)
        try:yield
        finally:sys.setprofile(old);self.active.clear()


def run(source,work,n,width,limit,control=False):
    work.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1)
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    l=load_strict_engine(source,work,temp_dir=work/'tmp');e=l.engine
    try:
        port=UnifiedWorldPort(e.world,caregiver=None,auto_commit=False);merged=e.world.state_dict();merged.update(getattr(e.world,'retained',None) or {});port.load_state_dict(merged);port.attach_engine(e);ad=port.attach_event_world_v21();e.world=port
        meta=json.loads((source.parent/'last.metadata.json').read_text('utf8'));mom=meta['mother_world']['mother_unified_port']['event_world_v21']['store']['objects']['mother']
        if mom['presence']=='present':port.presence_roster['mother']={k:mom[k] for k in ('label','description')};port.mother_present=True
        ad.sync_objects_from_port();t0=ad.store.clocks.world_time
        trace={'schema':'mengli-ct/1','sha':l.source_sha,'body':l.config['life_identity']['individual_id'],'boundary':l.cycle,'mode':'离线复演 · 无外部服务','width':width,'limit':limit,'cycles':[]}
        cap=Capture(e.model,width,limit)
        for i in range(n):
            ad._now(t0+i+1);port.set_cycle_hint(l.cycle+i+1)
            if not e.alif_executive_state['pending_spike'] and (port.has_pending_interrupt() or port.has_followup_opportunity()):e.alif_executive_state.update(pending_spike=True,external_interrupt=True)
            if control: _,row=alif_executive.step_body(e)
            else:
                with cap.cycle():_,row=alif_executive.step_body(e)
            ew=row.get('event_world',{});ids=ew.get('event_ids',[]);dispatch=ew.get('dispatch',{})
            refs=[{'event':eid,'actions':list(ad.store.events[eid].reply_to_action_ids)} for eid in ids+dispatch.get('produced_event_ids',[])];trace['cycles'].append({'cycle':l.cycle+i+1,'phase':ew.get('phase',row.get('kind')),'links':refs,'calls':[] if control else cap.calls,'counts':{} if control else dict(cap.count),'row':project(row)})
            print('CT',i+1,trace['cycles'][-1]['phase'],flush=True)
        (work/'trace.json').write_text(json.dumps(trace,ensure_ascii=False,allow_nan=False),encoding='utf8')
    finally:e.model._causal_archive.close()


def project(row):
    # Explicit telemetry only: never serialize provider/session/config objects.
    keys='kind mode choice choice_probability utterance_hex self_bytes external_bytes updates metal_g episode_slot episode_merged evidence_available evidence_kind delayed_actor_applied actor_norm wood_policy_tv wood_all_predictions wood_all_bases episodic_read_slots episodic_read_weights habit_logits imagination_offset gradient_norms short_loss long_loss'.split()
    out={k:row[k] for k in keys if k in row};ew=row.get('event_world',{});dispatch=ew.get('dispatch',{}); su=row.get('shared_unknown') or {};cp=row.get('causal_program') or {}
    out.update(action=dispatch.get('action_id'),produced=dispatch.get('produced_event_ids',[]),recipients=ew.get('recipients',[]),consumed=ew.get('event_ids',[]),gaze=(ew.get('attention_decision') or {}).get('selected_object_ids',[]),consumptions=ew.get('consumption_ids',[]),unknown=su.get('identity'),revision=su.get('revision'),roles=cp.get('roles'),pre_question=cp.get('pre_question'))
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path);p.add_argument('work',type=Path)
    p.add_argument('--cycles',type=int,choices=range(1,17),default=4)
    p.add_argument('--values',type=int,choices=range(1,257),default=16)
    p.add_argument('--calls',type=int,choices=range(1,9),default=1)
    p.add_argument('--control',action='store_true')
    a=p.parse_args();run(a.checkpoint,a.work,a.cycles,a.values,a.calls,a.control)
