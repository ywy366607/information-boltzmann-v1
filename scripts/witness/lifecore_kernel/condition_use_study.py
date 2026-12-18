"""Native gates only. Observer queries run outside the decision, never feed it."""
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from .change_economy_study import run, unpack, unified_body_type


def arm(runtime, directory, schedule, mode):
    base, *rest = runtime
    cuts = {}
    signatures = {}
    def fingerprint(db):
        h = sha256()
        for table in ('ticket','credit','byte_losses','evidence','medium','chain'):
            for row in db.execute('SELECT * FROM '+table+' ORDER BY rowid'):
                h.update(repr(tuple(row)).encode())
        return h.hexdigest()

    class Trial(base):
        @property
        def condition_cut(self):
            return mode not in ('original','reroute') and super().condition_cut

        def _audit_abstention(self,*args):
            if mode in ('audit','cut_test','pooled','no_learn'):
                return super()._audit_abstention(*args)

        def _price_inquiry(self,history,target,prior,meter,detail,fee):
            if mode=='pooled':
                history=[(o,(*x[:-1],1),u) for o,x,u in history]
                target=(*target[:-1],1)
            return super()._price_inquiry(history,target,prior,meter,detail,fee)

        def _inquiry_menu(self,meter,detail,fee,q):
            menu=super()._inquiry_menu(meter,detail,fee,q)
            if mode=='no_learn':
                from fractions import Fraction
                from .future_use import NativeAction
                if any(a.name=='inspect' for a in menu):
                    return (NativeAction('stop'),NativeAction('inspect',(),Fraction(detail['option'])-fee))
                return (NativeAction('stop'),)
            return menu

        def _recover_declined(self,*args):
            if mode not in ('audit','cut_test','pooled','no_learn'):
                return {}
            method = super()._recover_declined(*args)
            return {} if mode=='cut_test' else method

        def _reopen_read(self):
            return mode != 'cold'

        def _read_menu(self, samples, target, prior, incumbent, settlement, meter, detail):
            if mode in ('migrate','cut_parent') and detail['cut'] >= 14:
                if mode=='cut_parent':
                    prior = {}
                return super()._read_menu(samples, target, prior, incumbent, settlement, meter, detail)
            if mode in ('auto','cut_adopt','audit','cut_test','pooled','no_learn'):
                return super()._read_menu(samples, target, prior, incumbent, settlement, meter, detail)
            from .future_use import refine_read_program, read_label, native_edit_terms, NativeAction

            def historical():
                method, bad = refine_read_program(samples, prior, meter,
                    freeze=bool(prior and mode=='freeze'))
                detail['conflicts'] = bad
                if not method:
                    return ()
                meter.spend(len(method), 'condition_publish')
                detail['program'] = method
                label = read_label(method,target(),meter)
                matches = [(o,u) for o,x,u in samples if read_label(method,x,meter)==label]
                detail.update(label=label,matched=[o for o,_ in matches])
                if len(matches)<2 or min(u for _,u in matches)<0<max(u for _,u in matches):
                    return ()
                net = sum(u for _,u in matches)/len(matches)
                if not net:
                    return ()
                # Independent origins share the same public mark. The fee
                # in net is already paid once, including any refund offset.
                return tuple(NativeAction(term.name,term.steps,
                    256*net+sum(s.phase.debit for s in term.steps) if term.name=='apply' else 0)
                    for term in native_edit_terms(settlement))

            return historical(), {}

        def _conditioned_receipt(self, t, cut, settlement, incumbent):
            outcome = super()._conditioned_receipt(t, cut, settlement, incumbent)
            if outcome != incumbent:
                signatures[t] = dict(history=fingerprint(self.c),wallet=int(self.state()[0]['wallet']),
                                     incumbent=incumbent,choice=outcome)
            return incumbent if mode in ('read_only','cut_adopt') else outcome

        def _select_verification_target(self, arm, applied, shadows, exposed, source, **kw):
            active, counts = super()._select_verification_target(
                arm, applied, shadows, exposed, source, **kw)
            if active and mode=='reroute' and self._current_commit_ctx[0]==schedule['intervene'][0]:
                # Experimental one-cut intervention only. Same producer, no
                # entitlement to observe, no change to the joint gate.
                actual = self._current_commit_ctx[0]
                other = next(e for e in applied if e[0]==schedule['intervene'][1])
                assert other[0]<=exposed and not counts.get(other[0],0)
                assert self._settled_edit_samples(other[2:5],source,paired=True,cut=self._current_commit_ctx[-1])
                signatures[actual]=dict(old=active[0],new=other[0],wallet=int(self.state()[0]['wallet']),
                                        history=fingerprint(self.c))
                active = other
            if active and mode == 'original':
                if 'intervene' in schedule and self._current_commit_ctx[0]==schedule['intervene'][0]:
                    signatures[self._current_commit_ctx[0]]=dict(old=active[0],wallet=int(self.state()[0]['wallet']),
                                                                history=fingerprint(self.c))
                self.audit_origins = [e for e in applied if e[0]<=exposed]
            return active, counts

        def _choose_observation_route(self,ticket,cut,tail,cell,routes,fallback,**kw):
            if mode=='original':
                def origins(key, paired):
                    return [r[2] for r in self._settled_edit_samples(
                        key[:3],key[3],paired=paired,cut=cut)]
                peers = [list(r) for r in self.c.execute(
                    "SELECT edit,edit_prev_cls,edit_dir FROM evidence WHERE status='observed' "
                    "AND joint_partner IS NOT NULL AND cut<=? ORDER BY seq",(cut,))]
                eligible = []
                for v,_,s,c,d,_ in getattr(self,'audit_origins',[]):
                    if self.c.execute("SELECT 1 FROM evidence WHERE edit=? AND status='observed' "
                                      "AND reader_source=?",(v,cell[3])).fetchone():
                        continue
                    support = origins((s,c,d,cell[3]),True)
                    if support:
                        eligible.append([v,support])
                cuts[ticket] = dict(cell=list(cell),prior=peers,
                                    paired=origins(cell,True),ordinary=origins(cell,False),
                                    unobserved_with_support=eligible)
            return super()._choose_observation_route(ticket,cut,tail,cell,routes,fallback,**kw)

    r = run((Trial,*rest),directory,None,schedule['spans'],False,schedule['source'],
            grant=schedule.get('grant'), reopen_after=(1,2,4) if mode=='original' else (1,2,4,13,18))
    with closing(sqlite3.connect(directory/'body')) as db:
        calls = []
        for seq,fee,d in db.execute("SELECT seq,fee,detail FROM lease WHERE kind='post-proof' ORDER BY seq"):
            d=json.loads(d)
            if d.get('role')=='edit':
                calls.append(dict(seq=seq,fee=fee,**{k:d[k] for k in (
                    'ticket','read_domain','origins','parent','program','matched','conflicts',
                    'action','incumbent','aborted','values','by_op','offers','decision','unpriced','search_units','dominated','ceiling','repeats') if k in d}))
        ev=list(db.execute("SELECT reader,edit,cut,status,gain,shapley_gain,joint_partner,joint_gamma "
                           "FROM evidence ORDER BY seq"))
        decisions=list(db.execute("SELECT ticket,reason FROM credit ORDER BY settle_version"))
        loss=db.execute('SELECT SUM(loss),COUNT(*) FROM byte_losses').fetchone()
        observed = [[e[0],e[1],e[5]] for e in ev if e[3]=='observed']
    audit={}
    if mode=='original' and 'arms' in schedule:
        old=schedule['arms']['refine']
        assert old['state_loss']==r['state_loss'] and old['cost']==sum(r['economy']['costs'].values())
        assert old['evidence']==sha256(json.dumps(ev,sort_keys=True).encode()).hexdigest()
        audit={e[0]:cuts[e[0]] for e in ev if e[6] is not None}
        assert not any(a['paired'] for a in audit.values())
    assert not r['economy']['burn']['unreconciled_fee']
    return dict(observed=observed,signatures=signatures,cost=sum(r['economy']['costs'].values()),loss=loss,state_loss=r['state_loss'],
                credit=[x[1] for x in decisions],history=[sha256(json.dumps(e).encode()).hexdigest()
                for e in r['events']],calls=calls,audit=audit)


def publish(directory, target):
    """Validate cuts and retain decision-relevant fields, excluding machine clocks."""
    data, cut, priority = [
        json.loads((directory / ('cond7'+suffix+'.json')).read_text(encoding='utf8'))
        for suffix in ('','cut','prio')]
    for name,r in cut.items():
        live = r['arms']['live']
        for k in ('history','credit','loss','state_loss','cost','calls'):
            assert data[name]['arms']['live'][k]==live[k]
        other=r['arms']['read_only']
        first=next(iter(live['signatures']))
        i=int(first.split(':')[1])-1
        assert live['signatures'][first]==other['signatures'][first]
        assert live['history'][:i]==other['history'][:i]
        assert live['credit'][i]!=other['credit'][i]
    totals={}
    for m in ('original','live','cold','freeze'):
        arms=[r['arms'][m] for r in data.values()]
        totals[m]=dict(fees=sum(x['cost'] for x in arms),
                       loss=sum(x['loss'][0] for x in arms),
                       receipts=sum(len(x['credit']) for x in arms),
                       bytes=sum(x['loss'][1] for x in arms),
                       aborted=sum(c['aborted'] for x in arms for c in x['calls']))
    def compact(a):
        return {k:v for k,v in a.items() if k not in ('history','observed','signatures')}
    outputs=dict(totals=totals,streams={},adoption={},priority={})
    for name,r in data.items():
        outputs['streams'][name]=dict(source=r['source'],spans=r['spans'],
            arms={m:compact(a) for m,a in r['arms'].items()})
    for name,r in cut.items():
        outputs['adoption'][name]={k:{i:v for i,v in a.items() if i not in
            ('history','calls','audit')} for k,a in r['arms'].items()}
    for name,r in priority.items():
        a,b=r['original'],r['reroute']
        t=next(iter(a['signatures']))
        assert all(b['signatures'][t][k]==v for k,v in a['signatures'][t].items())
        outputs['priority'][name]={k:dict(before=v['signatures'][t],cost=v['cost'],
            loss=v['loss'],credit=v['credit'],actual=[e for e in v['observed'] if e[0]==t])
            for k,v in r.items()}
    target.write_bytes((json.dumps(outputs,ensure_ascii=False,indent=1)+'\n').encode())


def inquiry_transfer():
    """Reuse the other frozen 32-ticket files without retuning the read policy."""
    base = Path('results/published/lifecore_condition_use_20261217.json')
    streams = json.loads(base.read_bytes())['streams']
    report = {}
    with TemporaryDirectory() as tmp:
        p = Path(tmp)
        root,_ = unpack(p)
        runtime = unified_body_type(root,share_joint_words=True,native_renewal=True)
        for name in ('v209_metageneration','v2128_live_economy'):
            data = streams[name]
            schedule = dict(source=data['source'], spans=data['spans'], grant=1024)
            result = report[name] = dict(schedule=schedule)
            for mode in ('auto','audit'):
                path = p/(name+mode)
                r = arm(runtime,path,schedule,mode)
                with closing(sqlite3.connect(path/'body')) as db:
                    rows = [json.loads(d) for d, in db.execute(
                        "SELECT detail FROM lease WHERE kind='post-proof' ORDER BY seq")]
                events = [{k:v for k,v in d.items() if k!='step_id'} for d in rows
                          if d.get('role')=='read_audit' or 'challenges' in d]
                result[mode] = dict(events=events,cost=r['cost'],loss=r['loss'],credit=r['credit'])
    base.with_name('lifecore_inquiry_transfer.json').write_bytes(
        (json.dumps(report,indent=1)+'\n').encode())


def audit_study():
    """Same history, no inspection / paid test without use / full use."""
    base = Path('results/published/lifecore_condition_use_20261217.json')
    data = json.loads(base.read_bytes())['streams']['v2133_use_continuation']
    schedule = dict(source=data['source'], spans=data['spans'], grant=1024)
    report = dict(schedule=schedule,sha256=sha256(base.read_bytes()).hexdigest(),arms={})
    with TemporaryDirectory() as tmp:
        p = Path(tmp)
        root,_ = unpack(p)
        runtime = unified_body_type(root,share_joint_words=True,native_renewal=True)
        for mode in ('auto','cut_test','pooled','no_learn','audit'):
            r = arm(runtime,p/mode,schedule,mode)
            events = []
            with closing(sqlite3.connect(p/mode/'body')) as db:
                for seq,fee,raw in db.execute("SELECT seq,fee,detail FROM lease WHERE kind='post-proof' ORDER BY seq"):
                    d=json.loads(raw)
                    if d.get('role')=='read_audit' or 'challenge' in d:
                        d.pop('step_id',None)
                        events.append(dict(seq=seq,fee=fee,**d))
            report['arms'][mode]=dict(events=events,**{k:r[k] for k in ('cost','loss','credit','history')})
    arms=report['arms']
    assert arms['audit']['history'][:21]==arms['cut_test']['history'][:21]
    assert arms['audit']['history'][:11]==arms['auto']['history'][:11]
    base.with_name('lifecore_inquiry_successors.json').write_bytes(
        (json.dumps(report,indent=1)+'\n').encode())


def turnover():
    """Replay the frozen seven public schedules. No archived label enters the body."""
    base = Path('results/published/lifecore_condition_use_20261217.json')
    streams = json.loads(base.read_text(encoding='utf8'))['streams']
    output = dict(source=base.name, sha256=sha256(base.read_bytes()).hexdigest(), streams={})
    with TemporaryDirectory() as tmp:
        p = Path(tmp)
        root, _ = unpack(p)
        runtime = unified_body_type(root, share_joint_words=True, native_renewal=True)
        for name, data in streams.items():
            schedule = dict(source=data['source'], spans=data['spans'])
            if name.startswith('v2'):
                schedule['grant'] = 1024
            result = arm(runtime, p/name, schedule, 'auto')
            print(name, result['cost'], result['loss'], flush=True)
            output['streams'][name] = result
    base.with_name('lifecore_method_turnover_20261217.json').write_bytes(
        (json.dumps(output, ensure_ascii=False, indent=1)+'\n').encode())


def transfer_study():
    base = Path('results/published/lifecore_condition_use_20261217.json')
    streams = json.loads(base.read_text(encoding='utf8'))['streams']
    output = {}
    with TemporaryDirectory() as tmp:
        p = Path(tmp)
        root, _ = unpack(p)
        runtime = unified_body_type(root, share_joint_words=True, native_renewal=True)
        for name in ('transfer','v2133_use_continuation','independent'):
            data = streams[name]
            schedule = dict(source=data['source'], spans=data['spans'])
            modes = ('migrate','cut_parent')
            prefix = 14
            if name.startswith('v2'):
                schedule['grant'] = 1024
            if name=='independent':
                schedule['spans'] += [8,16,24]*4
                modes, prefix = ('auto','original'), 17
            a,b = [arm(runtime,p/(name+m),schedule,m) for m in modes]
            assert a['history'][:prefix] == b['history'][:prefix]
            print(name, a['cost'], b['cost'], flush=True)
            arms = dict(zip(modes,(a,b)))
            if name=='independent':
                cut = arm(runtime,p/'cut_adopt',schedule,'cut_adopt')
                assert cut['signatures']['body:18'] == a['signatures']['body:18']
                assert cut['history'][:17] == a['history'][:17]
                assert cut['credit'][17] != a['credit'][17]
                arms['cut_adopt'] = cut
            output[name] = dict(schedule=schedule, arms=arms)
    base.with_name('lifecore_method_transfer_20261217.json').write_bytes(
        (json.dumps(output, ensure_ascii=False, indent=1)+'\n').encode())


def main():
    with TemporaryDirectory() as tmp:
        p=Path(tmp)
        root,_=unpack(p)
        runtime=unified_body_type(root,share_joint_words=True,native_renewal=True)
        schedules=json.loads(Path('results/published/lifecore_prefix_use_20261217.json').read_text())
        import witness_use as W
        for domain in ('v209_metageneration','v2128_live_economy','v2133_use_continuation'):
            source=domain+'/README.zh.md'
            with (W.HERE.parent/source).open('rb') as f:
                spans=[len(data) for _ in range(32) if (data:=f.readline(24))]
            schedules[domain]=dict(source=source,spans=spans,grant=1024)
        import sys
        followup = '--cut' in sys.argv
        if followup:
            schedules={k:v for k,v in schedules.items() if k in ('v2133_use_continuation','transfer','independent')}
        result={}
        if '--priority' in sys.argv:
            audit=json.loads(Path(sys.argv[sys.argv.index('--priority')+1]).read_text())
            for name,record in audit.items():
                for t,cell in record['arms']['original']['audit'].items():
                    for alt,_ in cell['unobserved_with_support']:
                        case=f'{name}-{t[5:]}-{alt}'
                        schedule=dict(schedules[name],intervene=[t,alt])
                        arms={m:arm(runtime,p/(case+m),schedule,m) for m in ('original','reroute')}
                        a,b=[z['signatures'][t] for z in arms.values()]
                        assert all(a[k]==b[k] for k in a)
                        result[case]=arms
                        print(case,[(m,v['cost'],v['loss']) for m,v in arms.items()],flush=True)
            Path(sys.argv[1]).write_text(json.dumps(result,indent=1)+'\n',encoding='utf8')
            return
        for name,r in schedules.items():
            arms={}
            for mode in (('live','read_only') if followup else ('original','live','cold','freeze')):
                a=arms[mode]=arm(runtime,p/(name+mode),r,mode)
                print(name,mode,a['cost'],len(a['calls']),[(c['ticket'],c['action']) for c in a['calls']
                      if c.get('action') and (c['action']=='apply')!=c['incumbent']],flush=True)
            if followup:
                first=next(iter(arms['live']['signatures']))
                assert arms['live']['signatures'][first]==arms['read_only']['signatures'][first]
                i=int(first.split(':')[1])-1
                assert arms['live']['history'][:i]==arms['read_only']['history'][:i]
                assert arms['live']['credit'][i]!=arms['read_only']['credit'][i]
            result[name]=dict(source=r['source'],spans=r['spans'],arms=arms)
            Path(__import__('sys').argv[1]).write_text(json.dumps(result,indent=1)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
