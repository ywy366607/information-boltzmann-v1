"""Ordinary settled credit. Cut only prefix refinement or only mixed credit."""
import json
import sqlite3
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from .change_economy_study import SCHEDULE, run, unpack, unified_body_type


def measure(runtime, path, spans, source, lesion):
    body, *rest = runtime

    class Control(body):
        refine_word_prefixes = lesion != 'whole'

        def _policy_gain(self, ticket, gain, shapley_gain):
            if lesion == 'single_credit':
                return gain
            return super()._policy_gain(ticket, gain, shapley_gain)

    r = run((Control, *rest), path, None, spans, False, source)
    with closing(sqlite3.connect(path/'body')) as db:
        builds = [(fee, json.loads(raw)) for fee, raw in db.execute(
            "SELECT fee,detail FROM lease WHERE kind='post-build' ORDER BY seq")]
        evidence = list(db.execute(
            "SELECT reader,edit,cut,status,gain,shapley_gain,joint_partner,joint_gamma "
            "FROM evidence ORDER BY seq"))
        calls = [json.loads(d) for (d,) in db.execute(
            "SELECT detail FROM lease WHERE kind='post-proof' ORDER BY seq")]
        policies = list(db.execute("SELECT ticket,reason FROM credit ORDER BY settle_version"))
    joint = [e for e in evidence if e[3]=='observed' and e[6] is not None]
    def digest(x):
        return sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()
    rows = [dict(reader=d['reader'], edit=d['edit'], fee=f, escrow=d['escrow'],
                 comparisons=d['by_op'].get('fork_word_compare',0),
                 packets=d['by_op'].get('rel_pkt_hdr',0)) for f,d in builds if d.get('joint')]
    return dict(cost=sum(r['economy']['costs'].values()), state_loss=r['state_loss'],
                visibility=sum(d.get('by_op',{}).get('prefix_visibility',0) for d in calls),
                choice=[(d.get('ticket'),d.get('action'),d.get('unsupported'),d.get('support'))
                        for d in calls if d.get('role')=='checkpoint'],
                decisions=digest(policies), edits=digest(r['events']), evidence=digest(evidence),
                costs=r['economy']['costs'], joint=rows, observed=joint,
                unsettled=r['economy']['burn']['unreconciled_fee'])


def verify(reports):
    """Verify native equivalence, without requiring a positive economy."""
    for report in reports.values():
        arms = report['arms']
        for arm in arms.values():
            assert arm['unsettled'] == 0
            assert all(j['fee'] <= j['escrow'] for j in arm['joint'])
        for key in ('edits','state_loss','evidence','decisions','choice'):
            assert arms['whole'][key] == arms['refine'][key], key
        assert [(j['reader'],j['edit']) for j in arms['whole']['joint']] == [
            (j['reader'],j['edit']) for j in arms['refine']['joint']]


def main():
    reports = {}
    with TemporaryDirectory() as tmp:
        root,_ = unpack(Path(tmp))
        runtime = unified_body_type(root, share_joint_words=True, native_renewal=True)
        for name, spans, source in (
                ('native', SCHEDULE, 'v219_closure/FINAL_CONTRACT.zh.md'),
                ('repeat', (16,)*10+SCHEDULE, 'v219_closure/FINAL_CONTRACT.zh.md'),
                ('independent', (8,16,24)*6, 'v201_credit/COMMON_INVARIANTS.zh.md'),
                ('transfer', (8,16,24)*4+(24,)*12, 'v206_postuse/README.zh.md')):
            arms = {key: measure(runtime, Path(tmp)/(name+key), spans, source, key)
                    for key in ('whole','refine','single_credit')}
            reports[name] = dict(source=source, spans=spans, arms=arms)
    verify(reports)
    print(json.dumps(reports, indent=2))


if __name__ == '__main__':
    main()
