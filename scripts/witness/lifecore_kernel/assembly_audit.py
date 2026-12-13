"""Reproduce the two assembly cuts without changing the archives or live runtime.

Run as a module in a fresh Python process. Only pinned Git blobs are used as
executable archives. The frozen studies keep their policies, fees and controls.
"""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from .kernel import AffineMacroKernel, RefutationDomain
from ..v_gob import condition_discovery as original
from ..v_gob.condition_study import BASE, test_sealed as replay

ROOT = Path(__file__).resolve().parents[3]
TIP = "6fd9ca7931a2ca28a81a969dc65b9d6f03f44202"
SOURCES = ["da3772a16d1d21d5eb6c7f38d3a09940afeee36b",
           "21c830d224c21b8cdd895114e910750005b9f93f", TIP]


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def blob(path):
    return git("cat-file", "blob", f"{TIP}:{path}")


def unpack(tmp):
    for i, j in zip(SOURCES, SOURCES[1:]):
        assert git("merge-base", i, j).decode().strip() == i
    prefix = "research/lifecore_assembly/"
    target = tmp / "Lifecore-threeway-assembly"
    hashes = {}
    for line in blob(prefix+"ARCHIVES.sha256").decode().splitlines():
        digest, path = line.split()
        if "threeway" in path:
            data = b"".join(blob(prefix+path+f".part{i:02}") for i in range(8))
        else:
            data = blob(prefix+path)
        assert sha256(data).hexdigest() == digest
        hashes[path] = digest
        if "threeway" in path or "online" in path:
            with ZipFile(BytesIO(data)) as z:
                dest = tmp if "threeway" in path else target
                for name in z.namelist():
                    assert (dest / name).resolve().is_relative_to(dest.resolve())
                z.extractall(dest)
    for line in (target/"online/manifest.sha256").read_text().splitlines():
        digest, path = line.split()
        assert sha256((target/path).read_bytes()).hexdigest() == digest, path
    return target, hashes


def read_packet(T, row, Q, theta):
    """Change representation. Work in Gemini's factored macro, then lift once
    at the boundary of the ChatGPT program, including requested tangents.
    """
    request = row['request']
    prev = request['prev']
    if theta is None:
        theta = np.asarray(json.loads(row['frozen']['theta']))
    a, b = T.sigmoid(T.BASE + theta)
    macro = None
    for byte in T.data(row):
        step = AffineMacroKernel.from_gdn_step(T.key(request['source'], prev), T.bits(byte), a, b)
        macro = step if macro is None else macro.compose(step)
        prev = byte
    n, d, r = T.N, T.D, Q.shape[1]
    out = T.ident(n * (r + 1)).copy()
    if macro is None:
        return out
    for i in range(r + 1):
        k = n * i
        out[:, :, k:k+d, k:k+d] = macro.A[:, None]
        out[:, :, k+d, k:k+d] = macro.B
    for j, (x, y) in enumerate(Q.T, 1):
        out[:, :, :d, j*n:j*n+d] = (x*macro.dA_alpha() + y*macro.U_beta)[:, None]
        out[:, :, d, j*n:j*n+d] = x*macro.V_alpha + y*macro.W_beta
    return out


def online(root):
    sys.path.insert(0, str(root / 'online'))
    import run
    import assembly
    from audit_online import audit

    run.P.torch.set_num_threads(1)
    T = assembly.T
    packet = T.packet
    stats = Counter()

    def step(row, Q, theta=None):
        stats['program_packets'] += 1
        return read_packet(T, row, Q, theta)

    def discover(trace, bad, verify):
        guard, failed = original.discover(trace, bad, verify)
        equivalent = RefutationDomain((0, 1)).discover_guard(trace, bad, verify)
        assert (guard, failed) == equivalent[:2]
        stats['discovery_calls'] += 1
        return guard, failed

    def execute():
        runs = []
        for schedule in ('sequential', 'reverse'):
            for grant in (512, 256):
                for policy in ('base', 'sham', 'feedback'):
                    summary, trace = run.run(policy, schedule, grant)
                    runs.append(dict(summary=summary, trace=trace))
        return runs

    reference = execute()
    baseline = audit(reference)
    archived = json.loads((root/'online/results.json').read_bytes())
    for old, new in zip(archived, reference, strict=True):
        for field in ('policy', 'schedule', 'grant', 'post', 'edits', 'costs', 'guards', 'kept'):
            assert old['summary'][field] == new['summary'][field], field
        np.testing.assert_allclose(old['summary']['nll'], new['summary']['nll'], atol=3e-11, rtol=0)
    with patch.object(assembly, 'discover', discover), patch.object(T, 'packet', step):
        merged = execute()
    check = audit(merged)
    assert check['totals'] == baseline['totals']
    for one, two in zip(reference, merged, strict=True):
        a, b = one['trace'], two['trace']
        for field in ('credit', 'receipts', 'ledger'):
            assert a[field] == b[field], field
        for x, y in zip(a['post'], b['post'], strict=True):
            u, v = dict(x['detail']), dict(y['detail'])
            for key in ('gain', 'value'):
                if key in u:
                    delta = abs(u.pop(key)-v.pop(key))
                    assert delta < 3e-11
                    stats['max_'+key+'_difference'] = max(stats['max_'+key+'_difference'], delta)
            assert u == v and {**x, 'detail': v} == {**y, 'detail': v}
        # Online uses r=0. Independently compare both tangent directions on the
        # exact issue-frozen tickets. These extra checks earn no online credit.
        versions = {0: np.zeros(2)}
        for rec in a['credit']:
            versions[rec['settle_version']] = np.array(json.loads(rec['theta_after']))
        for ticket, q, reply in a['receipts']:
            row = dict(ticket=ticket, request=q, reply=reply)
            theta = versions[q['version']]
            delta = float(np.max(np.abs(read_packet(T, row, np.eye(2), theta)
                                      - packet(row, np.eye(2), theta))))
            assert delta < 3e-11
            stats['jet_checks'] += 1
            stats['jet_max_error'] = max(stats['jet_max_error'], delta)
    assert stats['discovery_calls'] and stats['program_packets']
    return dict(audit=check, substituted=stats, summary=[
        {k: f['summary'][k] for k in ('schedule','grant','policy','post','cost','nll','edits')}
        for f in merged])


def classify(q, slots, rules):
    """On a public cut, check a single box, then union by continuation.

    All conjunctions stay on Claude's original joint diagram. A gap is
    reported, never filled by one representative or a preferred action.
    """
    from ..v_gob.residual import bind

    join, union, total = q.d.combine, {}, 0
    for guard, effect in rules:
        area = q.root
        for condition, accepted in guard:
            answers = q.answers(bind(condition, slots))
            ok = 0
            for v in accepted:
                ok = join(ok, answers.get(v, 0), '|')
            area = join(area, ok, '&')
            if not area:
                break
        if area == q.root:
            return 'one_box', effect
        union[effect] = join(union.get(effect, 0), area, '|')
        total = join(total, area, '|')
    for effect, area in union.items():
        if area == q.root:
            return 'same_program_union', effect
    return ('conflicting' if total == q.root else 'unsupported'), None


def diagnose(bundle):
    """Prospective read-only classification at the 67 archived misses.

    Only the closing count is conditioned on the later receipt. The proposed
    entrance depends exclusively on the support before issue.
    """
    from ..v_gob.condition_study import REPORT, SOURCE, build, archive, load, module, tup
    from ..v_gob.residual import Unformed, bind

    cases = json.loads(REPORT.read_bytes())['rows']
    packages = json.loads(SOURCE.read_bytes())['methods']
    counts, cuts = Counter(), []
    with archive(module) as m:
        C = m.C
        for world, frozen in bundle['methods'].items():
            programs = dict(tup(frozen[1]))
            library = original.thaw(tup(frozen), load(packages[world])[1][2])
            schedule = {s: C.run(C.Planner(world, 'cold'), world, 'cold', s)['rows']
                        for s in range(27208, 27216)}
            for case in cases:
                if case['world'] != world or case['seed'] not in schedule:
                    continue
                a = build(C, case, 'frozen')
                a.share(*library)
                recorded, enter = {}, a.enter

                def inspect(q, g, cue, cash):
                    try:
                        return enter(q, g, cue, cash)
                    except Unformed:
                        if a.t >= 24 and a.relations.width > 1:
                            key = a.entrance(g, cue, cash)
                            if key in programs:
                                label, result = classify(q, a.live, programs[key])
                                if result is not None:
                                    act, common, split = result
                                    result = (bind(act, a.live) if act else None, common, split)
                                recorded[a.t] = label, result
                        raise

                a.enter = inspect
                a.p.play(schedule[case['seed']], makers=a)
                for t, (label, pred) in recorded.items():
                    x, r = a.log[t], a.records[t]
                    if pred is not None:
                        assert pred == (x['parents'], x['shared'], x['split'])
                    if not x['parents']:
                        continue
                    counts[label] += 1
                    counts['common' if x['shared'] else 'no_common'] += 1
                    counts['reusable_entry'] += pred is not None
                    counts['would_close'] += pred is not None and not r['post_misses']
                    cuts.append(dict(world=world, seed=case['seed'], law=case['law'],
                                     start=case['start'], t=t, hypotheses=x['before'],
                                     common=x['shared'], cover=label, post_hit=not r['post_misses']))
            C.Planner.solve.cache_clear()
    assert len(cuts) == 67, len(cuts)
    return dict(counts=counts, cuts=cuts)


def held_out():
    counts = Counter()

    def compile_with_kernel(rules, entry):
        tree = RefutationDomain().compile_rules(rules, allow_split=entry)
        # Preserve the two non-semantic counters expected by Residual.enter.
        pending, seen = [tree], set()
        while pending:
            node = pending.pop()
            if id(node) in seen:
                continue
            seen.add(id(node))
            node.at, node.use = -1, (None, None, ())
            pending.extend(node.edges.values())
        counts['programs'] += 1
        return tree

    bundle = json.loads((BASE / 'v_gob_condition_guards_20261213.json').read_bytes())
    expected = json.loads((BASE / 'v_gob_condition_discovery_20261213.json').read_bytes())
    with patch.object(original, 'branches', compile_with_kernel):
        facts = replay(bundle)
    for k in ('cases','active','weak_control','forks'):
        assert json.loads(json.dumps(facts[k])) == expected[k], k
    for arm, row in facts['totals'].items():
        recorded = expected['totals'][arm].copy()
        for items in (row, recorded):
            items.pop('play_seconds')
        assert dict(row) == recorded, arm
    assert counts['programs'] > 0
    return dict(missed=diagnose(bundle), compiled=counts, totals=facts['totals'], forks=facts['active'],
                matched_schedules=len(facts['cases']))


def main():
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    files = [Path(__file__), Path(__file__).with_name('kernel.py'), Path(original.__file__),
             BASE/'v_gob_condition_guards_20261213.json', BASE/'v_gob_condition_discovery_20261213.json']
    report = dict(commits=SOURCES,
                  files={p.name: sha256(p.read_bytes()).hexdigest() for p in files})
    with TemporaryDirectory() as tmp:
        root, report['archives'] = unpack(Path(tmp))
        report['online'] = online(root)
    print(report['online']['audit'], flush=True)
    report['held_out'] = held_out()
    print(report['held_out']['totals']['wide'])
    with args.output.open('x', encoding='utf8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)


if __name__ == '__main__':
    main()
