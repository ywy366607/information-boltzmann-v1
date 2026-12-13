"""Match direct action domains to the representative policy on its archived inputs."""
import argparse
import json
from collections import Counter
from hashlib import sha256
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from time import perf_counter

from .action_domains import Direct
from .local_audit import Common, Sites, Uses, archive, environment, execution_view, module, size


def compare(uses, rows, ref):
    seed, start, law = (ref[k] for k in ('seed', 'start', 'law'))
    initial = [i for i in range(3) if i != start]
    losses = {t: (start+t//6) % 3 for t in range(6, 48, 6)}
    report = {k: ref[k] for k in ('world', 'seed', 'start', 'law')}
    flows = {}
    for mode in (('local', 'direct') if seed % 2 else ('direct', 'local')):
        args = uses, initial, losses, environment(seed, law, initial)
        if mode == 'local':
            actor = baseline = Common(*args, 'local')
        else:
            actor = direct = Direct(*args)
        start_time = perf_counter()
        flows[mode] = uses.p.play(rows, makers=actor)
        report[mode] = perf_counter()-start_time
    assert flows['local'] == flows['direct'], report
    assert baseline.trails.reopens == direct.relations.reopens == ref['reopens']
    assert len(direct.log) == len(rows) == 48
    work = Counter()
    for old, new, effort, archived in zip(baseline.log, direct.log, direct.work,
                                          ref['steps'], strict=True):
        x, counts = execution_view(old)
        assert [x['before'], len(old['weights']), x['after'], x.pop('retention')] == archived
        assert dict(x, counts=counts) == new, (report, old['t'], x, counts, new)
        actions, leaves, widest, regions = effort
        single = len(old['weights']) * actions
        work.update(reference_scores=single, direct_leaves=leaves, score_regions=regions,
                    shared=int(new['shared']), attempts=int(new['parents'] is not None))
    stats = flows['direct']['stats']
    assert (stats['cert'], stats['cost']) == (ref['cert'], ref['cost'])
    report.update(work, reopens=direct.relations.reopens, cert=stats['cert'], cost=stats['cost'],
                  final=size(direct.relations))
    if max(x['before'] for x in direct.log) == 479:
        report['peak'] = [dict(t=x['t'], before=x['before'], groups=y[1], work=z,
                               parents=x['parents'], receipt=x['receipt'], after=x['after'],
                               counts=sorted(x['counts'].items(), key=lambda p: str(p[0])),
                               keep=x['keep'], split=x['split'], shared=x['shared'])
                          for x, y, z in zip(direct.log, ref['steps'], direct.work, strict=True)
                          if 39 <= x['t'] <= 41]
    return report


def study():
    ref = Path(__file__).resolve().parents[3]/'results/published/v_gob_trails_20261213.json'
    sources = [ref, *sorted(Path(__file__).parent.glob('*.py'))]

    def hashes():
        return {p.name: sha256(p.read_bytes()).hexdigest() for p in sources}

    manifest = hashes()
    archive_rows = json.loads(ref.read_bytes())
    assert len({tuple(x[k] for k in ('world', 'seed', 'law', 'start'))
                for x in archive_rows}) == len(archive_rows) == 720
    results = []
    with archive(module) as m:
        C = m.C
        for world, block in groupby(archive_rows, key=itemgetter('world')):
            uses = Uses(Sites(C, world, (0, 1, 2), grow=True))
            for seed, cases in groupby(block, key=itemgetter('seed')):
                rows = C.run(C.Planner(world, 'cold'), world, 'cold', seed)['rows']
                results.extend(compare(uses, rows, case) for case in cases)
            C.Planner.solve.cache_clear()
            print(world, len(results), flush=True)
    assert len(results) == 720 and manifest == hashes()
    keys = ('cert', 'cost', 'attempts', 'shared', 'reopens', 'local', 'direct',
            'reference_scores', 'direct_leaves', 'score_regions')
    return dict(sources=manifest, totals={k: sum(x[k] for x in results) for k in keys},
                rows=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    out = parser.parse_args().out
    data = study()
    print(data['totals'])
    print(next(x['peak'] for x in data['rows'] if 'peak' in x))
    with out.open('x', encoding='utf8') as f:
        json.dump(data, f, ensure_ascii=False, separators=(',', ':'))
        f.write('\n')
