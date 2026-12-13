"""LC13-16 / LC24: SHA-256 verification, trace audit, and live `Material` test
for the five V21.35 confluence archives in `research/lifecore_assembly/archives/`.
"""
import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
import zipfile

ROOT = Path(__file__).resolve().parents[3]
ARCHIVE_DIR = ROOT / 'research/lifecore_assembly/archives'
MANIFEST = ROOT / 'research/lifecore_assembly/V2135_CONFLUENCE.sha256'


def verify_manifest():
    records = {}
    for line in MANIFEST.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        expected_sha, fname = line.split()
        p = ARCHIVE_DIR / fname
        assert p.exists(), f'missing archive {p}'
        raw = p.read_bytes()
        actual_sha = sha256(raw).hexdigest()
        assert actual_sha == expected_sha, (fname, actual_sha, expected_sha)
        records[fname] = dict(sha256=actual_sha, bytes=len(raw))
    assert len(records) == 5
    return records


def audit_summaries():
    # LC13: paid-plan-regeneration
    with zipfile.ZipFile(ARCHIVE_DIR / 'MengLi-V21.35-paid-plan-regeneration-confluence.zip') as z:
        s13 = json.loads(z.read('research/v2135_plan_regeneration/summary.json').decode('utf-8'))
        c_raw = json.loads(gzip.decompress(z.read('research/v2135_plan_regeneration/190_0_reuse.json.gz')).decode('utf-8'))
    assert len(s13['certificates']) == 7
    by_arm13 = defaultdict(list)
    for row in s13['flows']:
        by_arm13[(row['entry'], row['arm'])].append(row)
    assert sum(r['planfee'] for r in by_arm13[(190, 'cut')]) == 1418
    assert sum(r['planfee'] for r in by_arm13[(190, 'reuse')]) == 392
    lc13 = dict(
        certificates=len(s13['certificates']),
        planfee_190_cut=1418,
        planfee_190_reuse=392,
        flows=len(s13['flows']),
        sample_cost_190_0_reuse=c_raw['result']['audit']['cost'],
    )

    # LC14: policy-validity-region
    with zipfile.ZipFile(ARCHIVE_DIR / 'MengLi-V21.35-policy-validity-region-confluence.zip') as z:
        s14 = json.loads(z.read('research/v2135_policy_region/summary.json').decode('utf-8'))
    agg14 = defaultdict(lambda: dict(done=0, planfee=0, cost=0, maxbytes=0, merged=0, interior_hit=0, full_hit=0))
    for row in s14['flows']:
        g = agg14[(row['entry'], row['arm'])]
        g['done'] += row['done']
        g['planfee'] += row['planfee']
        g['cost'] += row['cost']
        g['maxbytes'] = max(g['maxbytes'], row['maxbytes'])
        g['merged'] += row.get('merged', 0)
        g['interior_hit'] += row.get('interior_hit', 0)
        g['full_hit'] += row.get('full_hit', 0)
    assert agg14[(190, 'merge_only')]['done'] == 50 and agg14[(190, 'merge_only')]['planfee'] == 392
    assert agg14[(190, 'region_cut')]['planfee'] == 2568
    assert agg14[(80, 'merge_only')]['done'] == 45 and agg14[(80, 'region')]['done'] == 44
    lc14 = dict(flows=len(s14['flows']), groups={f'{k[0]}_{k[1]}': v for k, v in agg14.items()})

    # LC15: common-organization-material
    with zipfile.ZipFile(ARCHIVE_DIR / 'MengLi-V21.35-common-organization-material-confluence.zip') as z:
        s15 = json.loads(z.read('research/v2135_common_material/summary.json').decode('utf-8'))
    std15 = s15['standard']
    assert std15['n'] == 128 and std15['done'] == 95
    assert all(row['exact_trace'] for row in s15['flows'] if not row['cut'])
    lesion_row = next(r for r in s15['flows'] if r['cut'] and r['entry'] == 190 and r['seed'] == 0)
    base_row = next(r for r in s15['flows'] if not r['cut'] and r['entry'] == 190 and r['seed'] == 0)
    assert lesion_row['cost'] - base_row['cost'] == 41
    lc15 = dict(standard=std15, lesion_extra_cost_190_0=lesion_row['cost'] - base_row['cost'], flows=len(s15['flows']))

    # LC16: changing-interface & body-world-fit
    with zipfile.ZipFile(ARCHIVE_DIR / 'MengLi-V21.35-changing-interface-confluence.zip') as z:
        s_chg = json.loads(z.read('research/v2135_changing_port/summary.json').decode('utf-8'))['groups']
    with zipfile.ZipFile(ARCHIVE_DIR / 'MengLi-V21.35-body-world-fit-confluence.zip') as z:
        s_fit = json.loads(z.read('research/v2135_fit_confluence/summary.json').decode('utf-8'))['summary']
    assert s_chg['190_adaptive']['done'] == 50 and s_chg['190_fixed']['done'] == 39
    assert s_chg['190_mixed']['cost'] - s_chg['190_adaptive']['cost'] == 2712
    assert s_fit['190_flex']['done'] == 120 and s_fit['190_fixed']['done'] == 96
    lc16 = dict(changing=s_chg, fit=s_fit)

    # Record explicit unbundled upstream historical delta packages referenced in dependencies.sha256 (LC24 honesty)
    unbundled_refs = {}
    for zname in sorted(ARCHIVE_DIR.glob('MengLi-V21.35-*.zip')):
        with zipfile.ZipFile(zname) as z:
            for fn in z.namelist():
                if fn.endswith('dependencies.sha256'):
                    for line in z.read(fn).decode('utf-8').splitlines():
                        parts = line.split()
                        if len(parts) == 2 and any(tag in parts[1] for tag in ('v2135_adaptive_life', 'v2135_long_use', 'v2135_life_cut')):
                            unbundled_refs[parts[1]] = parts[0]

    return dict(lc13=lc13, lc14=lc14, lc15=lc15, lc16=lc16, unbundled_upstream_sha256=unbundled_refs)


def test_archived_material_substrate():
    """Run the archived `Material` + `Organization` + `Step.pull` contract live."""
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for zname in (
            'MengLi-V21.35-paid-plan-regeneration-confluence.zip',
            'MengLi-V21.35-common-organization-material-confluence.zip',
        ):
            with zipfile.ZipFile(ARCHIVE_DIR / zname) as z:
                z.extractall(root)
        paths = [
            str(root / 'research/v2135_common_material'),
            str(root / 'research/v2135_plan_regeneration'),
        ]
        old_path = list(sys.path)
        old_mods = dict(sys.modules)
        sys.path[:0] = paths
        try:
            from material import Material, Organization
            from astra.production import Step
            from astra.requirements import Phase, Stock

            conn = sqlite3.connect(':memory:', isolation_level=None)
            conn.row_factory = sqlite3.Row
            mat = Material(conn)
            calls = []
            step = Step('cert', 1, Phase(10, 4), 0, lambda: calls.append(1) or {'ok': True})
            assert mat.produce(step, Stock(1, 9), Stock(0, 6)) == (False, None)
            assert calls == []
            assert mat.produce(step, Stock(1, 10), Stock(0, 6)) == (True, {'ok': True})
            assert calls == [1]

            org = Organization(
                'plan', 'k0', 'model_a',
                {'known': {'eq': True}, 'belief': {'interval': [250, 750]}},
                0, 100, {'need': 100}, 't1', 1,
            )
            conn.execute('BEGIN IMMEDIATE')
            mat.publish(org)
            conn.commit()
            found = mat.find('plan', 'model_a', {'known': True, 'belief': 500}, Stock(0, 100))
            assert len(found) == 1 and found[0][1] is True
            unaffordable = mat.find('plan', 'model_a', {'known': True, 'belief': 500}, Stock(0, 99))
            assert len(unaffordable) == 1 and unaffordable[0][1] is False
            conn.execute('BEGIN IMMEDIATE')
            mat.release('plan', 'k0')
            conn.commit()
            assert mat.rows('plan') == []
            return dict(material_live_test='ok', bytes_org_len=len(org.content()))
        finally:
            sys.path[:] = old_path
            for name, mod in list(sys.modules.items()):
                file = getattr(mod, '__file__', None)
                if file and Path(file).resolve().is_relative_to(root.resolve()):
                    if name in old_mods:
                        sys.modules[name] = old_mods[name]
                    else:
                        del sys.modules[name]


def run():
    manifest = verify_manifest()
    summaries = audit_summaries()
    mat_check = test_archived_material_substrate()
    return dict(
        schema=1,
        archives=manifest,
        material_check=mat_check,
        summaries=summaries,
        files={Path(__file__).name: sha256(Path(__file__).read_bytes()).hexdigest()},
    )


def main():
    if not __debug__:
        raise RuntimeError('assertions required')
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    out = run()
    print('V2135_AUDIT_OK:', json.dumps(out['material_check']), 'archives=', len(out['archives']))
    with args.output.open('w', encoding='utf-8') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)


if __name__ == '__main__':
    main()
