"""Frozen sequential 2h v19a (BudgetedAdamW) -> 2h v19b (CGB-CPD v1) A/B launcher.

Starts both arms from the exact same v18 body checkpoint and an identical
pre-copied snapshot of `mother_notes.md` stored outside `--work`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path('D:/information-boltzmann-v1').resolve()
PYTHON = Path('D:/conda_envs/vox/python.exe')
SOURCE_CKPT = Path('D:/mengli-umwelt-v18-gentle-bilingual-diet-20261126/body/last.pt.gz').resolve()
MOTHER_NOTES_SRC = (PROJECT / 'data/harness/mother_notes.md').resolve()
SHARED_DIR = Path('D:/mengli-v19-shared-notes').resolve()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _git_head() -> str | None:
    try:
        r = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=PROJECT, capture_output=True, text=True, timeout=5, check=True)
        return r.stdout.strip() or None
    except Exception:
        return None


def _run_arm(name: str, cmd: list[str], log_path: Path) -> int:
    print(f'[V19-AB] Launching {name}: {" ".join(cmd)}', flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open('w', encoding='utf-8') as lf:
        proc = subprocess.Popen(
            cmd,
            cwd=PROJECT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding='utf-8',
            errors='replace',
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            lf.write(line)
            lf.flush()
            sys.stdout.write(f'[{name}] {line}')
            sys.stdout.flush()
        rc = proc.wait()
    print(f'[V19-AB] {name} exited with code {rc}', flush=True)
    return rc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--budget-seconds', type=float, default=7200.0)
    parser.add_argument('--eval-every-seconds', type=float, default=1800.0)
    parser.add_argument('--save-every-seconds', type=float, default=600.0)
    args = parser.parse_args()

    if not SOURCE_CKPT.exists():
        raise FileNotFoundError(f'Missing source checkpoint: {SOURCE_CKPT}')
    if not MOTHER_NOTES_SRC.exists():
        raise FileNotFoundError(f'Missing mother_notes snapshot source: {MOTHER_NOTES_SRC}')

    SHARED_DIR.mkdir(parents=True, exist_ok=True)
    notes_a = SHARED_DIR / 'mother_notes_v19a.md'
    notes_b = SHARED_DIR / 'mother_notes_v19b.md'
    shutil.copy2(MOTHER_NOTES_SRC, notes_a)
    shutil.copy2(MOTHER_NOTES_SRC, notes_b)

    notes_src_sha = _sha256(MOTHER_NOTES_SRC)
    notes_a_sha = _sha256(notes_a)
    notes_b_sha = _sha256(notes_b)
    if not (notes_src_sha == notes_a_sha == notes_b_sha):
        raise RuntimeError('Mother notes snapshot SHA mismatch before launch')

    manifest_path = SHARED_DIR / 'ab_manifest.json'
    source_sha = _sha256(SOURCE_CKPT)
    git_head = _git_head()

    report_a = (PROJECT / 'results/published/cgb_v19a_budgeted_2h_20261126.json').resolve()
    report_b = (PROJECT / 'results/published/cgb_v19b_cgb_cpd_2h_20261126.json').resolve()

    common = [
        str(PYTHON), '-u', 'scripts/run_unified_mengli_life.py',
        '--legacy-world',
        '--source', str(SOURCE_CKPT),
        '--budget-seconds', str(args.budget_seconds),
        '--eval-every-seconds', str(args.eval_every_seconds),
        '--save-every-seconds', str(args.save_every_seconds),
        '--mirror-ratio', '0.25',
        '--mother-cooldown', '2',
        '--mother-max-gap', '6',
        '--context-baseline',
        '--encoder-subspace-metric',
        '--encoder-drift-budget', '1e-4',
        '--chinese-corpus', str((PROJECT / 'data/cgb_chinese_gentle_prose_20261126/train.bin').resolve()),
        '--chinese-mix-ratio', '0.18',
        '--chinese-val-file', str((PROJECT / 'data/cgb_chinese_gentle_prose_20261126/validation.bin').resolve()),
        '--dialogue-demo-corpus', str((PROJECT / 'data/cgb_bilingual_dialogue_20261124/dialogues.jsonl').resolve()),
        '--dialogue-demo-ratio', '0.30',
        '--bind-dashboard',
        '--save-on-mother-turn',
    ]

    cmd_a = common + [
        '--optimizer-policy', 'budgeted',
        '--work', 'D:/mengli-v19a-budgeted-20261126',
        '--temp-root', 'E:/mengli-v19a-tmp-20261126',
        '--report', str(report_a),
        '--branch-id', 'mengli-v19a-budgeted-20261126',
        '--mother-notes', str(notes_a),
    ]
    cmd_b = common + [
        '--optimizer-policy', 'cgb_cpd',
        '--work', 'D:/mengli-v19b-cgb-cpd-20261126',
        '--temp-root', 'E:/mengli-v19b-tmp-20261126',
        '--report', str(report_b),
        '--branch-id', 'mengli-v19b-cgb-cpd-20261126',
        '--mother-notes', str(notes_b),
    ]

    manifest = dict(
        schema=1,
        source_checkpoint=str(SOURCE_CKPT),
        source_sha256=source_sha,
        mother_notes_source=str(MOTHER_NOTES_SRC),
        mother_notes_sha256=notes_src_sha,
        git_head=git_head,
        started_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        arms=dict(
            v19a=dict(status='running', work='D:/mengli-v19a-budgeted-20261126', report=str(report_a), mother_notes=str(notes_a)),
            v19b=dict(status='pending', work='D:/mengli-v19b-cgb-cpd-20261126', report=str(report_b), mother_notes=str(notes_b)),
        ),
    )
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    rc_a = _run_arm('v19a', cmd_a, SHARED_DIR / 'v19a.log')
    restore_a = None
    if report_a.exists():
        try:
            restore_a = json.loads(report_a.read_text(encoding='utf-8')).get('restore_exact')
        except Exception:
            restore_a = None
    manifest['arms']['v19a'].update(
        status=('completed' if rc_a == 0 and restore_a is True else 'failed'),
        returncode=rc_a,
        restore_exact=restore_a,
        finished_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    )
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    if rc_a != 0 or restore_a is not True:
        print(f'[V19-AB] Stopping before v19b: v19a rc={rc_a}, restore_exact={restore_a}', flush=True)
        return rc_a or 2

    manifest['arms']['v19b'].update(status='running', started_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    rc_b = _run_arm('v19b', cmd_b, SHARED_DIR / 'v19b.log')
    restore_b = None
    if report_b.exists():
        try:
            restore_b = json.loads(report_b.read_text(encoding='utf-8')).get('restore_exact')
        except Exception:
            restore_b = None
    manifest['arms']['v19b'].update(
        status=('completed' if rc_b == 0 and restore_b is True else 'failed'),
        returncode=rc_b,
        restore_exact=restore_b,
        finished_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    )
    manifest['finished_at'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return rc_b


if __name__ == '__main__':
    raise SystemExit(main())
