"""Trace the first w490 regression without modifying the historical exam.

Run in the real checkout that owns the original two corpus files:
  python audit_w490_history.py /path/to/repo /path/to/output
The worktree is disposable; only original, verified input files are bound.
No substitute text, changed assertion, or runtime patch is used.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

GOOD = "af105f1e929569a88989b32f5c6e415d8947728e"  # reported 154 pass; recheck
BAD = "66177b1fc34d995f31b7db111680523e1d4002e7"   # locally reported inherited failure
TEST = "tests/test_lifecore_future_use.py::test_stageE_same_cut_stepping_stone_and_three_tier_tracking"
ASSETS = (
    ("data/cgb_early_english_reader_20261204/early_reader.bin",4096,9117,
     "0acaa2d603c247690f2a14dc36d262d8ae5d92bdadd4175de7c3ed73e6a6a72e"),
    ("data/cgb_chinese_gentle_prose_20261126/validation.bin",6146,15630,
     "9a4b35890c34edcffa1a28d1ed85a6a2df39c8324a7b4e82804ce08dad9cf03e"),
)
def git(root, *args):
    return subprocess.check_output(["git",*args],cwd=root,text=True).strip()
def main(repo, out):
    out.mkdir(parents=True,exist_ok=True)
    assets = {}
    for name,a,b,expected in ASSETS:
        p=repo/name
        if not p.is_file():
            raise FileNotFoundError(f"original corpus required: {p}")
        data=p.read_bytes()
        if hashlib.sha256(data[a:b]).hexdigest()!=expected:
            raise ValueError(f"historical held-out slice mismatch: {p}")
        assets[name]=dict(path=str(p),bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
    # The slice checks are necessary, not proof of full historical equality.
    # The previously passing exact exam must independently reproduce.
    report=dict(good=GOOD,bad=BAD,assets=assets,probes=[],first_failure=None)
    def save():
        (out/"w490-history.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    save()
    history=git(repo,"rev-list","--first-parent","--reverse",GOOD+".."+BAD).splitlines()
    if not history or git(repo,"rev-parse",history[0]+"^1")!=GOOD:
        raise ValueError("reported good pin is not on the examined first-parent history")
    with TemporaryDirectory() as tmp:
        tree=Path(tmp)/"checkout"
        git(repo,"worktree","add","--detach",str(tree),GOOD)
        try:
            env=dict(os.environ,PYTHONPATH=str(tree),OMP_NUM_THREADS="1",
                     OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
            last=GOOD
            for sha in [GOOD,*history]:
                if sha!=GOOD and sha!=BAD:
                    # Skip commits with no change in any actual code, tests,
                    # fixture or archive inputs. Never skip a runtime change.
                    names=git(repo,"diff","--name-only",sha+"^1",sha).splitlines()
                    if not any(n.startswith(("scripts/","tests/","data/","research/",
                                              "results/","lean/")) for n in names):
                        continue
                git(tree,"checkout","--detach",sha)
                for name,meta in assets.items():
                    dest=tree/name
                    if not dest.exists():
                        dest.parent.mkdir(parents=True,exist_ok=True)
                        dest.symlink_to(meta["path"])
                    elif hashlib.sha256(dest.read_bytes()).hexdigest()!=meta["sha256"]:
                        raise ValueError(f"wrong original input at {sha}: {dest}")
                p=subprocess.run([sys.executable,"-m","pytest","-vv","--tb=long",
                                  "--showlocals",TEST],cwd=tree,env=env,
                                 stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
                (out/(sha+".log")).write_text(p.stdout,encoding="utf8")
                status="pass" if p.returncode==0 else (
                    "w490" if "cut_490['intact_method']['meta'] == 'hit'" in p.stdout
                    and "AssertionError" in p.stdout else "blocked_or_other_failure")
                row=dict(sha=sha,parent=git(tree,"rev-parse","HEAD^1"),
                         returncode=p.returncode,status=status)
                report["probes"].append(row);save()
                print(json.dumps(row),flush=True)
                if status!="pass":
                    if sha==GOOD:
                        report["reason"]="reported_good_not_reproduced"
                    elif status=="w490":
                        report["first_failure"]=dict(last_pass=last,first_bad=sha,
                                                      parent=row["parent"])
                    else:
                        report["reason"]="unrelated_failure_prevents_causal_localization"
                    save();break
                last=sha
        finally:
            git(repo,"worktree","remove","--force",str(tree))
    return report
if __name__=="__main__":
    main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
