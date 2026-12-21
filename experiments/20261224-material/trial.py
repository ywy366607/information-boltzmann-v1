"""Public host only. Expires 2026-12-24. Same stopping rule as B."""
from pathlib import Path
import sys
import json
import time
import subprocess
import shutil
import psutil
from hashlib import sha256

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = HERE.parent/"20261223-coordinate"
sys.path.insert(0,str(OLD))
import pilot
from pilot import Pilot,batch,REG

OUT = Path("F:/mengli-runs/correspondence_20261224")


def pins():
    return {**pilot.pins(), **{p.relative_to(ROOT).as_posix():sha256(p.read_bytes()).hexdigest()
                                for p in (HERE/"live.py",HERE/"material.py",HERE/"trial.py")}}


def one(seed,arm):
    folder = OUT/f"{seed}_{arm}"
    spec = dict(factory="experiments.20261224-material.live:Correspondence",
                kwargs=dict(formation=arm,device="cuda"))
    plan = dict(prefix="P",stage_ticks=1500,families=10,deterministic=True,
                deny=[str(batch.DEFAULT_BOOK.parents[1])])
    cfg = batch._build_run_config(plan,spec,seed,folder,REG,batch.DEFAULT_BOOK)
    assert cfg["family_order"][8]=={1:"P:P07",3:"P:P02"}[seed]
    (OUT/f"{seed}_{arm}.json").write_text(json.dumps(cfg),encoding="utf8")
    try:
        Pilot(cfg).run()
    except pilot.Stop:
        pass
    report = json.loads((folder/"report.json").read_text(encoding="utf8"))
    s = report["summary"]
    assert not report["violations"] and not s["consistency_failures"] and not s["auto_restores_missing"]
    print("finished",folder,s["ticks"],s["cost"],flush=True)


def queue():
    start = time.monotonic()
    hashes = pins()
    assert hashes["experiments/20261221-seed-arms/s0.py"].startswith("2f23092f")
    audit = json.loads((ROOT/"results/published/material_3_20261224.json").read_text())
    assert audit["passed"] and audit["source"]["material.py"]==sha256((HERE/"material.py").read_bytes()).hexdigest()
    OUT.mkdir(exist_ok=False,parents=True)
    (OUT/"pins.json").write_text(json.dumps(hashes,indent=2))
    for seed in (1,3):
        for arm in ("full","cut"):
            assert pins()==hashes and shutil.disk_usage(OUT).free>7*2**30
            print("start",seed,arm,time.ctime(),flush=True)
            proc = psutil.Popen([sys.executable,"-B",__file__,str(seed),arm])
            hot = 0
            while proc.poll() is None:
                try:
                    temp = int(subprocess.check_output(["nvidia-smi","--query-gpu=temperature.gpu",
                              "--format=csv,noheader,nounits"],timeout=3))
                    hot = hot+1 if temp>=94 else 0
                except Exception:
                    hot+=1
                if (time.monotonic()-start>7170 or (OUT/"STOP").exists() or hot>=3
                        or shutil.disk_usage(OUT).free<5.5*2**30):
                    for child in reversed(proc.children(recursive=True)):
                        if child.is_running():
                            child.terminate()
                    if proc.is_running():
                        proc.terminate()
                    raise SystemExit("budget or STOP")
                time.sleep(4)
            if proc.returncode:
                raise SystemExit(proc.returncode)
    assert pins()==hashes
    print("complete",time.monotonic()-start,flush=True)


if __name__=="__main__":
    if len(sys.argv)==3:
        one(int(sys.argv[1]),sys.argv[2])
    else:
        queue()
