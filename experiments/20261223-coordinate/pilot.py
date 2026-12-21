"""Public host only. Expires 2026-12-24. Unmodified exam, stop on two live qualifications."""
import json
import os
import shutil
import sys
import time
from pathlib import Path
from hashlib import sha256
from datetime import datetime
import subprocess
import psutil

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.exam import autocat, batch, runner

HERE = Path(__file__).resolve().parent
BASE = ROOT/"experiments/20261221-seed-arms"
REG = ROOT/"scripts/exam/public_families.json"
OUT = Path("E:/mengli-runs/b_coordinate_20261223_run")


def pins():
    files = [*BASE.glob("*.py"),BASE/"s1.life",REG,*REG.parent.glob("*.py"),
             HERE/"coordinate.py",HERE/"pilot.py",batch.DEFAULT_BOOK,
             *list((ROOT/"scripts/ib_local").glob("lifecore_*.py"))]
    return {p.relative_to(ROOT).as_posix():sha256(p.read_bytes()).hexdigest() for p in files}


class Stop(Exception):
    pass


class Pilot(runner.Runner):
    # Host-only stopping rule. No observations, costs or actions are amended.
    def _maybe_checkpoint(self,t):
        super()._maybe_checkpoint(t)
        if t<13500:
            return
        if t%500==499:
            print("progress",self.run_dir,t+1,datetime.now(),flush=True)
        if t==13500:
            self.eligible = self.score()[-2]["learned"]
            self.direct = 0
        if not self.eligible:
            return
        for rec in reversed(self.ledger.records):
            if rec.tick!=t:
                break
            if rec.kind=="obs":
                for event in rec.det.get("event_meta",{}).values():
                    if event.get("settle")=="done":
                        self.direct+=1
                        if self.direct>=4 and self.score()[-1]["learned"]:
                            self._finish_shadow(truncated=True)
                            self.host.close()
                            self._record_violations(t,self.host)
                            report = runner.checkers.check(self.ledger,self.cfg)
                            self.ledger.append("run_end",t,{"ticks":t+1},{"finished":time.time()})
                            self.ledger.sync()
                            (self.run_dir/"report.json").write_text(json.dumps(report),encoding="utf8")
                            raise Stop

    def score(self):
        self.ledger.sync()
        return autocat.stage_costs(str(self.run_dir))["stages"]


def one(seed,arm):
    folder = OUT/f"{seed}_{arm}"
    plan = dict(prefix="P",stage_ticks=1500,families=10,deterministic=True,
                deny=[str(batch.DEFAULT_BOOK.parents[1])])
    spec = dict(factory="experiments.20261223-coordinate.coordinate:B",
                kwargs={"formation":arm,"device":"cuda"})
    cfg = batch._build_run_config(plan,spec,seed,folder,REG,batch.DEFAULT_BOOK)
    assert cfg["family_order"][8]=={1:"P:P07",3:"P:P02"}[seed]
    (OUT/f"{seed}_{arm}.json").write_text(json.dumps(cfg),encoding="utf8")
    try:
        Pilot(cfg).run()
    except Stop:
        pass
    report = json.loads((folder/"report.json").read_text(encoding="utf8"))
    s = report["summary"]
    assert not report["violations"] and not s["consistency_failures"] and not s["auto_restores_missing"]
    print("finished",folder,s["ticks"],s["cost"],flush=True)


def queue():
    OUT.mkdir(exist_ok=False,parents=True)
    hashes = pins()
    assert hashes["experiments/20261221-seed-arms/s0.py"].startswith("2f23092f")
    (OUT/"pins.json").write_text(json.dumps(hashes,indent=2))
    start = time.monotonic()
    for seed in (1,3):
        for arm in ("full","cut"):
            assert pins()==hashes and shutil.disk_usage(OUT).free>7*2**30
            print("start",seed,arm,datetime.now(),flush=True)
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
