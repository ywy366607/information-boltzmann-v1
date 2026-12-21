"""Read-only evidence collection after the user-ended two-pair observation. Expires 2026-12-25."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import json
import sys
import time
import psutil
from coverage_report import ARMS, ROOT, WD, build
from scripts.exam.ledger import Ledger

DOC = ROOT/"docs/information_boltzmann/ASTRA_GENERATIVE_KERNEL_SPEC_20261220.md"
OUT = ROOT/"results/published"
PREFIX = "s1_value_two_pairs_20261222"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def evidence(path, ticks):
    report = load(path/"report.json")
    s = report["summary"]
    assert s["ticks"] == ticks and not report["violations"]
    assert not s["consistency_failures"] and not s["auto_restores_missing"]
    with closing(Ledger(path, read_only=True, repair=False)) as ledger:
        actions = [(r.tick, r.det["blob"]) for r in ledger.effective() if r.kind == "action"]
    assert [i for i,_ in actions] == list(range(ticks))
    return actions, dict(report=report, path=str(path),
                         ledger_sha256=sha256((path/"ledger.jsonl").read_bytes()).hexdigest(),
                         action_sha256=sha256(json.dumps(actions).encode()).hexdigest())


def close():
    roots = load(WD/"roots.json")
    assert set(roots)=={"1","2"} and (WD/"STOP").exists()
    assert not (WD/"3_value_full.json").exists()
    audit = load(WD/"through_2.json")
    assert audit["contact_test"] is None and audit["renewal_passed"] is None
    coverage = build()
    assert [p["seed"] for p in coverage["pairs"]]==[1,2]
    raw = dict(termination="user stopped after two pairs; retired regardless of observations",
               pinned_inputs=load(WD/"locked.json"), audit=audit, runs={})
    lines = []
    for i, pair in enumerate(audit["pairs"],1):
        assert pair["seed"]==i
        actions = []
        for arm in ARMS:
            path = Path(roots[str(i)])/arm/f"seed{i}"
            seq, rec = evidence(path,15000)
            assert rec["action_sha256"]==pair[arm]["action_sha256"]
            rec["original_batch"] = load(WD/f"{i}_{arm}.summary.json")
            assert rec["original_batch"]["runs"][0]["stage_costs"]["world_digest"]==pair[arm]["world_digest"]
            raw["runs"][f"{i}_{arm}"] = rec
            actions.append(seq)
        diff = [t for (t,a),(_,b) in zip(*actions) if a!=b]
        assert bool(diff)==pair["different"]
        pair["different_ticks"]=len(diff)
        pair["first_difference"]=diff[0] if diff else None
        both = lambda field: " / ".join(str(pair[a][field]) for a in ARMS)
        lines.append(f'|{i}|{"不同" if diff else "相同"}|{len(diff)}|{diff[0] if diff else "—"}|{both("total_actual_contacts")}|{both("learned_count")}|')
    for tag,obj in [("raw",raw),("families",coverage)]:
        path = OUT/f"{PREFIX}_{tag}.json"
        path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
        assert load(path)==obj
    heading = "#### 17.2.3 两对公开观察封存"
    body = f"""{heading}

四条原生流各 15000 拍。逐拍比较行动字节摘要，拍号从 0 开始。斜线两侧依次为完整臂、形成切断臂。

|种子|行动摘要|差异拍数|首次差异拍|实耗接触|达标族数|
|---|---|---:|---:|---:|---:|
"""+"\n".join(lines)+f"""

[四份原始报告、逐臂批次原件、账本路径与哈希](../../results/published/{PREFIX}_raw.json) · [逐族表及表达能力证书](../../results/published/{PREFIX}_families.json)

按用户决定提前终止。仅报告两对观察，不计算八对检验，不外推至其他种子。现形态 S1 淘汰，无追加续验。重叠期间的设备秒仅纳入预算。
"""
    text=DOC.read_text(encoding="utf8")
    if heading not in text:
        anchor="#### 17.2.2 "
        pos=text.index("\n## ",text.index(anchor)) if "\n## " in text[text.index(anchor):] else len(text)
        if pos==len(text):
            with DOC.open("a",encoding="utf8") as f:
                f.write("\n"+body)
        else:
            raise RuntimeError("a new section exists; insert before it")
    print(body,flush=True)


if __name__=="__main__":
    if "--watch" in sys.argv:
        pid=int((WD/"parallel.pid").read_text())
        proc=psutil.Process(pid)
        assert proc.cmdline()[-1].replace("\\","/").endswith("value_once_20261222/parallel.py")
        print("Waiting for last pair and queue exit",flush=True)
        while proc.is_running():
            time.sleep(15)
    close()

