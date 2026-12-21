"""Public counterfactual diagnostics only. Expires 2027-01-05."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import json
import sqlite3
import tempfile

from scripts.exam.fork import fork_run
from .s1 import Inquiry, key, call, Apply, Value
from .donor_trial import PROBES

PARENT = Path("runs/exam_20261221/s1_offline_control/s1_full/seed20261221")


def read(q):
    rows, support = q._basis()
    eligible = q._eligible(rows, support, None)
    out = {}
    for name, deps in eligible.items():
        port, = (support[d] for d in deps if d in support)
        # Two carriers: direct Life on strings and the compiled positional effect.
        direct = q.s.pull(Apply(Apply(call("effects"), call(name)), Value(list(PROBES))))["request"]
        compiled = q._effects(name, PROBES)
        assert direct["status"] == "ok" and tuple(direct["value"]) == compiled
        out.setdefault(port, set()).add(compiled)
    return {p: sorted(v) for p, v in out.items()}


def trial(parent=PARENT):
    parent = parent.resolve()
    with tempfile.TemporaryDirectory(dir=parent.parent) as tmp:
        root = Path(tmp)/"fork"
        fork_run(parent, root, at_tick=499, run=False)
        meta = json.loads((root/"fork.json").read_text())
        checkpoint = root/"body"/"ckpt_00000499"
        tick, pending, tasks = json.loads((checkpoint/"tick").read_text())
        assert not pending and not tasks
        q = Inquiry()
        with closing(q.s.db):
            with closing(sqlite3.connect((checkpoint/"language.sqlite").as_uri()+"?mode=ro", uri=True)) as src:
                src.backup(q.s.db)
            before = read(q)
            names = [f"考{i}" for i in range(1,11) if key("p.", f"考{i}") in before]
            assert len(names) == 2
            # Both issued before either response. No reply-dependent changes to asks.
            messages = []
            for i, name in enumerate(names, 1):
                q.tick = tick+i
                raw = q.issue(f"→{name}：d1bfec\n".encode())
                aid = f"a{99000000+i}"
                q.s.confirm(q.tick, aid, sha256(raw).hexdigest()[:8])
                assert all(v[-1] != "d1bfec" for v in before[key("p.", name)])
                messages.append(f"【回执 行动号={aid} 来自={name}】d1bfec\n".encode())

            def branch(order, confirm=False):
                b = Inquiry()
                with closing(b.s.db):
                    q.s.db.backup(b.s.db)
                    b.tick = q.tick
                    for i in order:
                        msg = messages[i]
                        if confirm and i == 1:
                            prediction = before[key("p.", names[i])][0][-1]
                            msg = msg.replace(b"d1bfec", prediction.encode())
                        result, = b.observe(msg)
                        assert result["status"] == "ok"
                    return read(b)

            control = branch([])
            assert control == before
            scopes = []
            for i in (0,1):
                after = branch([i])
                changed = {p for p in control.keys() | after.keys() if control.get(p) != after.get(p)}
                assert changed == {key("p.", names[i])}
                scopes.append(names[i])
            assert branch([0,1]) == branch([1,0]) == {}
            assert branch([0,1], True) == branch([1,0], True) == branch([0])
            return dict(exchange_nonempty=True, parent_checkpoint=meta["parent_checkpoint_hash"], tick=tick,
                        injected_counterfactual=True, scopes=scopes, unrelated_changes=0,
                        exchange_on_effects=True, life_vs_gather=True, probe_count=len(PROBES))


if __name__ == "__main__":
    print(json.dumps(trial()))

