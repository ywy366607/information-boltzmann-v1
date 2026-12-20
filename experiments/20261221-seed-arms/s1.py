"""S1 contact projection. Expires 2027-01-05. Only public observations and actual outgoing bytes enter here."""
from __future__ import annotations

from collections import defaultdict
from contextlib import closing
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import re
import sqlite3

from scripts.exam.membrane import parse_action
from scripts.ib_local.lifecore_exec import Apply, Value
from scripts.ib_local.lifecore_language import compile_form, parse
from scripts.ib_local.lifecore_language_runtime import LanguageSession


def call(name, *args):
    term = compile_form(parse(f'(head "{name}")')[0])
    for arg in args:
        term = Apply(term, Value(arg))
    return term


def key(prefix, data):
    return prefix + sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


class Inquiry:
    """One session, no private world, reward or second action selector."""

    witnesses = 2

    def __init__(self):
        self.s = LanguageSession(":memory:", steps=32768)
        for form in parse(Path(__file__).with_name("s1.life").read_text(encoding="utf-8-sig")):
            if self.s.execute(compile_form(form))["status"] != "published":
                raise RuntimeError("cannot initialize S1")
        self.tick = -1
        self._preview = {}
        self.pending = {}
        self.tasks = {}

    def observe(self, obs):
        self._preview.clear()
        self.tick += 1
        text = obs.decode("utf-8", "replace")
        for t, aid, digest in re.findall(r"【界膜】签发 拍=(\d+) 行动号=(a\d+) 摘要=([0-9a-f]{8})", text):
            self.s.confirm(int(t), aid, digest)
        updates = []
        for aid, port, data in re.findall(r"【回执 行动号=(a\d+) 来自=([^】]+)】([^\n]*)\n", text):
            result = self.s.deliver(aid, "reply:"+aid, key("p.", port), data)
            if result["status"] == "ok":
                proposal = result["value"]["proposal"]
                if proposal:
                    self._settle(key("p.", port), "reply:"+aid, proposal)
            updates.append(result)
        for tid, source, x in re.findall(r"【委托者】任务#(\d+) 限\d+拍 回报(\S+?)对([0-9a-z]+)的回信\n", text):
            self.tasks.setdefault(tid, [source, x])
        for tid, verdict in re.findall(r"【委托者】任务#(\d+) (完成|答错|逾期)\n", text):
            self.tasks.pop(tid, None)
            ticket = self.pending.get(tid)
            if not ticket:
                continue
            action, = self.s.db.execute(
                "SELECT json_extract(origin,'$.issue.action') FROM requests WHERE ticket=?", (ticket,)
            ).fetchone()
            if action:
                result = self.s.receive(ticket, "task:"+tid, "task."+tid,
                                        {"完成": True, "答错": False, "逾期": None}[verdict],
                                        action=action)
                updates.append(result)
                del self.pending[tid]
        return updates

    def preview(self, raw):
        """Optional preselection read for a base proposing actual action bytes."""
        parsed = parse_action(raw)
        if parsed.status != "issued":
            return {"status": "unsupported"}
        use = parsed.target, parsed.content
        if use not in self._preview:
            if len(self._preview) >= 64:
                return {"status": "unfinished"}
            self._preview[use] = self.infer(*use)
        answer = self._preview[use]
        return dict(status=answer["status"], answer=answer.get("answer"),
                    alternatives=tuple(answer.get("alternatives", ())))

    def issue(self, raw):
        parsed = parse_action(raw)
        if parsed.status == "issued":
            if parsed.target == "委托者" and parsed.content.startswith("#"):
                tid, _, answer = parsed.content[1:].partition(" ")
                use = tuple(self.tasks.get(tid, ()))
                assertion = {"id": tid, "submitted": answer.strip()}
                if use in self._preview:
                    guess = self._preview.get(use, {})
                    assertion.update(source=key("p.", use[0]), x=use[1])
                    if guess.get("answer") == assertion["submitted"]:
                        assertion["route"] = list(guess["path"])
                result = self.s.execute(call("report", "task."+tid, assertion),
                                        issue=(self.tick, lambda *_: raw))
                self.pending.setdefault(tid, result["ticket"])
                return raw
            self.preview(raw)
            forecast = self._preview.get((parsed.target, parsed.content), {"status": "unfinished"})
            proposal = ([forecast["answer"], list(forecast["path"])]
                        if forecast["status"] == "candidate" else None)
            self.s.execute(call("contact", key("p.", parsed.target), parsed.content, proposal),
                           issue=(self.tick, lambda *_: raw))
        return raw

    def _basis(self):
        # Derive the current support from settled facts, never from forecasts.
        rows = defaultdict(dict)
        conflict = set()
        for port, event, result in self.s.db.execute("SELECT port,event,result FROM receipts WHERE port LIKE 'p.%' ORDER BY rowid"):
            fact = json.loads(result)["value"]
            x, y = fact["input"], fact["answer"]
            if rows[port].setdefault(x, (y, event))[0] != y:
                conflict.add(port)
        support = {}
        for port, table in rows.items():
            if port in conflict:
                continue
            table = dict(list(table.items())[:self.witnesses])
            name = key("facts.", [port, table])
            if not self.s.history(name):
                out = self.s.execute(call("ground", name, [[x, e] for x, (_, e) in table.items()]))
                if out["status"] != "published":
                    continue
            support[name] = port
        return rows, support

    def _constraints(self, port):
        for result, in self.s.db.execute(
                "SELECT result FROM receipts WHERE port LIKE 'task.%' ORDER BY rowid"):
            value = json.loads(result)["value"]
            claim = value["assertion"]
            if claim.get("source") == port and value["verdict"] is not None:
                yield claim["x"], claim["submitted"], value["verdict"]

    @staticmethod
    def _compatible(effects, checks):
        return all(y is not None and (y == submitted) == ok
                   for y, (_, submitted, ok) in zip(effects, checks, strict=True))

    def _effects(self, name, inputs, withheld=()):
        # These roots and their compositions are content-independent gathers.
        # Their action on distinct labels determines every output of that length.
        widths = sorted({len(x) for x in inputs})
        labels = ["".join(chr(0x400+i) for i in range(min(n, 65))) for n in widths]
        term = Apply(Apply(call("effects"), call(name)), Value(labels))
        out = self.s.pull(term, withheld=withheld)["request"]
        if out["status"] != "ok":
            raise OverflowError("incomplete positional effect")
        index = {n: None if ys is None else tuple(ord(y)-0x400 for y in ys)
                 for n, ys in zip(widths, out["value"], strict=True)}
        return tuple(None if index[len(x)] is None else "".join(x[j] for j in index[len(x)])
                     for x in inputs)

    def _supports(self, name, port, table, withheld):
        checks = list(self._constraints(port))
        effects = self._effects(name, tuple(table) + tuple(c[0] for c in checks), withheld)
        return (effects[:len(table)] == tuple(y for y, _ in table.values())
                and self._compatible(effects[len(table):], checks))

    def _projections(self, rows, support, withheld):
        """Infer signed index progressions from the first two positions, then
        check every position in Life. Preserve all aliases until the query.
        """
        remaining = 64
        for facts, port in support.items():
            table = rows[port]
            if facts in withheld or len(table) < 2:
                continue
            if any(not 3 <= len(x) <= 64 or len(x) != len(y) for x, (y, _) in table.items()):
                continue
            basis = list(table.items())[:2]
            sample = min(table, key=len)
            size = len(sample)
            bound = size // 2
            # Every projected index comes from the input. No vocabulary or
            # responder names participate in forming the candidate set.
            offsets = range(-bound, bound + 1)
            for a in offsets:
                if any(x[a] != y[0] for x, (y, _) in table.items()):
                    continue
                for b in offsets:
                    if any(x[(a+b) % len(x)] != y[1] for x, (y, _) in table.items()):
                        continue
                    minimum = max(1, abs(b), -a, a+1)
                    name = key("map.", [port, basis, a, b])
                    if name in withheld:
                        continue
                    remaining -= 1
                    if remaining < 0:
                        raise OverflowError("incomplete projection domain")
                    if not self.s.history(name):
                        out = self.s.execute(call("fit", name, a, b, minimum, list(table)[:self.witnesses], facts))
                        if out["status"] == "ok":
                            continue
                        if out["status"] != "published":
                            raise OverflowError("incomplete support")
                    if self._supports(name, port, table, withheld):
                        yield name, {facts}

    def _roots(self, rows, support, goal, withheld):
        return dict(self._projections(rows, support, withheld))

    def _eligible(self, rows, support, goal, withheld=()):
        # Only reuse products whose complete premise set still holds. Never explain
        # the target by a descendant of its own observations.
        deps = self._roots(rows, support, goal, withheld)
        proofs = {n for n in support if n != goal and n not in withheld}
        for name, origin in self.s.db.execute(
                "SELECT name,origin FROM definitions WHERE name LIKE 'word.%' ORDER BY rowid"):
            reads = {n for n, _ in json.loads(origin)["definitions"] if n.startswith(("facts.", "word.", "map."))}
            if name not in withheld and reads and reads <= (deps.keys() | proofs):
                owner = next((support[r] for r in reads if r in proofs), None)
                if owner is not None and self._supports(name, owner, rows[owner], withheld):
                    deps[name] = reads

        return deps

    def _settle(self, target, event, proposal):
        prediction, route = proposal
        rows, support = self._basis()
        goal = next((n for n, p in support.items() if p == target), None)
        try:
            valid = self._eligible(rows, support, goal)
        except OverflowError:
            return
        if goal and set(route) <= valid.keys():
            if len(route) == 1 and route[0].startswith("map.") and goal in valid[route[0]]:
                return  # the owner already has this exact generator
            name = key("word.", [goal, route])
            if not self.s.history(name):
                return self.s.execute(call("induce", name, route[::-1], list(rows[target])[:self.witnesses],
                                           goal, event, prediction))

    def infer(self, port, query, *, depth=2, limit=64, withheld=()):
        """Local quotient on the entire support AND current use. Rebuild on each cut."""
        target = key("p.", port)
        if self.s.db.execute("SELECT count(*) FROM receipts WHERE port=?", (target,)).fetchone()[0] < 2:
            return {"status": "unsupported"}
        rows, support = self._basis()
        goal = next((n for n, p in support.items() if p == target), None)
        if not goal or len(rows[target]) < 2 or query in rows[target]:
            return {"status": "unsupported"}
        inputs = tuple(rows[target])
        expected = tuple(y for y, _ in rows[target].values())
        try:
            deps = self._eligible(rows, support, goal, withheld)
        except OverflowError:
            return {"status": "unfinished"}
        checks = list(self._constraints(target))
        frontier = {inputs + tuple(c[0] for c in checks) + (query,): ()}
        seen, choices = set(frontier), {}
        count = shares = 0
        for _ in range(depth):
            following = {}
            for values, path in frontier.items():
                for n in deps:
                    if count >= limit:
                        return dict(status="unfinished", expansions=count)
                    count += 1
                    try:
                        effect = self._effects(n, values, withheld)
                    except OverflowError:
                        return dict(status="unfinished", expansions=count)
                    if None in effect:
                        continue
                    route = path + (n,)
                    if effect[:len(inputs)] == expected and self._compatible(effect[len(inputs):-1], checks):
                        choices.setdefault(effect[-1], route)
                    if effect in seen:
                        shares += 1
                        continue
                    following[effect] = route
                    seen.add(effect)
            frontier = following
        report = dict(expansions=count, shared=shares, alternatives=list(choices))
        if len(choices) != 1:
            return dict(report, status="conflict" if choices else "unknown")
        answer, route = next(iter(choices.items()))
        return dict(report, status="candidate", answer=answer, path=route)


class S1:
    """Host-compatible S0 companion. The base retains sole authority to act."""

    def __init__(self, base, kwargs=None):
        module, factory = base.split(":")
        self.base = getattr(import_module(module), factory)(**(kwargs or {}))
        self.uses_cuda = getattr(self.base, "uses_cuda", False)
        self.inquiry = Inquiry()
        self.env = None

    def step(self, obs):
        q = self.inquiry
        start = q.s.work.copy()
        q.observe(obs)
        self.base.env = self.env
        step = getattr(self.base, "step_with_inquiry", None)
        result = step(obs, q.preview) if step else self.base.step(obs)
        action, info = result if isinstance(result, tuple) else (result, {})
        q.issue(action)
        work = {"s1_"+k: v-start[k] for k, v in q.s.work.items()}
        return action, dict(info, costs={**info.get("costs", {}), **work})

    def save(self, path):
        folder = Path(path)
        folder.mkdir(exist_ok=True, parents=True)
        self.base.save(str(folder / "base"))
        (folder / "tick").write_text(json.dumps([self.inquiry.tick, self.inquiry.pending, self.inquiry.tasks]), encoding="ascii")
        with closing(sqlite3.connect(folder / "language.sqlite")) as db:
            self.inquiry.s.db.backup(db)

    def restore(self, path):
        folder = Path(path)
        self.base.restore(str(folder / "base"))
        self.inquiry._preview.clear()
        self.inquiry.tick, self.inquiry.pending, self.inquiry.tasks = json.loads((folder / "tick").read_text(encoding="ascii"))
        with closing(sqlite3.connect((folder / "language.sqlite").resolve().as_uri()+"?mode=ro", uri=True)) as db:
            db.backup(self.inquiry.s.db)

    def probe(self, obs, candidates):
        return self.base.probe(obs, candidates)

    def state_digest(self):
        digest = self.base.state_digest()
        if digest is None:
            return None
        return key("s1.", [digest, self.inquiry.tick, self.inquiry.pending, self.inquiry.tasks, list(self.inquiry.s.db.iterdump())])
