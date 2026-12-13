"""Read the existing crosswalk, provenance and wallet traces without re-creating the body."""

import ast
from collections import Counter
from gzip import open as gzopen
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3] / "lean" / "纯粹数学模型"
GOB = ROOT / "合卷/GOB-13-dual-effect-confluence"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def research_dirs():
    """Resolve by historical research name and hash, not by version ordering."""
    for top in [ROOT / "合卷", ROOT / "解压"]:
        for folder in sorted(top.glob("*/research/*" if top.name == "合卷" else "*/*/research/*")):
            if folder.is_dir():
                yield folder


def sources():
    dirs = {}
    for p in research_dirs():
        dirs.setdefault(p.name, []).append(p)
    findings = {}
    for version in (20, 21, 22, 23, 24, 25, 27, 28):
        manifest = next(p[0] / "provenance.json" for n, p in dirs.items()
                        if n.startswith(f"v21{version}_"))
        rows = json.loads(manifest.read_text("utf8"))
        items = []
        for row in rows:
            root, name, rest = row["path"].split("/", 2)
            assert root == "research"
            files = [f / rest for f in dirs.get(name, ()) if (f / rest).is_file()]
            matched = next((f for f in files if digest(f) == row["sha256"]), None)
            items.append(dict(path=row["path"], expected=row["sha256"],
                              located=str(matched.relative_to(ROOT).as_posix()) if matched else None,
                              status="match" if matched else "different" if files else "missing"))
        findings[f"V21.{version}"] = dict(manifest=manifest.relative_to(ROOT).as_posix(),
                                         sha256=digest(manifest), inputs=items)
    inherited = json.loads((GOB / "provenance13.json").read_text("utf8"))
    different = [r["path"] for r in inherited if digest(GOB / r["path"]) != r["sha256"]]
    assert not different, different
    return dict(v=findings, gob13=dict(inherited_files=len(inherited),
                                       manifest=digest(GOB / "provenance13.json")))


def prices(path, names):
    """Extract literal fees only. Do not bypass the missing upstream dependency by stubbing it."""
    result = {}
    for n in ast.parse(path.read_text("utf8")).body:
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name):
            name = n.targets[0].id
            if name in names:
                result[name] = ast.literal_eval(n.value)
    if result.keys() != names:
        raise ValueError(f"fee definitions changed in {path}")
    return result


def balance():
    live = next((ROOT / "解压/V21.28").glob("*/research/*/live.py"))
    adapt = next((ROOT / "解压/V21.18").glob("*/research/*/adapt.py"))
    hashes = {p.relative_to(ROOT).as_posix(): digest(p) for p in (live, adapt)}
    fee = prices(live, {"PRICE", "BOUND", "UNIT"}) | prices(adapt, {"RES", "PROBE"})
    unit, bound = fee["UNIT"], fee["BOUND"]
    reserve, probe = fee["RES"] * unit, fee["PROBE"] * unit
    totals = Counter()

    def trace(mode):
        path = live.with_name(f"{mode}_21.json.gz")
        hashes[path.relative_to(ROOT).as_posix()] = digest(path)
        with gzopen(path) as stream:
            runs = json.load(stream)
        pairs = {}
        for meta, rows in runs:
            key = (meta["variant"], meta["seed"])
            assert key not in pairs and meta["mode"] == mode and meta["cap"] == 28
            cap = money = meta["cap"] * unit
            for row in rows:
                money = min(cap, money + meta["grant"] * unit)
                assert money == row["opening"]
                probes = []
                for kind, paid, details in row["ledger"]:
                    assert paid >= 0
                    if kind == "factor":
                        assert money >= reserve + bound and paid <= bound
                        assert set(details["work"]) == set(fee["PRICE"])
                        assert paid == sum(fee["PRICE"][k] * n for k, n in details["work"].items())
                    if kind == "probe":
                        assert money >= reserve + probe + 2 * bound and paid == probe
                        probes.append(details["object"])
                    money -= paid
                    assert money >= reserve
                assert probes == [e[0] for e in row["events"]] and money == row["wallet"]
            pairs[key] = rows
        return pairs

    cold, shared = trace("cold"), trace("shared")
    assert cold.keys() == shared.keys() and len(cold) == 6
    fields = "t x y g tie theta after scores order events state trace basis".split()
    for key, left in cold.items():
        right = shared[key]
        for i, (a, b) in enumerate(zip(left, right, strict=True)):
            assert all(a[k] == b[k] for k in fields), (key, i)
            totals["paired_tasks"] += 1
            totals["paired_receipts"] += len(a["events"])
            savings = b["wallet"] - a["wallet"]
            totals["net_closing_difference_ticks"] += savings
            totals["higher_closing"] += int(savings > 0)
            if i + 1 < len(left):
                totals["next_openings"] += 1
                totals["both_refilled"] += int(left[i + 1]["opening"] == right[i + 1]["opening"] == 28 * unit)
                totals["different_next_cash"] += int(left[i + 1]["opening"] != right[i + 1]["opening"])
    return dict(source_hashes=hashes, fields=fields, unit=unit, counts=dict(totals))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run the audit with assertions enabled")
    print(json.dumps(dict(provenance=sources(), archived_balances=balance()),
                     ensure_ascii=False, indent=2))
