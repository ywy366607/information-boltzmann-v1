"""Explain any strict V21.32 replay mismatch without modifying the old test or fixture."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import sys
import tempfile

from organization_regression import _assemble, ARCHIVE


def audit():
    with tempfile.TemporaryDirectory(prefix="org-replay-") as tmp:
        _, research, _ = _assemble(ARCHIVE, Path(tmp))
        source = research / "v2132_paid_continuation"
        sys.path.insert(0, str(source))
        import witness_paid as w
        w.torch.set_num_threads(1)
        old = next(r for r in json.loads((source / "reverse.json").read_text())
                   if r["policy"] == "interval")
        with gzip.open(source / "reverse_interval.json.gz") as f:
            trace = json.load(f)
        new, run = w.run("interval", "reverse")
        run = json.loads(w.pack(run))
        changes, numerical, other = Counter(), Counter(), Counter()

        def visit(a, b, name):
            if a == b:
                return
            if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
                for key in a:
                    visit(a[key], b[key], name + "." + key)
            elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
                for u, v in zip(a, b):
                    visit(u, v, name + "[]")
            elif isinstance(a, str) and isinstance(b, str) and a.startswith(("[", "{")):
                visit(json.loads(a), json.loads(b), name + ".json")
            else:
                changes[name] += 1
                if isinstance(a, float) and isinstance(b, float):
                    numerical[name] = max(numerical[name], abs(a-b))
                else:
                    other[name] += 1

        visit(old, new, "summary")
        visit(trace, run, "trace")
        decisions = lambda s: [[p[:3] for p in s["decisions"]], s["ledger"],
                               [[r["ticket"], r["request"], r["reply"], r["rank"],
                                 r["credit"]["reason"], r["refine"]] for r in s["rows"]]]
        return dict(python=sys.version.split()[0], numpy=w.np.__version__, torch=w.torch.__version__,
                    strict_summary_match=old == new, strict_trace_match=trace == run,
                    matching_actions_ledger_receipts_rank_credit_reason=decisions(trace) == decisions(run),
                    counts=changes, max_absolute_numeric_delta=numerical,
                    nonnumeric_or_discrete_differences=other)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    data = audit()
    out.write_text(json.dumps(data, indent=2)+"\n", encoding="utf-8")
    print(out.name, data["strict_summary_match"], data["strict_trace_match"],
          data["matching_actions_ledger_receipts_rank_credit_reason"],
          max(data["max_absolute_numeric_delta"].values(), default=0),
          data["nonnumeric_or_discrete_differences"])
