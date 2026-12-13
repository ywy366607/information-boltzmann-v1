"""Rebuild the cross-line organization witness from the unmodified V and GOB archives."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

from organization_flow import GOB, ROOT, run
from organization_v import run as run_v


def summarize(rows):
    counts = Counter()
    for x in rows:
        counts.update(x["stats"])
    for key in ("max_read_error", "max_coefficient_io_bytes"):
        if key in counts:
            counts[key] = max(x["stats"].get(key, 0) for x in rows)
    assert counts["nonproportional_at_fork"] == 0
    return dict(flows=len(rows), counters=dict(counts),
                accepts=sum(x["accepts"] for x in rows),
                pending=sum(x["pending_on_choice"] for x in rows),
                max_archive_error=max(x["reference_max"] for x in rows),
                max_independent_error=max(x["two_body_error"] for x in rows),
                array_reduction=1-counts["post_issue_factor_bytes"]/counts["post_issue_dense_bytes"],
                product_reduction=1-counts["mark_products"]/counts["mark_logical"])


def classify(rows):
    """Make a prediction without using separation times; then check it on the shadow."""
    counts = Counter()
    cells = failures = 0
    max_error = 0.
    for record in rows:
        if not record["parameters"]["renew"]:
            continue
        with gzip.open(GOB / record["file"], "rt", encoding="utf-8") as f:
            old = json.load(f)
        incumbent = None
        for x, trial in zip(record["first"], old["trials"], strict=True):
            programs = old["rows"][trial["start"]:trial["end"]]
            assert (6 if incumbent is None else 7) == x["width"]
            assert x["slot"] == programs[0]["events"][0][2]
            assert not (x["incoming"] or x["carry"] or x["balanced_initial"])
            assert x["observed"] == x["interaction"]
            cells += x["cells"]
            failures += x["observed"]
            max_error = max(max_error, x["identity_error"])
            d = next((p for p in programs if any(e[0] == 3 for e in p["events"])), None)
            predicted = None
            if d is None:
                kind = "no_D"
            elif d["t"] == trial["end"] - 1:
                kind = "no_next_renewal"
            elif incumbent == trial["word"]:
                kind = "same_program"
            else:
                kind = "distinct_D_then_renewal"
                predicted = old["rows"][d["t"]+1]["events"][0][2]
            counts[kind] += 1
            x["predicted_boundary"] = predicted
            x["case"] = kind
            assert x["first_separation"] == predicted
            if trial["choice"]:
                incumbent = trial["word"]
    return dict(balanced_cases=dict(counts), shared_cells=cells,
                nonproportional_after_first=failures, interaction_max_error=max_error)


def assemble(law, delta, v):
    result = {"scope": "V fixed schedules, GOB original 21 finite simulations; no training claims",
              "units": "post-issue samples of current array payloads in bytes, not peak or total memory",
              "inputs": {}, "summary": {}, "v": v}
    archive = GOB.parents[1]
    for entry in json.loads((archive / "archive-manifest.json").read_text(encoding="utf-8")):
        if entry["folder"].split("/")[0] in {"V21.30", "V21.31", "V21.32", "GOB-15"}:
            base = archive / entry["folder"]
            tree = hashlib.sha256()
            for name in sorted(entry["files"]):
                tree.update(name.encode() + b"\0" + hashlib.sha256((base / name).read_bytes()).digest())
            assert tree.hexdigest() == entry["tree_sha256"]
            result["inputs"][entry["zip"]] = dict(tree_sha256=tree.hexdigest(), files=len(entry["files"]))
    assert len(result["inputs"]) == 4
    for mode, body in (("law", law), ("delta", delta)):
        rows = body["flows"]
        assert body["mode"] == mode and len(rows) == 21
        result["summary"][mode] = {
            "all": summarize(rows),
            "renew": summarize([x for x in rows if x["parameters"]["renew"]]),
            "no_renew": summarize([x for x in rows if not x["parameters"]["renew"]]),
        }
        result[mode] = rows
    for left, right in zip(law["flows"], delta["flows"], strict=True):
        assert left["file"] == right["file"]
        for k in ("read_would_change", "post_issue_count", "forks", "mark_logical"):
            assert left["stats"][k] == right["stats"][k]
        for a, b in zip(left["first"], right["first"], strict=True):
            assert a["observed"] == b["observed"]
    result["summary"]["local"] = classify(delta["flows"])
    for k, x in v["schedules"].items():
        s = x["all_points"]["sum"]
        assert s["second_mode"] < s["axis_beta_loss"]
        assert s["best_gradient_error"] > s["beta_gradient_error"], k
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--from-dir", type=Path, help="use already completed law, delta, v JSONs")
    parser.add_argument("--output", type=Path, default=ROOT / "results/published/v_gob_organization_20261212.json")
    args = parser.parse_args()
    if args.from_dir:
        sources = [json.loads((args.from_dir / (name + ".json")).read_text(encoding="utf-8-sig"))
                   for name in ("law", "delta", "v")]
    else:
        sources = [run(args.workers, mode=mode) for mode in ("law", "delta")] + [run_v()]
    result = assemble(*sources)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(result["summary"]["local"])
