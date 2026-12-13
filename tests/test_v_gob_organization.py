"""Check archived operation histories and exact identities; no capability benchmark."""
from collections import Counter
from fractions import Fraction
import json
import subprocess
import sys

import numpy as np
import pytest

from scripts.witness.organization_flow import ROOT


@pytest.fixture(scope="module")
def evidence():
    return json.loads((ROOT / "results/published/v_gob_organization_20261212.json").read_text("utf-8"))


def test_balance_is_a_change_of_experiment(evidence):
    # Original admission costs 15% of common mass, not the balanced shadow.
    for trial in (t for row in evidence["delta"] for t in row["first"]):
        n = trial["width"]
        assert Fraction(1, 7) != (1 - Fraction(15, 100)) / n
        assert trial["carry"] == trial["incoming"] == trial["balanced_initial"] == 0
        assert trial["observed"] == trial["interaction"]
        assert trial["identity_error"] < 1e-14
        assert trial["shared_corrections"] == 8
        assert trial["first_separation"] == trial["predicted_boundary"]
        if trial["first_separation"] is not None:
            assert trial["first_D"] < trial["first_separation"]
    assert evidence["summary"]["local"]["balanced_cases"] == {
        "distinct_D_then_renewal": 103, "same_program": 1, "no_next_renewal": 1, "no_D": 6,
    }


def test_same_public_flow_and_incompatible_read(evidence):
    for name in ("law", "delta"):
        results = evidence["summary"][name]
        entry = results["all"]
        assert entry["flows"] == 21 and entry["pending"] == 122 and entry["accepts"] == 6
        assert entry["max_independent_error"] < 1e-11
        assert entry["max_archive_error"] < 1e-10
        assert entry["counters"]["post_issue_count"] == 18232
        assert results["no_renew"]["counters"]["read_would_change"] == 0
        assert results["renew"]["counters"]["read_would_change"] == 5791
    assert evidence["summary"]["law"]["all"]["array_reduction"] < 0
    assert evidence["summary"]["delta"]["all"]["array_reduction"] > 0


def test_future_energy_and_actual_credit_are_different(evidence):
    for schedule in evidence["v"]["schedules"].values():
        totals = Counter()
        assert schedule["error_max"]["reopened_jet"] < 1e-12
        for row in schedule["points"]:
            g = np.asarray(row["forecast_matrix"])
            q = np.asarray(row["direction"])
            np.testing.assert_allclose(g @ q, row["first_mode"] * q, atol=1e-12)
            assert row["second_mode"] <= g[0, 0] + 1e-12
            totals.update({k: v for k, v in row.items() if k.endswith("_error")})
        assert totals["best_gradient_error"] > totals["beta_gradient_error"]
        assert totals["no_archive_rotation_jet_error"] > 0


def test_actual_recurrent_archive_with_pending_and_repeated_candidate(tmp_path, evidence):
    # The repeated proposal crosses the D port 12 times. The balanced alternative
    # should not separate merely because a port is activated.
    file = "flow15_11_recurrent_1.json.gz"
    tmp = tmp_path / "actual.json"
    code = (
        "from scripts.witness.organization_flow import execute,GOB;"
        "import json,pathlib,sys;"
        "pathlib.Path(sys.argv[1]).write_text(json.dumps(execute((GOB/sys.argv[2],'delta'))))"
    )
    subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", code, str(tmp), file],
                   cwd=ROOT, check=True, timeout=120)
    record = json.loads(tmp.read_text())
    old = next(x for x in evidence["delta"] if x["file"] == file)
    assert len(record["first"]) == len(old["first"])
    for actual, expected in zip(record["first"], old["first"], strict=True):
        assert actual["observed"] == expected["observed"]
        assert actual["first_separation"] == expected["predicted_boundary"]
    same = next(x for x in old["first"] if x["case"] == "same_program")
    assert same["first_D"] == same["slot"] and same["first_separation"] is None
    assert record["pending_on_choice"] > 0
