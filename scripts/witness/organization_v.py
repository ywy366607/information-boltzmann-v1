"""Use the original V21.32 full traces to audit local directional demand."""

from __future__ import annotations

import gzip
import hashlib
import importlib
import json
import sys
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np


_MODULES = (
    ("paid", "V21.32", "v2132_paid_continuation"),
    ("audit_causal", "V21.31", "v2131_causal_continuation"),
    ("causal", "V21.31", "v2131_causal_continuation"),
    ("living", "V21.30", "v2130_durable_credit"),
    ("runtime", "V21.29", "v2129_living_boundary"),
    ("future", "V20.5", "v205_future"),
    ("jet", "V20.2", "v202_jet"),
    ("native_v200", "V20.1", "v201_credit"),
    ("algebra", "V20.1", "v201_credit"),
)
_IDENTITY = np.eye(2)
_BETA = _IDENTITY[:, 1]
_TOL = 3e-11


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextmanager
def _original_sources(archive):
    paths = {}
    for module, version, directory in _MODULES:
        candidates = list((archive / version).glob(f"*/research/{directory}/{module}.py"))
        if len(candidates) != 1:
            raise FileNotFoundError(f"Expected one V-series source for {module}: {candidates}")
        paths[module] = candidates[0]
    former_modules = {name: sys.modules.pop(name, None) for name in paths}
    former_path, former_bytecode = sys.path[:], sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path[:0] = list(dict.fromkeys(str(path.parent) for path in paths.values()))
    try:
        paid = importlib.import_module("paid")
        audit = importlib.import_module("audit_causal")
        for name, path in paths.items():
            assert Path(sys.modules[name].__file__).resolve() == path.resolve(), name
        yield paid, audit, paths
    finally:
        sys.path[:] = former_path
        sys.dont_write_bytecode = former_bytecode
        for name, module in former_modules.items():
            sys.modules.pop(name, None)
            if module is not None:
                sys.modules[name] = module


def _plane(paid, jet, theta, last_receipt):
    request, data, _ = last_receipt
    contexts = [(request["source"], byte) for byte in ([request["prev"]] + list(data[:-1]))[-7:]]
    forecast, alpha = paid.forecast(contexts, theta)
    gramian = paid.gramian(*forecast, paid.HORIZON, paid.GAMMA)[0, :, 0].numpy()
    columns = jet.reshape(paid.H, 2, -1)
    demand = np.einsum("hki,hij,hlj->kl", columns, gramian, columns)
    np.testing.assert_allclose(demand, demand.T, atol=_TOL, rtol=0)
    lower, upper = paid.bounds(jet, forecast, alpha, paid.HORIZON)
    np.testing.assert_allclose(np.diag(demand), lower, atol=_TOL, rtol=0)
    np.testing.assert_allclose(lower, upper, atol=_TOL, rtol=0)
    eigenvalues, axes = np.linalg.eigh(demand)
    assert eigenvalues[0] >= -_TOL
    eigenvalues = np.maximum(0, eigenvalues)
    second, first = eigenvalues
    assert second <= demand[0, 0] + _TOL
    direction = axes[:, 1]
    if direction[1] < 0:
        direction = -direction
    return demand, direction, float(first), float(second)


def _native_state(paid, audit, packets):
    state, jet = audit.zero(_IDENTITY)
    for ticket in sorted(packets):
        state, jet = paid.apply(state, jet, packets[ticket])
    return state, jet


def _projection(values, direction):
    return np.einsum("hrij,r->hij", values, direction)


def _sqnorm(x):
    return float(np.sum(np.square(x)))


def _issue_check(paid, audit, past, state, jet, row, theta):
    request = row["request"]
    point = request["source"], request["prev"]
    prediction = paid.predict(state, *point)
    np.testing.assert_allclose(prediction, row["prediction"], atol=_TOL, rtol=0)
    np.testing.assert_allclose(theta, row["frozen_theta"], atol=_TOL, rtol=0)
    native = paid.dlogit(jet, *point)
    # Independently differentiate the replayed state at the actual issue context.
    # All finite differences perturb the shared offset on the fixed past schedule.
    eps = 1e-5
    numerical = []
    for direction in _IDENTITY:
        logits = []
        for sign in (-1, 1):
            perturbed, _ = audit.oracle(past, np.zeros((2, 0)), sign * eps * direction)
            probability = paid.predict(perturbed, *point)
            logits.append(np.log(probability) - np.log1p(-probability))
        numerical.append((logits[1] - logits[0]) / (2 * eps))
    np.testing.assert_allclose(native, numerical, atol=4e-8, rtol=0)
    return prediction, native, float(np.max(np.abs(native - numerical)))


def _score_next(paid, observation, direction, prediction, dlogit, expected_grad):
    gradient = dlogit @ (prediction - paid.bits(observation))
    np.testing.assert_allclose(gradient, expected_grad, atol=_TOL, rtol=0)
    rotated = _IDENTITY - np.outer(direction, direction)
    beta = _IDENTITY - np.outer(_BETA, _BETA)
    return {
        "dlogit_energy": _sqnorm(dlogit),
        "best_dlogit_error": _sqnorm(rotated @ dlogit),
        "beta_dlogit_error": _sqnorm(beta @ dlogit),
        "gradient_energy": _sqnorm(gradient),
        "best_gradient_error": _sqnorm(rotated @ gradient),
        "beta_gradient_error": _sqnorm(beta @ gradient),
    }


def _summary(rows):
    total_fields = (
        "first_mode", "second_mode", "axis_beta_loss", "dlogit_energy",
        "best_dlogit_error", "beta_dlogit_error", "gradient_energy",
        "best_gradient_error", "beta_gradient_error",
    )
    sums = {name: float(sum(row[name] for row in rows)) for name in total_fields}
    rotations = [row for row in rows if "rotation_degrees" in row]
    return {
        "points": len(rows),
        "sum": sums,
        "off_diagonal_nonzero_points": sum(abs(row["off_diagonal"]) > _TOL for row in rows),
        "second_mode_fraction": sums["second_mode"] / (sums["first_mode"] + sums["second_mode"]),
        "second_mode_fraction_range": [
            min(row["second_mode_fraction"] for row in rows),
            max(row["second_mode_fraction"] for row in rows),
        ],
        "best_rank_one_passes_original_ratio": sum(row["best_ratio_pass"] for row in rows),
        "beta_passes_original_ratio": sum(row["beta_ratio_pass"] for row in rows),
        "best_smaller_actual_dlogit_error": sum(
            row["best_dlogit_error"] < row["beta_dlogit_error"] for row in rows
        ),
        "best_smaller_actual_gradient_error": sum(
            row["best_gradient_error"] < row["beta_gradient_error"] for row in rows
        ),
        "replay_affordable_points": sum(row["replay_affordable"] for row in rows),
        "replay_fee_range": [min(row["replay_fee"] for row in rows), max(row["replay_fee"] for row in rows)],
        "rotation": {
            "points": len(rotations),
            "max_degrees": max(row["rotation_degrees"] for row in rotations),
            "no_archive_jet_error_sum": sum(row["no_archive_rotation_jet_error"] for row in rotations),
            "no_archive_dlogit_error_sum": sum(row["no_archive_rotation_dlogit_error"] for row in rotations),
        },
    }


def _life(paid, audit, path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        trace = json.load(stream)
    receipts = {row["ticket"]: row for row in trace["rows"]}
    known, packets, issued = {}, {}, {}
    history = []
    retained = None
    last_receipt = None
    wallet, version = paid.CAP, 0
    theta = np.zeros(2)
    state, jet = audit.zero(_IDENTITY)
    errors = Counter()
    next_holdback = 2 * (paid.BASE + paid.BYTE * 8 + 3 + 3 * paid.reserve(8))
    for movement in trace["ledger"]:
        before = wallet
        wallet += movement["delta"]
        ticket = movement["ticket"]
        if movement["kind"] == "reserve":
            row = receipts[ticket]
            assert ticket not in issued and row["rank"] == 2
            assert row["request"]["version"] == version

            # The choice uses only the currently settled prefix and frozen forecast.
            # The upcoming request context and reply are scored below, after choice.
            record = None
            if known and not issued:
                demand, direction, first, second = _plane(paid, jet, theta, last_receipt)
                data_bytes = sum(len(item[1]) for item in known.values())
                fee = 2 * (2 * data_bytes + len(known)) + paid.SWITCH_FEE
                record = {
                    "sealed_version": version,
                    "archive_bytes": data_bytes,
                    "forecast_matrix": demand.tolist(),
                    "off_diagonal": float(demand[0, 1]),
                    "direction": direction.tolist(),
                    "first_mode": first,
                    "second_mode": second,
                    "second_mode_fraction": second / (first + second),
                    "axis_beta_loss": float(demand[0, 0]),
                    "best_ratio_pass": second <= paid.RATIO * first,
                    "beta_ratio_pass": bool(demand[0, 0] <= paid.RATIO * demand[1, 1]),
                    "replay_fee": fee,
                    "replay_affordable": before - fee >= paid.SAFE + next_holdback,
                }
                restored_state, restored = audit.oracle(known, direction[:, None])
                exact = _projection(jet, direction)
                np.testing.assert_allclose(restored_state, state, atol=_TOL, rtol=0)
                np.testing.assert_allclose(restored[:, 0], exact, atol=_TOL, rtol=0)
                errors["reopened_jet"] = max(
                    errors["reopened_jet"], float(np.max(np.abs(restored[:, 0] - exact)))
                )
                if retained is not None:
                    previous_version, previous_direction, old_state, old_jet = retained
                    assert sorted(known) == list(range(1, version + 1))
                    # The prior one-column body resumes at its sealed state. Only
                    # receipts after that boundary are needed to continue its axis.
                    for index in range(previous_version + 1, version + 1):
                        past_request, data, frozen_theta = known[index]
                        operator, _ = paid.compile_packet(
                            past_request["source"], past_request["prev"], data, frozen_theta,
                            previous_direction[:, None],
                        )
                        old_state, old_jet = paid.apply(old_state, old_jet, operator)
                    np.testing.assert_allclose(old_state, state, atol=_TOL, rtol=0)
                    old_error = float(np.max(np.abs(old_jet[:, 0] - _projection(jet, previous_direction))))
                    assert old_error < _TOL
                    errors["retained_jet_only_new_receipts"] = max(
                        errors["retained_jet_only_new_receipts"], old_error
                    )
                    overlap = float(previous_direction @ direction)
                    naive = overlap * old_jet[:, 0]
                    orthogonal = np.array([-previous_direction[1], previous_direction[0]])
                    missing = (orthogonal @ direction) * _projection(jet, orthogonal)
                    np.testing.assert_allclose(exact - naive, missing, atol=_TOL, rtol=0)
                    record["rotation_degrees"] = float(np.degrees(np.arccos(min(1.0, abs(overlap)))))
                    record["no_archive_rotation_jet_error"] = _sqnorm(exact - naive)
                    record["no_archive_rotation_dlogit_error"] = _sqnorm(
                        paid.dlogit((exact - naive)[:, None], row["request"]["source"], row["request"]["prev"])
                    )
                retained = version, direction, restored_state, restored

            prediction, dlogits, error = _issue_check(paid, audit, known, state, jet, row, theta)
            errors["frozen_logit_finite_difference"] = max(errors["frozen_logit_finite_difference"], error)
            issued[ticket] = (prediction, dlogits, record)
        elif movement["kind"] == "refund":
            row = receipts[ticket]
            prediction, dlogits, record = issued.pop(ticket)
            data = bytes.fromhex(row["reply"]["data"])
            request = row["request"]
            frozen_theta = np.asarray(row["frozen_theta"])
            logical_index = int(ticket.rsplit(":", 1)[1])
            assert logical_index not in known and len(data) == request["n"]
            known[logical_index] = last_receipt = request, data, frozen_theta
            packets[logical_index], _ = paid.compile_packet(
                request["source"], request["prev"], data, frozen_theta, _IDENTITY
            )
            state, jet = _native_state(paid, audit, packets)
            reference_state, reference_jet = audit.oracle(known, _IDENTITY)
            np.testing.assert_allclose(reference_state, state, atol=_TOL, rtol=0)
            np.testing.assert_allclose(reference_jet, jet, atol=_TOL, rtol=0)
            errors["original_jet_vs_independent_oracle"] = max(
                errors["original_jet_vs_independent_oracle"], float(np.max(np.abs(reference_jet - jet)))
            )
            version += 1
            assert row["credit"]["settle_version"] == version
            assert row["report"]["pending"] == len(issued)
            assert wallet - row["credit"]["edit_fee"] == row["report"]["wallet"]
            grad = json.loads(row["credit"]["grad"])
            np.testing.assert_allclose(
                dlogits @ (prediction - paid.bits(data[0])), grad, atol=_TOL, rtol=0
            )
            if record is not None:
                record["next_actual_ticket"] = ticket
                record.update(_score_next(
                    paid, data[0], np.asarray(record["direction"]), prediction, dlogits, grad
                ))
                history.append(record)
            theta = np.asarray(json.loads(row["credit"]["theta_after"]))
        else:
            assert movement["kind"] in ("grant", "edit")
        assert paid.SAFE <= wallet <= paid.CAP

    assert not issued and version == len(known) == len(receipts)
    assert [row["sealed_version"] for row in history] == sorted(
        {row["sealed_version"] for row in history}
    )
    return history, dict(errors), version


def run(archive=None):
    """Return JSON-ready paired full-trace diagnostics."""
    archive = Path(archive) if archive else (
        Path(__file__).resolve().parents[2] / "lean" / "纯粹数学模型" / "解压"
    )
    result = {
        "scope": "same original full receipt and parameter schedules, not a rerun policy",
        "forecast": "original historical-context V21.32 forecast; no next request or reply in axis selection",
        "cost": "original exact full replay proxy with the original two-ticket holdback",
        "schedules": {},
    }
    with _original_sources(archive) as (paid, audit, paths):
        result["source_sha256"] = {name: _sha(path) for name, path in paths.items()}
        directory = paths["paid"].parent
        manifest = {item["file"]: item for item in json.loads((directory / "manifest.json").read_text())}
        threads = paid.torch.get_num_threads()
        paid.torch.set_num_threads(1)
        try:
            for schedule in ("sequential", "reverse"):
                path = directory / f"{schedule}_full.json.gz"
                digest = _sha(path)
                assert digest == manifest[path.name]["sha256"]
                rows, errors, receipts = _life(paid, audit, path)
                assert receipts == 48
                assert len(rows) == (47 if schedule == "sequential" else 23)
                paired = [row for row in rows if row["sealed_version"] % 2 == 0]
                assert len(paired) == 23
                result["schedules"][schedule] = {
                    "trace_sha256": digest, "receipts": receipts,
                    "error_max": errors, "all_points": _summary(rows),
                    "matched_pair_boundaries": _summary(paired),
                    "points": rows,
                }
        finally:
            paid.torch.set_num_threads(threads)
    return result


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2, allow_nan=False))
