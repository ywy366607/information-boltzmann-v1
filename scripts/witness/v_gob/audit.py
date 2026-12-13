"""Cross-check the archived V / GOB contracts on the same public programs."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import importlib
import json
from pathlib import Path
import sys
import time

import numpy as np

from scripts.witness.v_gob.conditional_effects import Frame, Reading
from scripts.witness.v_gob.effect_stream_audit import run_streams
from scripts.witness.v_gob.effect_crosswalk import compare
from scripts.witness.v_gob.effect_edit_audit import run_edits


ROOT = Path(__file__).resolve().parents[3]
ARCHIVE = ROOT / "lean" / "纯粹数学模型"


@contextmanager
def archive_imports(*paths: Path):
    """The published reference scripts use sibling imports and edit sys.path."""
    previous = sys.path.copy()
    names = {p.stem for path in paths for p in path.glob("*.py")}
    names.update(p.name for path in paths for p in path.iterdir() if p.is_dir())
    shadowed = {k: v for k, v in sys.modules.items() if k.split(".")[0] in names}
    for key in shadowed:
        del sys.modules[key]
    sys.path[:0] = [str(path) for path in paths]
    try:
        yield
    finally:
        sys.path[:] = previous
        for key in list(sys.modules):
            if key.split(".")[0] in names:
                del sys.modules[key]
        sys.modules.update(shadowed)


def forecast_layers(kernels: np.ndarray, ports: tuple[int, ...], depth: int) -> list[Frame]:
    """Pull back the child's whole state through the action and its public mark."""
    models, _, marks, size, _ = kernels.shape
    mass = np.ones((models * size, 1))
    levels = [Frame.compile({"end": Reading(mass)})]
    for _ in range(depth):
        future = levels[-1].basis.reshape(models, size, -1)
        readings = {}
        for port in ports:
            if not np.allclose(kernels[:, port].sum(axis=(1, 3)), 1, rtol=0, atol=1e-12):
                raise ValueError("incomplete outcome law")
            for mark in range(marks):
                block = kernels[:, port, mark]
                if np.any(block < 0):
                    raise ValueError("negative kernel")
                joint = (block @ future).reshape(len(mass), -1)
                if joint[:, 0].any():
                    readings[port, mark] = Reading(joint)
        levels.append(Frame.compile(readings))
    return levels


def policy_value(levels, state, tree, reward, costs):
    """One public decision tree. Only coordinates cross a mark boundary."""
    kind, port, *children = tree
    frame = levels[-1]
    if kind == "goal":
        probability = frame.forecast(state, (port, children[0]))[0]
        return reward * probability - costs[port]
    value = -costs[port]
    for mark, child in enumerate(children):
        branch = frame.forecast(state, (port, mark))
        if branch[0] <= 0:
            raise ArithmeticError("archived branch should have positive support")
        successor = branch / branch[0]
        value += branch[0] * policy_value(levels[:-1], successor, child, reward, costs)
    return value


def edit_witness(old_kernels, levels, kernels, birth):
    """Ask whether the old C-only memory suffices once closure D becomes available."""
    prior = forecast_layers(old_kernels, (2,), len(levels) - 1)[-1]
    pullback = birth @ levels[-1].basis
    needed = Frame.compile({"edit": Reading(pullback)})
    change = prior.transfer(needed)
    # A possible lost distinction is the probability of a positive reply to D.
    positive = birth @ kernels[:, 3, 1].sum(axis=2).reshape(-1)
    lost = change.missing @ (change.missing.T @ positive)
    if np.linalg.norm(lost) < 1e-10:
        raise AssertionError("the new port already factors through the old memory")
    # Two mixtures differ only along the erased direction. Place the centre
    # where the replies to C and D cost the same and have equal expected value.
    advantage = positive - birth @ kernels[:, 2, 1].sum(axis=2).reshape(-1)
    direction = change.missing @ (change.missing.T @ advantage)
    centre = np.full(len(advantage), 1 / len(advantage))
    diff = centre @ advantage
    extreme = np.argmin(advantage) if diff >= 0 else np.argmax(advantage)
    if advantage.min() >= 0 or advantage.max() <= 0:
        raise AssertionError("no public reversal for this pair")
    weight = diff / (diff - advantage[extreme])
    centre *= 1 - weight
    centre[extreme] += weight
    delta = direction * (0.9 / np.max(np.abs(direction) / centre))
    pair = [centre - delta, centre + delta]
    old_states, outcomes = [], []
    for b in pair:
        s = prior.encode(b)
        old_states.append(s)
        upgraded = change.apply(s, b @ change.missing)
        moved = needed.forecast(upgraded, "edit")
        np.testing.assert_allclose(moved, levels[-1].encode(b @ birth), atol=1e-10, rtol=0)
        outcomes.append([float(levels[-1].forecast(moved, (a, 1))[0]) for a in (2, 3)])
    gap = float(np.max(np.abs(old_states[0] - old_states[1])))
    if gap > 1e-10 or np.argmax(outcomes[0]) == np.argmax(outcomes[1]):
        raise AssertionError("expected indistinguishable old states and different choices")
    return dict(old_dimensions=prior.basis.shape[1] - 1,
                pre_edit_required=needed.basis.shape[1] - 1,
                supplementary=change.missing.shape[1], old_state_gap=gap,
                positive_C_D=outcomes, min_prior=float(np.min(pair)))


def _modular_rank(values: np.ndarray, prime: int) -> int:
    """Same modular minor argument as V21.20, independent of its 673-model grammar."""
    a = values.copy() % prime
    rank = 0
    for col in range(a.shape[1]):
        pivots = np.flatnonzero(a[rank:, col])
        if pivots.size:
            pivot = rank + pivots[0]
            a[[rank, pivot]] = a[[pivot, rank]]
            factor = pow(int(a[rank, col]), -1, prime)
            a[rank, col:] = a[rank, col:] * factor % prime
            below = a[rank + 1:, col:]
            below[:] = (below - below[:, :1] * a[rank, col:]) % prime
            rank += 1
            if rank == a.shape[0]:
                break
    return rank


def _reachable(laws: np.ndarray, prime: int, steps: int, target: int) -> tuple[list[int], list[np.ndarray]]:
    """Rank at each fixed time over action / observed-mark words from a uniform row.

    This is a structural test of the public port algebra, not the scheduled policy.
    An overall nonzero row factor is immaterial to rank.
    """
    size = laws.shape[0] * laws.shape[-1]
    frontier = np.ones((1, laws.shape[0], 1, laws.shape[-1]), dtype=np.int64)
    rows = [frontier.reshape(1, size)]
    ranks = [1]
    for _ in range(steps):
        frontier = np.concatenate([frontier @ laws[:, a, m] % prime
                                   for a in range(laws.shape[1])
                                   for m in range(laws.shape[2])])
        rows.append(frontier.reshape(-1, size))
        rank = _modular_rank(rows[-1].T, prime)
        ranks.append(rank)
        if rank == target:
            break
    return ranks, rows


def rank_certificate(atoms, models):
    """Lower bounds over Q for the exact row-normalised dyadic input kernels."""
    depth = 5
    prime = 1_000_003

    def rational(value):
        num, den = float(value).as_integer_ratio()
        return num * pow(den, -1, prime) % prime

    k = np.vectorize(rational, otypes=[np.int64])(atoms)
    for action, block in enumerate(k):
        for row, mass in enumerate(block.sum(axis=(0, 2))):
            k[action, :, row] = block[:, row] * pow(int(mass), -1, prime) % prime

    def word(symbols):
        matrix = np.eye(k.shape[-1], dtype=np.int64)
        for a in symbols[:-1]:
            matrix = matrix @ k[a].sum(axis=0) % prime
        return matrix @ k[symbols[-1]] % prime

    # Six equiweighted closures per C, in GOB-9 birth order.
    laws = np.stack([[word(g.C.word), word(g.D.word)] for g in models])
    unit = np.ones((len(models), k.shape[-1], 1), dtype=np.int64)
    columns = unit
    last = unit
    ranks, pulled = [1], [1]
    for step in range(depth):
        # Keep all shorter tests. The equation L_0 1 + L_1 1 = 1
        # permits one last-mark choice for each new action suffix.
        if step == 0:
            frontier = [laws[:, a, 1] @ columns % prime for a in range(2)]
        else:
            frontier = [laws[:, a, m] @ last % prime for a in range(2) for m in range(2)]
        last = np.concatenate(frontier, axis=2)
        columns = np.concatenate((columns, last), axis=2)
        width = columns.shape[-1]
        # Scaling the edit pullback by six leaves its rank unchanged.
        earlier = columns.reshape(8, 6, 8, width).sum(axis=1)
        ranks.append(_modular_rank(columns.reshape(-1, width), prime))
        pulled.append(_modular_rank(earlier.reshape(-1, width), prime))
    bound = len({(g.C.word, g.D.word) for g in models}) * k.shape[-1]
    upper = [min(bound, 1 + 2 * (4**h - 1) // 3) for h in range(depth + 1)]
    if ranks != upper or pulled != [min(64, n) for n in upper]:
        raise AssertionError("modular lower bound does not close the dimension interval")
    # C is unchanged by every closure, so these columns belong to the
    # three-step pre-edit test span. Certify its subspace dimension too.
    last = laws[:, 0, 1] @ unit % prime
    c_only = [unit, last]
    for _ in range(2):
        last = np.concatenate([laws[:, 0, m] @ last % prime for m in range(2)], axis=2)
        c_only.append(last)
    prior = np.concatenate(c_only, axis=2).reshape(8, 6, 8, 8)
    if np.any(prior != prior[:, :1]):
        raise AssertionError("the added closure changed an old C reading")
    old_rank = _modular_rank(prior[:, 0].reshape(-1, 8), prime)
    if old_rank != 8:
        raise AssertionError("C alone did not reach the three-step upper bound")
    old_laws = laws.reshape(8, 6, 2, 2, 8, 8)[:, 0, :1]
    old_reach, old_rows = _reachable(old_laws, prime, 6, 64)
    new_reach, _ = _reachable(laws, prime, 5, bound)
    demand = columns[:, :, :43].reshape(8, 6, 8, 43).sum(axis=1).reshape(64, 43)
    past_future = []
    for t in range(len(old_reach)):
        rows = old_rows[t]
        past_future.append((_modular_rank(rows @ prior[:, 0].reshape(64, 8) % prime, prime),
                            _modular_rank(rows @ demand % prime, prime)))
    if (old_reach != [2**t for t in range(7)]
            or new_reach != [min(bound, 4**t) for t in range(6)]
            or past_future != [(min(n, old_rank), min(n, pulled[3])) for n in old_reach]):
        raise AssertionError("rank bound not attained at the declared public time")
    return dict(prime=prime, ranks_including_mass=ranks, pre_edit_ranks=pulled,
                reachable_C=old_reach, reachable_CD=new_reach, three_step_pair=past_future,
                extra_for_D_by_age=[b - a for a, b in past_future],
                c_only_rank_including_mass_at_three=old_rank)


def run_gob(root: Path) -> dict:
    folder = root / "合卷/GOB-13-dual-effect-confluence"
    with archive_imports(folder, folder / "inherited"):
        ref = importlib.import_module("tree_witness")
        edits = run_edits(folder, ref)
    archived = json.loads((folder / "tree_witness.json").read_text(encoding="utf8"))
    rng = np.random.default_rng(741)
    rows = []
    programs = 0
    error = 0.0
    for seed in (11, 22, 33):
        original = ref.ReopenBody(ref.load(seed), "linked")
        before = np.array([x.Q for x in original.models])
        birth = np.kron(original.birth_closure(), np.eye(original.r))
        kernels = np.array([x.Q for x in original.models])
        ports = (2, 3)
        complete = forecast_layers(kernels, ports, 5)
        levels = complete[:4]
        revision = edit_witness(before, levels, kernels, birth)
        priors = [ref.norm(rng.random(original.b.shape)) for _ in range(4)]
        bridge = compare(root, ref, original, priors, ports)
        for i, b in enumerate(priors):
            state = levels[-1].encode(b.reshape(-1))
            trees = ref.trees(ports, i % 2, 2)
            values = [policy_value(levels, state, t, ref.REWARD, ref.COST) for t in trees]
            independent = [ref.forward(b, kernels, t) for t in trees]
            error = max(error, float(np.max(np.abs(np.subtract(values, independent)))))
            row = next(x for x in archived["rows"] if x["seed"] == seed and x["i"] == i)
            if abs(max(values) - row["best"]) > 1e-10:
                raise AssertionError("best program differs from the archived optimum")
            programs += len(trees)
        coordinates = [x.basis.shape[1] - 1 for x in complete]
        before_edit = [int(np.linalg.matrix_rank(birth @ x.basis, tol=1e-10)) - 1
                       for x in complete]
        words = {(x.C.word, x.D.word) for x in original.models}
        upper_bound = len(words) * original.r - 1
        certified = rank_certificate(ref.load(seed), original.models)
        if (coordinates != [n - 1 for n in certified["ranks_including_mass"]]
                or before_edit != [n - 1 for n in certified["pre_edit_ranks"]]):
            raise AssertionError("compiled and certified dimensions differ")
        retained = sum(block.nbytes for x in levels for block in x.maps.values())
        rows.append(dict(seed=seed, input_mass_entries=int(original.b.size),
                         dimensions_by_horizon=coordinates, rank_at_old_entrance=before_edit,
                         word_pair_count=len(words), quotient_bound=upper_bound,
                         rational_normalized_certificate=certified,
                         depth3_encoder_bytes=levels[-1].basis.nbytes,
                         depth3_transition_bytes=retained,
                         reconstruction_error=max(x.error for x in complete), edit=revision,
                         v214_v219_gob13=bridge))
    if error > 1e-10 or programs != archived["programs"]:
        raise AssertionError("public program comparison failed")
    return dict(programs=programs, max_value_error=error, kernels=rows, edits=edits,
                fixed_streams=run_streams(folder, ref))


def main():
    if not __debug__:
        raise RuntimeError("the historical verifiers require assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--outbox", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    start = time.perf_counter()
    from scripts.witness.v_gob.effect_recovery_audit import run_recovery
    from scripts.witness.v_gob.recurrence import run_budget
    report = {"GOB13": run_gob(args.archive), "V212": run_recovery(args.archive),
              "V2127": run_budget(args.archive, archive_imports)}
    if args.outbox is not None:
        from scripts.witness.v_gob.effect_replay import replay
        port = next(args.archive.glob("解压/V21.29/*/research/v2129_living_boundary"))
        native = next(args.archive.glob("解压/V20.1/*/research/v201_credit"))
        with archive_imports(port, native):
            runtime = importlib.import_module("runtime")
        report["receipt_replay"] = replay(args.outbox, runtime)
    report["wall_seconds"] = time.perf_counter() - start
    text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf8")
    print(text)


if __name__ == "__main__":
    main()
