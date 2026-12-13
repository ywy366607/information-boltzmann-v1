"""Execute the GOB-15 schedules with variable sharing of positive row directions.

The original clocks, candidate grammar, priors and selectors stay in the archive.
No tolerance is used for sharing. The 1e-14 and 1e-11 tests are observers only.
Run in a dedicated interpreter with -B, not in the real-world contact loop.
"""
from __future__ import annotations

import argparse
import copy
import gzip
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
GOB = ROOT / "lean/纯粹数学模型/解压/GOB-15/MengLi-GOB-15-labelled-transport-confluence"


def unique_rows(x):
    """A cheap sufficient test. Different roundoff paths may keep redundant rows."""
    x = np.ascontiguousarray(x)
    keys = x.view(np.dtype((np.void, x.dtype.itemsize * x.shape[1]))).ravel()
    _, idx, rev = np.unique(keys, return_index=True, return_inverse=True)
    return x[idx], rev.ravel()


class Factors:
    """Each logical row keeps its own mass. Only its conditional law may be shared."""

    def __init__(self, mass, ids, law):
        if not np.isfinite(mass).all() or mass.min() <= 0:
            raise ValueError("this witness requires positive live rows")
        self.mass = mass / mass.sum()
        self.ids = ids.astype(np.min_scalar_type(len(law) - 1), copy=False)
        self.law = law
        self.shape = (len(ids), law.shape[1])
        self.nbytes = self.mass.nbytes + self.ids.nbytes + self.law.nbytes
        for a in (self.mass, self.ids, self.law):
            a.flags.writeable = False

    @classmethod
    def encode(cls, x):
        mass = x.sum(1)
        law, ids = unique_rows(x / mass[:, None])
        return cls(mass, ids, law)

    def transport(self, left, audit):
        # X = C Q. Apply the original positive map to C, not to the latent rows.
        c = np.zeros((len(self), len(self.law)))
        c[np.arange(len(self)), self.ids] = self.mass
        y = left(c)
        mass = y.sum(1)
        recipes, ids = unique_rows(y / mass[:, None])
        # A copy or rescaling does not require recomputing the generators.
        idx = recipes.argmax(axis=1)
        blend = np.count_nonzero(recipes, axis=1) > 1
        law = self.law[idx]
        if blend.any():
            law[blend] = recipes[blend] @ self.law
        audit["max_coefficient_io_bytes"] = max(
            audit["max_coefficient_io_bytes"], c.nbytes + y.nbytes)
        audit["blends"] += int(blend.sum())
        audit["blend_dense_mac"] += int(blend.sum()) * self.law.size
        return Factors(mass, ids, law)

    def mark(self, row, audit):
        # Equal input law and identical frozen kernel suffice to share a product.
        assert row.hazard == 0 and len(row.models) == len(self)
        a, e = row.ticket.action, row.e
        keys = {}
        ids = []
        for i, model in zip(self.ids, row.models):
            ids.append(keys.setdefault((int(i), model.nodes[a]), len(keys)))
        ids = np.asarray(ids)
        source = [i for i, node in keys]
        op = np.stack([node.U if e is None else node.L[e] for i, node in keys])
        out = np.einsum("ix,ixy->iy", self.law[source], op)
        mass = out.sum(axis=1)
        audit["mark_logical"] += len(self)
        audit["mark_products"] += len(keys)
        audit["mark_calls"] += 1
        return Factors(self.mass * mass[ids], ids, out / mass[:, None])

    def copy(self):
        return self

    def __array__(self, dtype=None, copy=None):
        return (self.mass[:, None] * self.law[self.ids]).astype(dtype or float, copy=False)

    def __getitem__(self, k):
        return self.mass[k, None] * self.law[self.ids[k]]

    def __iter__(self):
        return iter(np.asarray(self))

    def __len__(self):
        return len(self.ids)

    def sum(self, *args):
        return np.asarray(self).sum(*args)

    def reshape(self, *args):
        return np.asarray(self).reshape(*args)

    def tolist(self):
        return np.asarray(self).tolist()


def components(x):
    # Two labels. The second row of the centred residual is minus the first.
    total = x.sum(axis=(-1, -2))
    u = x[..., 0, :].sum(-1) / total
    v = x.sum(-2) / total[..., None]
    d = x[..., 0, :] - (u * total)[..., None] * v
    return total, u, v, d


def separation(a, b):
    m, u, v, d = components(a)
    n, p, q, f = components(b)
    cross = (m * n / (m + n) * (u - p))[..., None] * (v - q)
    return d, f, cross


def pair(x, y):
    return np.stack((x[:, :6], y[:, :6]), axis=-2)


class Delta:
    """Signed correction for the six inherited rows, not a second source of evidence.

    Store X, the novel rows of Y and a factorisation of Y_common - scale X_common.
    The indexed correction is counted at every sample, including its index array.
    """

    def __init__(self, x, novel, scale, residual, stats):
        self.scale = scale
        width = x.shape[-1]
        d, ids = unique_rows(residual.reshape(-1, width))
        self.ids = ids.astype(np.uint8).reshape(x.shape[0], 6)
        total = x.sum() + novel.sum() + scale * x[:, :6].sum() + d[ids].sum()
        if not np.isfinite(total) or total <= 0:
            raise ValueError("contradiction")
        self.x, self.novel, self.d = x / total, novel / total, d / total
        self.shape = (len(x) * (x.shape[1] + 6 + novel.shape[1]), width)
        # scale: float64, n,m: two uint8. Layout tag charged outside for both layouts.
        self.nbytes = sum(a.nbytes for a in (self.x, self.novel, self.d, self.ids)) + 10
        stats["delta_built"] += 1
        for a in (self.x, self.novel, self.d, self.ids):
            a.flags.writeable = False

    @classmethod
    def open(cls, b, row, stats):
        n, m = row.sizes
        rho = float(row.T[0])
        x = b.reshape(8, n, -1)
        extra = (rho * x[:, :6].sum(1) + x[:, 6:].sum(1)) / (m - 6)
        return cls(x, np.repeat(extra[:, None], m - 6, axis=1), 1 - rho,
                   np.zeros_like(x[:, :6]), stats)

    def update(self, h, stats):
        x, y, delta = self.x, self.novel, self.d[self.ids]
        sx = x.mean(1, keepdims=True)
        sy = (self.scale * x[:, :6].sum(1) + delta.sum(1) + y.sum(1))[:, None]
        sy = sy / (6 + y.shape[1])
        innovation = h * (sy - self.scale * sx)
        return Delta((1-h)*x + h*sx, (1-h)*y + h*sy, self.scale,
                     (1-h)*delta + innovation, stats)

    def mark(self, row, stats):
        n = self.x.shape[1]
        assert row.hazard == 0
        nodes = np.asarray([m.nodes[row.ticket.action] for m in row.models], dtype=object)
        nodes = nodes.reshape(8, -1)
        keys, index = {}, []
        for i, p, q in zip(self.ids.flat, nodes[:, :6].flat, nodes[:, n:n+6].flat):
            assert p is q  # the original pair shares an immutable marked kernel
            index.append(keys.setdefault((int(i), p), len(keys)))
        direct = np.concatenate((self.x, self.novel), axis=1).reshape(-1, self.shape[1])
        data = np.concatenate((direct, self.d[[i for i, _ in keys]]))
        operators = list(np.concatenate((nodes[:, :n], nodes[:, n+6:]), axis=1).flat)
        operators.extend(k for _, k in keys)
        kernels = np.stack([k.U if row.e is None else k.L[row.e] for k in operators])
        out = np.einsum("ix,ixy->iy", data, kernels)
        raw = out[:len(direct)].reshape(8, -1, self.shape[1])
        delta = out[len(direct):][index].reshape(8, 6, -1)
        stats["mark_products"] += len(out)
        return Delta(raw[:, :n], raw[:, n:], self.scale, delta, stats)

    def copy(self):
        return self

    def __array__(self, dtype=None, copy=None):
        common = self.scale * self.x[:, :6] + self.d[self.ids]
        return np.concatenate((self.x, common, self.novel), axis=1).reshape(
            self.shape).astype(dtype or float, copy=False)

    def __len__(self):
        return self.shape[0]

    def reshape(self, *args):
        return np.asarray(self).reshape(*args)


def classes(r, stats, first, mode):
    OriginalBody, OriginalFork = r.LabelBody, r.LabelFork

    class Costs(OriginalBody):
        paired = None

        def issue(self, a):
            ticket = super().issue(a)
            if self.paired is not None:
                assert self.paired.g.issue(a) == ticket
                if a == 3 and self.diag["first_D"] is None:
                    self.diag["first_D"] = ticket.slot
            b = self.b
            size = b.nbytes + (1 if mode == "delta" else 0)
            stats["post_issue_rows"] += len(b)
            stats["post_issue_factor_bytes"] += size
            stats["post_issue_dense_bytes"] += len(b) * self.r * 8
            stats["post_issue_cheaper"] += int(size < len(b) * self.r * 8)
            stats["post_issue_count"] += 1
            if mode == "delta" and self.paired is not None:
                stats["trial_bytes"] += size
                stats["trial_dense_bytes"] += len(b) * self.r * 8
                stats["trial_physical_delta"] += int(isinstance(b, Delta))
            return ticket

        def settle(self, t, e):
            ok = super().settle(t, e)
            if self.paired is not None:
                assert self.paired.g.settle(t, e) == ok
            return ok

    class Adaptive(Costs):
        def advance(self, b, row):
            if isinstance(row, r.Issue):
                stats["mark_logical"] += len(b)
                stats["mark_calls"] += 1
                if isinstance(b, Delta):
                    new = b.mark(row, stats)
                else:
                    stats["mark_products"] += len(b)
                    return super().advance(b, row)
            elif isinstance(row, r.ForkEdit):
                new = Delta.open(b, row, stats)
            elif isinstance(b, Delta) and isinstance(row, r.LaneRenewal):
                new = b.update(row.h, stats)
            else:
                return super().advance(np.asarray(b), row)
            # A local payload comparison. Never discard a distinction for space.
            if new.nbytes >= len(new) * self.r * 8:
                stats["expanded_to_dense"] += 1
                return np.asarray(new)
            return new

    class Factored(Costs):
        def __init__(self, *args):
            super().__init__(*args)
            self.b = self.base = Factors.encode(self.b)

        def advance(self, b, row):
            if isinstance(row, r.Issue):
                return b.mark(row, stats)
            return b.transport(row.apply, stats)

        def birth_closure(self):
            prev = self.b
            t = super().birth_closure()  # inherit coefficients, models and pending log
            factored = prev.transport(lambda c: t.T @ c, stats)
            assert np.max(abs(np.asarray(factored) - self.b)) < 1e-12
            self.b = factored
            if not self.rows:
                self.base = self.b
            return t

        def issue(self, a):
            ticket = super().issue(a)
            b = self.b
            stats["post_issue_dirs"] += len(b.law)
            return ticket

    class Observer(r.LabelFork):
        def __init__(self, g, s):
            # Separate audit. Only change the split ratio; follow the published
            # issues and arrivals, including those pending before the fork.
            if mode == "delta":
                other = copy.copy(g)
                other.__class__ = OriginalBody
                other.rows = g.rows.copy()
                other.b, other.base = np.asarray(g.b).copy(), np.asarray(g.base).copy()
                g.paired = OriginalFork(other, s, rho=1 - g.nD / s.nD)
                g.diag = dict(first_D=None, first_separation=None, width=g.nD, slot=g.next)
            super().__init__(g, s)
            self.fresh = True
            stats["forks"] += 1
            stats["nonproportional_at_fork"] += self.common_rank()[0]
            stats["fork_rows"] += len(self.g.b)
            if mode == "law":
                stats["fork_directions"] += len(self.g.b.law)
            else:
                stats["fork_delta_vectors"] += len(g.b.d)

        def select(self, i):
            self.g.paired = None
            return super().select(i)

        def renew(self, h=r.H):
            g = self.g
            if g.paired is not None:
                g.paired.renew(h)
                count_balanced = g.paired.common_rank()[0]
                if count_balanced and g.diag["first_separation"] is None:
                    g.diag["first_separation"] = g.next
                if self.fresh:
                    g.diag["balanced_initial"] = count_balanced
            if not self.fresh:
                return super().renew(h)
            self.fresh = False
            x, y = self.split()
            carry = (1 - h) * pair(x, y)
            incoming = h * pair(x.mean(1, keepdims=True), y.mean(1, keepdims=True))
            d, f, cross = separation(carry, incoming)
            super().renew(h)
            after = pair(*self.split())
            total, _, _, residual = components(after)
            err = float(np.max(abs(d + f + cross - residual)))
            assert err < 1e-12 and abs(after - (carry + incoming)).max() < 1e-12
            # Same absolute minor threshold as GOB-15. No change to the run.
            def count(z):
                return int((abs(z * total[..., None]).max(-1) > 1e-14).sum())

            n = self.common_rank()[0]
            assert n == count(residual)
            entry = g.diag if mode == "delta" else {}
            entry.update(slot=g.next, cells=total.size, carry=count(d), incoming=count(f),
                         interaction=count(cross), observed=n, identity_error=err)
            first.append(entry)
            stats["first_renew_rows"] += len(self.g.b)
            if mode == "law":
                stats["first_renew_dirs"] += len(self.g.b.law)
            else:
                entry["shared_corrections"] = len(g.b.d)
                stats["first_renew_delta_vectors"] += len(g.b.d)

        def forecast(self, a):
            # What would forcing a shared law change at this actual public query?
            forecast = super().forecast(a)
            x, y = self.split()
            _, _, _, d = components(pair(x, y))
            models = self.models(0)
            effects = np.stack([m.nodes[a].L[0].sum(-1) for m in models])
            effects = effects.reshape(8, self.n, -1)[:, :6]
            value = float((d * effects).sum())
            error = abs(value) / min(x.sum(), y.sum())
            if mode == "delta":
                # Explicit shadow read of the forced sharing, no action is sent.
                alt = []
                for i, (view, sign) in enumerate(((x, -1), (y, 1))):
                    bad = view.copy()
                    bad[:, :6] += sign * d
                    read = np.stack([m.nodes[a].L[0].sum(-1) for m in self.models(i)])
                    alt.append((bad.reshape(-1, self.g.r) * read).sum() / bad.sum())
                assert abs(error - abs(forecast[:, 0] - alt).max()) < 1e-12
            stats["issued_under_fork"] += 1
            stats["read_would_change"] += int(error > 1e-11)
            stats["max_read_error"] = max(stats["max_read_error"], float(error))
            return forecast

    return (Factored if mode == "law" else Adaptive), Observer


def execute(job):
    file, mode = job
    if str(GOB) not in sys.path:
        sys.path.insert(0, str(GOB))
    import run15 as r

    with gzip.open(file, "rt", encoding="utf-8") as stream:
        ref = json.load(stream)
    stats = Counter()
    first = []
    old = r.LabelBody, r.LabelFork
    params = {k: ref[k] for k in ("train", "seed", "world", "required", "renew", "T")}
    try:
        r.LabelBody, r.LabelFork = classes(r, stats, first, mode)
        out = r.run(**params)
    finally:
        r.LabelBody, r.LabelFork = old
    for k in ("commits", "duplicates", "selection_pending", "tail", "hits", "net"):
        assert out[k] == ref[k], k
    for entry, orig in zip(out["trials"], ref["trials"], strict=True):
        for k in ("start", "end", "word", "choice", "outstanding", "n", "D"):
            assert entry[k] == orig[k], k
    peak = float(abs(np.array(out["final"]) - np.array(ref["final"])).max())
    for a, b in zip(out["rows"], ref["rows"], strict=True):
        for k in ("t", "done", "ed", "wallet"):
            assert a[k] == b[k], k
        if a["program"] is not None:
            assert list(a["program"][1:]) == b["program"][1:]
            peak = max(peak, abs(a["program"][0] - b["program"][0]))
        else:
            assert b["program"] is None
        for p, q in zip(a["events"], b["events"], strict=True):
            assert p[:3] == q[:3] and p[4] == q[4]
            peak = max(peak, float(abs(np.asarray(p[3]) - q[3]).max()))
    assert peak < 1e-10 and stats["post_issue_count"] == ref["commits"]
    return dict(file=file.name, parameters=params, reference_max=peak,
                two_body_error=out["error"], pending_on_choice=out["selection_pending"],
                accepts=sum(t["choice"] for t in out["trials"]), stats=dict(stats), first=first)


def run(workers=1, limit=None, mode="delta"):
    files = sorted(GOB.glob("flow15_*.json.gz"))
    assert len(files) == 21
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(execute, [(file, mode) for file in files[:limit]]))
    return dict(mode=mode, scope="GOB-15 public decisions, exact sharing, inherited generator and clocks",
                flows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--mode", choices=("law", "delta"), default="delta")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.workers, args.limit, args.mode)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("matched", len(result["flows"]), "archive schedules")

