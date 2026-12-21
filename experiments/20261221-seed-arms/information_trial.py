"""One public renewal only, expires 2026-12-24. No changes to frozen S0."""
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from .s0 import S0, _ALNUM


def continuation(effects, ready, fresh, horizon):
    """Expected contacts until horizon. Uniform over distinct observable laws.
    A later mandatory ask also teaches. Waiting wins ties.
    """
    laws = tuple(sorted(set(effects)))
    if not laws or horizon < 1:
        return None
    width = len(fresh)

    @lru_cache(None)
    def cost(group, left, certified):
        if not left:
            return 0.
        total = 0.
        for i in range(width):
            parts = split(group, i)
            if certified and len(parts) == 1:
                total += cost(group, left-1, True)
            else:
                total += 1 + after(group, parts, left-1)
        return total / width

    def split(group, i):
        parts = defaultdict(list)
        for row in group:
            parts[row[i]].append(row)
        return tuple(tuple(rows) for rows in parts.values())

    def after(group, parts, left):
        return sum(len(rows)*cost(rows, left, True) for rows in parts)/len(group)

    wait = cost(laws, horizon, ready)
    options = [(1+after(laws, split(laws, i), horizon), i)
               for i, ok in enumerate(fresh) if ok]
    if not options:
        return None
    ask, i = min(options)
    return wait, ask, i


class JointPractice(S0):
    """Same decision in both arms. Only the upstream formation cut differs."""
    def _practice(self, preview):
        st = self.st
        q = preview.__self__
        # Reconsider after new evidence only. Save the cursor in S0's checkpoint.
        seen = st.setdefault("valued", {})
        best = None
        for name, (first, tasks) in sorted(st["seen"].items()):
            count = sum(len(st.get(k, {}).get(name, ())) for k in ("checks", "history"))
            stamp = [tasks, count]
            if seen.get(name) == stamp or st["tick"] - st["practising"].get(name, -10000) < 64:
                continue
            if any(job[0] == "ask" and job[2] == name
                   for stage in ("sent", "bound") for job in st[stage].values()):
                continue
            seen[name] = stamp
            # No replay RNG consumption, no registry or future task access.
            salt = f"{name}/{tasks}/{count}".encode()
            labels = sorted(_ALNUM, key=lambda c: sha256(salt+c.encode()).digest())
            panel = tuple("".join(labels[:n]) for n in (4,5,6))
            forecast = q.infer(name, panel[0], panel=panel)
            rate = tasks / max(1, st["tick"]-first+1)
            horizon = min(3, int(rate*self.horizon))
            quote = continuation(forecast.get("effects", ()), forecast.get("ready"),
                                 forecast.get("fresh", ()), horizon)
            if quote is None:
                q.audit["unpriced"] += 1
                continue
            wait, ask, i = quote
            q.audit["priced"] += 1
            q.audit["wait_contacts"] += wait
            q.audit["ask_contacts"] += ask
            if wait-ask > 1e-10 and (best is None or wait-ask > best[0]):
                best = wait-ask, name, panel[i]
        if best is None:
            return b""
        gain, name, x = best
        guess = self._answer(name, x, preview)
        st["practising"][name] = st["tick"]
        st["counts"]["practice"] += 1
        q.audit["predicted_saving"] += gain
        return self._emit(["ask", None, name, x, guess], f"→{name}：{x}\n")

