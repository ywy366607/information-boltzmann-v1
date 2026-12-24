"""Settlement reading v1 (R-001, platform F2; a mechanism, versioned, not a contract).

Credit is triggered only by facts she has received: the bytes she observed and her own issue
records. Nothing here reads the examiner's ledger (no ``obligation_*`` records, no
``action_id`` the world wrote down for itself).

What v1 reads, line by line, in the order the lines reached her:

* a task notice: a person's line whose text starts with ``#T `` (the tick of the first one is
  kept; every person who posted one is a delegator of T);
* a verdict: ``Task T done.`` / ``Task T wrong.`` / ``Task T expired.`` said by a delegator of T,
  either as an ordinary line or as a receipt ``【回执 行动号=A 来自=X】`` (the L2 configuration
  delivers settlements as receipts), timed at the tick it reached her (the world grades at ``g``;
  the notice arrives at ``g + 1`` or later). A verdict on a task she was never shown is not read;
* a membrane confirmation ``签发 拍=N 行动号=A`` of her own act at tick ``N``. Her act is the
  membrane's frame ``→name：content`` (first line); when ``content`` starts with ``#T`` and ``name``
  is a delegator of T, the confirmed act is her claim on T. (The same reading the world applies to
  a delivery, ``tasks.py`` ``is_task_delivery``: public address format, no hidden state.)

Attribution of a verdict on T: the act named by the receipt, if the verdict came as a receipt and
names one of her claims on T; else her first confirmed claim on T issued at or after the tick she
was shown T and before the verdict reached her. Without one: "her record has no act that settled
it", and no policy credit.

Three settlement states (F2 contract): measured (verdict received), pending (shown, no verdict;
never scored 0), censored (still pending when her life ends; reported with its bound). Expiry is a
measured outcome the world gave, not censoring.

This reading is written by the host for her: an "外界来定" residue. Deletion condition: her value
prediction (F3) predicts settlements from the raw text, and in a fork with this reader cut her
credit still comes back.
"""
from __future__ import annotations

import re

RULE = 'settle_read.v1'
TAGGED = re.compile(r'【([^】]*)】([^\n]*)\n?')
TASK = re.compile(r'#(\S+) ')
VERDICT = re.compile(r'Task (\S+) (done|wrong|expired)\.')
ISSUED = re.compile(r'签发 拍=(\d+) 行动号=(\S+)')
NOT_ISSUED = re.compile(r'未签发 拍=(\d+)')
RECEIPT = re.compile(r'回执 行动号=(\S+) 来自=(\S+)')
MEMBRANE = '界膜'
ARROW, COLON = '→', '：'
NOT_A_PERSON = (MEMBRANE, 'world', 'bystander')
OWN_HORIZON = 64  # ticks an unconfirmed act of hers waits for its confirmation line
BOUND = (-1.0, 1.0)  # a censored verdict could have been anything the reward scale allows


def frame(out: bytes) -> tuple[str, str] | None:
    """(name, content) of her act in the membrane's frame ``→name：content``, else None."""
    first = out.decode('utf-8', 'replace').split('\n', 1)[0].rstrip('\r')
    if not first.startswith(ARROW) or COLON not in first:
        return None
    name, content = first[len(ARROW):].split(COLON, 1)
    return name, content.strip()


def task_of(content: str) -> str | None:
    return content[1:].split(None, 1)[0] if content.startswith('#') and len(content) > 1 else None


class Received:
    def __init__(self):
        self.shown: dict[str, dict] = {}  # task -> {'tick': first notice, 'by': [delegators]}
        self.verdicts: dict[str, dict] = {}  # task -> {'status', 'tick', 'receipt': action id or None}
        self.claims: dict[str, list] = {}  # task -> [(issue tick, action id, addressee)] her confirmed acts
        self.own: dict[int, tuple] = {}  # issue tick -> (addressee, task), while awaiting confirmation
        self.pending: dict[str, int] = {}  # shown, no verdict yet: task -> shown tick (small, per tick)
        self.fresh: list[str] = []  # verdicts not yet handed to the body
        self.unread = 0  # verdict lines on tasks she was never shown (not read)

    # -- her own acts ---------------------------------------------------------------------------
    def issue(self, tick: int, out: bytes) -> None:
        """Her chosen bytes at ``tick`` (the same bytes her issue record holds, R-002)."""
        f = frame(out)
        if f is not None and (task := task_of(f[1])) is not None:
            self.own[tick] = (f[0], task)
        for t in [t for t in self.own if t < tick - OWN_HORIZON]:
            del self.own[t]

    # -- what reached her -----------------------------------------------------------------------
    def observe(self, tick: int, obs: bytes) -> None:
        text = obs.decode('utf-8', 'replace')
        for m in TAGGED.finditer(text):
            source, body = m.group(1), m.group(2)
            if source == MEMBRANE:
                if (i := ISSUED.search(body)) is not None:
                    self._confirmed(int(i.group(1)), i.group(2))
                elif (n := NOT_ISSUED.search(body)) is not None:
                    self.own.pop(int(n.group(1)), None)
                continue
            receipt = None
            if (r := RECEIPT.match(source)) is not None:
                receipt, source = r.group(1), r.group(2)
            elif source in NOT_A_PERSON or source.startswith('回执'):
                continue
            if receipt is None and (t := TASK.match(body)) is not None:
                seen = self.shown.setdefault(t.group(1), {'tick': tick, 'by': []})
                if source not in seen['by']:
                    seen['by'].append(source)
                if t.group(1) not in self.verdicts:
                    self.pending.setdefault(t.group(1), seen['tick'])
                continue
            v = VERDICT.fullmatch(body.strip())
            if v is None:
                continue
            task, status = v.group(1), v.group(2)
            seen = self.shown.get(task)
            if seen is None:
                self.unread += 1
                continue
            if task in self.verdicts or source not in seen['by']:
                continue  # one verdict per task, and only from a person who gave it
            self.verdicts[task] = {'status': status, 'tick': tick, 'receipt': receipt}
            self.pending.pop(task, None)
            self.fresh.append(task)

    def _confirmed(self, tick: int, aid: str) -> None:
        own = self.own.pop(tick, None)
        if own is not None:
            self.claims.setdefault(own[1], []).append((tick, aid, own[0]))

    # -- for the body ---------------------------------------------------------------------------
    def take(self) -> list[dict]:
        """Rows for verdicts received since the last call, attributed from her own record."""
        rows = []
        for task in self.fresh:
            v, seen = self.verdicts[task], self.shown[task]
            row = {'task_id': task, 'status': v['status'], 'closed': v['tick'],
                   'opened': seen['tick'], 'action_id': None, 'rule': RULE}
            by = {p.lower() for p in seen['by']}
            mine = [(t, a) for t, a, to in self.claims.get(task, [])
                    if to.lower() in by and seen['tick'] <= t < v['tick']]
            named = [a for t, a in mine if a == v.get('receipt')]
            if named:
                row['action_id'] = named[0]
            elif mine:
                row['action_id'] = min(mine)[1]
            else:
                row['why'] = 'her record has no act that settled it'
            rows.append(row)
        self.fresh = []
        return rows

    def pending_since(self, default: int) -> int:
        """Earliest tick at which she was shown a task whose verdict has not reached her."""
        return min(self.pending.values(), default=default)

    def outstanding(self) -> list[dict]:
        """Pending tasks; at the end of her life these are censored, with the reward bound."""
        return [{'task_id': k, 'shown': t, 'state': 'pending', 'bound': BOUND} for k, t in sorted(self.pending.items())]

    def state(self) -> dict:
        return {'shown': self.shown, 'verdicts': self.verdicts, 'claims': self.claims, 'own': self.own,
                'pending': self.pending, 'fresh': self.fresh, 'unread': self.unread}

    def load(self, st: dict) -> None:
        self.shown, self.verdicts = dict(st['shown']), dict(st['verdicts'])
        self.claims = {k: list(v) for k, v in st['claims'].items()}
        self.own, self.fresh = dict(st['own']), list(st['fresh'])
        self.pending, self.unread = dict(st['pending']), int(st['unread'])
