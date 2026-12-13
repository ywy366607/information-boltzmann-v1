"""Frozen V21.28 admission audit and first-use V21.35 parameter control."""
from __future__ import annotations

from collections import Counter
from functools import lru_cache

from ..edit_use_cut import issued_batches, direct
from ..use_time_report import loss, module, read_trace
from .requirements import Stock, from_options, one, sequence, Phase, free


# Values in V21.28 integer ticks. can() always protects RES as well.
RES, UNIT, PROBE, BOUND = 1000, 1000, 5000, 200
SIZE, WIDTH = 32, 4
PRICE = dict(decodes=25, lookups=3, birth_blocks=6, evictions=3,
             resident_block_calls=1, stacks=13)
MISS = WIDTH*(25+3+6+3)+SIZE+13
HIT = WIDTH*3+SIZE+13


def certify_read_set():
    # Symbolic factor identities from V21.24 read/entry, then commit.
    # Each tag names a four-mask LRU access. The PREVIOUS key in
    # a commit is the same object last returned as a successor.
    prefix = ("f","f","e0","f","e1","f","e2")
    tags = prefix*2 + ("f","a","a","b","b","c")
    recent = {}
    reuse = []
    for i,key in enumerate(tags):
        # Even a mask accessed FIRST on the last visit and LAST now
        # has at most (i-j+1)*WIDTH-1 distinct intervening competitors.
        reuse.append(key in recent and (i-recent[key]+1)*WIDTH <= SIZE)
        recent[key] = i
    assert all(reuse[7:14])
    return reuse


def factor(bound):
    return Phase(RES+BOUND, bound)


@lru_cache(None)
def shadow_requirement(size, protect_update, specialized):
    """What has to be in the wallet BEFORE deciding on the comparison?
    Split off a paid later update as a separate protected purpose.
    """
    if not 1 <= size <= SIZE:
        raise ValueError("no certified shared cache")
    reuse = certify_read_set()
    comparison = [Phase(RES+UNIT, UNIT)]
    comparison += [factor(25+size if specialized else BOUND) for _ in range(7)]
    commits = []
    for i in range(14,20,2):
        commits.append(Phase(RES+PROBE+2*BOUND,PROBE))
        for hit in reuse[i:i+2]:
            commits.append(factor((HIT if hit else MISS) if specialized else BOUND))
    tail = one(0,RES+UNIT*int(protect_update))
    # All costs are nonnegative. The three-probe path bounds shorter paths.
    requirement = sequence(comparison+commits).before(tail)
    if not specialized and not protect_update:
        assert requirement == one(0,19600)
    return requirement


def finance():
    """Fixed ledgers only. Never call a retrospective action an actual receipt."""
    result = {}
    for cap in [22,28]:
        name = "credit_21" + ("_cap22" if cap==22 else "") + ".json.gz"
        archive = read_trace(module("V21.28")/name)
        total = Counter()
        flows = []
        for meta,rows in archive:
            assert meta["cap"]==cap and meta["mode"]=="credit"
            count = Counter()
            wallet = cap*UNIT
            for row in rows:
                count["tasks"] += 1
                wallet = min(cap*UNIT,wallet+meta["grant"]*UNIT)
                assert wallet == row["opening"] and row["arm"]==4
                size, visited, quote, original, extra = None, 0, None, None, 0
                for kind,cost,data in row["ledger"]:
                    assert cost>=0 and wallet-cost>=RES
                    if kind=="factor":
                        work = data["work"]
                        assert cost == sum(PRICE[k]*v for k,v in work.items()) <= MISS
                        assert data["mode"]=="shared" and work["lookups"]==4
                        size = work["resident_block_calls"]
                        if original=="shadow" and visited < 14:
                            assert original=="shadow" and cost==quote and work["decodes"]==0
                            count["verified_repeated_reads"] += 1
                        visited += 1
                    elif kind in ("expire","shadow"):
                        assert size and visited==7 and quote is None
                        quote = 25+size
                        original = kind
                        count[kind] += 1
                        assert (kind=="shadow") == shadow_requirement(size,False,False).holds(Stock(0,wallet))
                        if kind=="expire":
                            provision = one(0,wallet)
                            first = shadow_requirement(size,False,True).given(provision)
                            second = shadow_requirement(size,True,True).given(provision)
                            count["can_compare"] += int(first==free)
                            count["can_protect_update"] += int(second==free)
                            # A comparison, when replayed, makes the SAME seven
                            # accesses again. It leaves LRU contents and order intact.
                            # Suffix only used as a separate hindsight audit below.
                            extra = UNIT+7*quote
                            if second==free:
                                count["additional_ticks_for_protected"] += extra
                    wallet -= cost
                assert wallet == row["wallet"]
                if original=="expire":
                    assert row["update"]
                    count["would_breach_preserving_update"] += int(wallet-extra<RES)
                    if second==free:
                        assert wallet-extra>=RES
                count["refresh"] += int(row["refresh"])
            assert count["verified_repeated_reads"]==7*count["shadow"]
            flows.append(dict(seed=meta["seed"],**count))
            total.update(count)
        result[str(cap)] = dict(total=dict(total),flows=flows)
    return result


def parameters():
    """Keep the four EXACT choices distinct from freedom to select them.
    A single choice is fixed before the unseen read. The test is retrospective.
    """
    flows = []
    local = Counter()
    gains = []
    for path in sorted(module("V21.35").glob("*_auto.json.gz")):
        batches = [r for r in issued_batches(path) if r.menu is not None]
        rows = []
        for src,write,read in zip(batches,batches[1:],batches[2:]):
            da, db = src.before-src.after
            costs = [float(loss(direct(write.state,write.packets,read.k,
                                       0 if m&1 else da,0 if m&2 else db),read.target))
                     for m in range(4)]
            row = [costs[0]-val for val in costs]
            local[tuple(x.tools for x in from_options(v>1e-11 for v in row).minima)] += 1
            rows.append(row)
        gains.append([sum(v) for v in zip(*rows)])
        flows.append(dict(file=path.name,reads=len(rows),gain=gains[-1]))
    # SAME exact mask has to work for each stream, prior to option closure.
    common = from_options(all(v>1e-11 for v in col) for col in zip(*gains))
    return dict(mask_order=["neither","forget","write","both"],streams=flows,
                pooled=[sum(v) for v in zip(*gains)],
                positive_in_every_stream=[s.tools for s in common.minima],
                individual_offline_only=[dict(choices=k,count=v) for k,v in sorted(local.items())])

