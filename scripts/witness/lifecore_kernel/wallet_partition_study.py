"""LC04 / LC11 / LC18 / LC19: Real-wallet billing of online conditional partitions.

Connects `OnlinePartition` directly into `Sites.play`'s real `wallet` using V21.7
pre-solve escrow (`cash - escrow`) + unused refund (`escrow - org_fee`), billing
solver leaf work (`ceil(leaves / LEAF_UNIT)`), conditional tree birth, and call-hit
maintenance rent (`MAINT_FEE`) out of `makers.build_fee`.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from time import perf_counter

from ..v_gob.action_domains import Direct, Queries
from ..v_gob.common_objects import Selector, seeds
from ..v_gob.condition_study import BASE, REPORT, SOURCE, archive, build, load, module
from ..v_gob.residual import Unformed
from .online_partition import OnlinePartition

MAX_ESCROW = 4
LEAF_UNIT = 8
MAINT_FEE = 1
BIRTH_FEE = 1
LEASE_STEPS = 240


class WalletPartition(OnlinePartition):
    """Bill online conditional organization birth, rent, and solver leaves in `Sites.play`."""

    def __init__(self, *args, billing_mode='org_paid_adaptive', **kwargs):
        super().__init__(*args, **kwargs)
        if billing_mode not in ('free_oracle_ref', 'cold_billed', 'org_cut_billed', 'org_paid_adaptive'):
            raise ValueError(billing_mode)
        self.billing_mode = billing_mode
        self._escrow = 0
        self._last_org_fee = 0

    def plan(self, q, g, cue, cash):
        self.step_clock[0] += 1
        now = self._clock()
        self._purge_expired(now)
        self._last_org_fee = 0

        if self.billing_mode in ('free_oracle_ref', 'cold_billed', 'org_cut_billed'):
            before_leaves = sum(w[1] for w in self.work)
            if self.use_starts:
                try:
                    return self.enter(q, g, cue, cash)
                except Unformed:
                    pass
            self.stats['fallback_entry'] += 1
            self.plain = True
            try:
                decision = Direct.plan(self, q, g, cue, cash)
            finally:
                self.plain = False
            solved_leaves = sum(w[1] for w in self.work) - before_leaves
            if self.billing_mode == 'cold_billed':
                fee = min(self._escrow, math.ceil(solved_leaves / LEAF_UNIT))
                self._last_org_fee = fee
                self.stats['wallet_solve_fee'] += fee
            elif self.billing_mode == 'org_cut_billed':
                solve_fee = math.ceil(solved_leaves / LEAF_UNIT)
                birth = BIRTH_FEE if solve_fee > MAINT_FEE else 0
                fee = min(self._escrow, solve_fee + birth)
                self._last_org_fee = fee
                self.stats['wallet_solve_fee'] += min(self._escrow, solve_fee)
                if fee > min(self._escrow, solve_fee):
                    self.stats['wallet_birth_fee'] += 1
            return decision

        # `org_paid_adaptive`: reuse existing `cond_bank`, pay `MAINT_FEE` on full hit,
        # pay `ceil(missing_leaves / LEAF_UNIT)` (+ optional `BIRTH_FEE`) on solve.
        if self.use_starts:
            try:
                return self.enter(q, g, cue, cash)
            except Unformed:
                pass
        before_leaves = self.stats['online_price_leaves']
        before_born = self.stats['cond_programs_born']
        before_hits = self.stats['cond_full_hit']
        before_partial = self.stats['cond_partial_hit']
        decision = self._plan_online(q, g, cue, cash, now)
        solved_leaves = self.stats['online_price_leaves'] - before_leaves
        born = self.stats['cond_programs_born'] - before_born
        full_hit = self.stats['cond_full_hit'] - before_hits
        partial_hit = self.stats['cond_partial_hit'] - before_partial
        if full_hit:
            fee = min(self._escrow, MAINT_FEE)
            self._last_org_fee = fee
            self.stats['wallet_maint_fee'] += fee
        else:
            solve_fee = math.ceil(solved_leaves / LEAF_UNIT) + (MAINT_FEE if partial_hit else 0)
            # Only pay birth if `solve_fee > MAINT_FEE` (worth remembering).
            birth = BIRTH_FEE if (born and solve_fee > MAINT_FEE and solve_fee + BIRTH_FEE <= self._escrow) else 0
            if born and not birth:
                # Couldn't afford or not worth paying birth: don't retain the unbilled entry!
                key = self.entrance(g, cue, cash)
                self.cond_bank.pop(key, None)
            fee = min(self._escrow, solve_fee + birth)
            self._last_org_fee = fee
            self.stats['wallet_solve_fee'] += min(self._escrow, solve_fee)
            self.stats['wallet_birth_fee'] += birth
        return decision

    def select(self, t, g, cue, cash, held):
        self.live.pop(self.losses.get(t), None)
        q = Queries(self.relations)
        if self.billing_mode == 'free_oracle_ref':
            self._escrow = 0
            plan_cash = cash
        else:
            self._escrow = min(MAX_ESCROW, max(0, cash - self.p.C.RES))
            plan_cash = cash - self._escrow

        # Inline `Residual.select` envelope so `retain` sees refunded `cash - org_fee - act_fee`.
        self.t = t
        self.stamp = -1 if self.mode == 'teacher' else t
        self.record = dict(
            t=t, entry=None, post_hits=0, old_hits=0, post_misses=0,
            from_preview=0, composed=False, pre_reopen=0, foreign_post=0,
        )
        before_cmd = self.stats['commands_formed']
        opened = self.relations.reopens

        parents, shared, split = self.plan(q, g, cue, plan_cash)
        counts = q.counts(parents)
        org_fee = self._last_org_fee
        assert org_fee <= self._escrow
        receipt, act_fee = None, 0
        if parents is not None:
            act_fee = self.p.gate
            receipt = self.issue(t, parents)
            self.relations.observe(t, receipt, parents)
            self.live[receipt] = t
            q = Queries(self.relations)
        # Unused escrow (`self._escrow - org_fee`) is refunded before retention!
        self.build_fee = act_fee + org_fee
        self.stats['wallet_total_org_fee'] += org_fee
        keep, shared_keep, ops = self.retain(
            q, g, cue, cash - self.build_fee, int(bool(parents)),
        )
        self.active = {s: Selector(seeds()[s].table, h) for s, h in self.live.items()}
        self.live = {s: self.live[s] for s in keep}
        self.log.append(dict(
            t=t, before=sum(counts.values()), after=self.relations.width,
            shared=shared, shared_keep=shared_keep, split=split,
            parents=parents, receipt=receipt, keep=keep, writes=[],
            counts=Counter(counts),
        ))
        r = self.record
        r['reopen'] = self.relations.reopens > opened
        if r['reopen']:
            self.last_reopen = t
        r['closed'] = (
            r['entry'] is not None and not r['post_misses']
            and self.stats['commands_formed'] == before_cmd
        )
        self.records.append(r)
        return ops, ()


def run():
    all_rows = json.loads(REPORT.read_bytes())['rows']
    old = json.loads(SOURCE.read_bytes())['methods']
    arms = ('free_oracle_ref', 'cold_billed', 'org_cut_billed', 'org_paid_adaptive')
    totals = {arm: Counter() for arm in arms}
    worlds_out = {}
    witnesses = []

    t0 = perf_counter()
    with archive(module) as m:
        C = m.C
        for world in sorted(old):
            prior = load(old[world])
            train_cases = [r for r in all_rows if r['world'] == world and r['seed'] < 27208]
            held_cases = [r for r in all_rows if r['world'] == world and r['seed'] >= 27208]
            train_sched = {s: C.run(C.Planner(world, 'cold'), world, 'cold', s)['rows'] for s in range(27200, 27208)}
            held_sched = {s: C.run(C.Planner(world, 'cold'), world, 'cold', s)['rows'] for s in range(27208, 27216)}

            world_res = {}
            per_case_held = {arm: [] for arm in arms}
            for arm_name in arms:
                bank = {}
                tails, code = {}, {}
                clock = [0]
                t_sum = Counter()

                def play_split(cases, sched_map, record_held=False):
                    for case in cases:
                        sched = sched_map[case['seed']]
                        base = build(C, case, 'frozen')
                        actor = WalletPartition(
                            base.uses, list(base.live), base.losses, base.issue,
                            mode='frozen', bank=bank, billing_mode=arm_name,
                            lease_steps=LEASE_STEPS, step_clock=clock,
                            use_starts=False, learn_tails=True,
                        )
                        actor.share(prior[0], ({}, tails, code))
                        flow = actor.p.play(sched, makers=actor)
                        if record_held:
                            per_case_held[arm_name].append((case, flow, actor.log))
                            t_sum['streams'] += 1
                            t_sum['steps'] += len(actor.log)
                            t_sum['cost'] += flow['stats']['cost']
                            t_sum['cert'] += flow['stats']['cert']
                            t_sum['make'] += flow['stats']['make']
                            t_sum['reuse'] += flow['stats']['reuse']
                            t_sum['paid'] += sum(bool(x['parents']) for x in actor.log)
                            for k in (
                                'wallet_total_org_fee', 'wallet_solve_fee', 'wallet_birth_fee',
                                'wallet_maint_fee', 'cond_full_hit', 'cond_partial_hit',
                                'cond_programs_born', 'cond_expired', 'online_price_leaves',
                            ):
                                t_sum[k] += actor.stats[k]

                play_split(train_cases, train_sched, record_held=False)
                play_split(held_cases, held_sched, record_held=True)
                t_sum['surviving_entries'] = len(bank)
                world_res[arm_name] = dict(t_sum)
                totals[arm_name].update(t_sum)

            # Find concrete matched held-out witnesses where `org_paid_adaptive` beats `cold_billed` / `org_cut_billed`.
            for (c_cold, f_cold, _), (c_cut, f_cut, _), (c_org, f_org, _) in zip(
                per_case_held['cold_billed'], per_case_held['org_cut_billed'], per_case_held['org_paid_adaptive'], strict=True
            ):
                assert (c_cold['seed'], c_cold['law'], c_cold['start']) == (c_org['seed'], c_org['law'], c_org['start'])
                if f_org['stats']['cert'] > f_cold['stats']['cert']:
                    # Pinpoint exact first divergence step
                    for step_idx, (tr_c, tr_o) in enumerate(zip(f_cold['trace'], f_org['trace'], strict=True)):
                        if tr_c != tr_o:
                            witnesses.append(dict(
                                world=world, seed=c_org['seed'], law=c_org['law'], start=c_org['start'],
                                step=step_idx,
                                cold_cert=f_cold['stats']['cert'], org_cert=f_org['stats']['cert'],
                                cut_cert=f_cut['stats']['cert'],
                                cold_cost=f_cold['stats']['cost'], org_cost=f_org['stats']['cost'],
                                cold_step_opening=tr_c['opening'], org_step_opening=tr_o['opening'],
                                cold_step_ops=len(tr_c['ops']), org_step_ops=len(tr_o['ops']),
                            ))
                            break

            C.Planner.solve.cache_clear()
            worlds_out[world] = world_res
            print(
                f"{world:10s} free={world_res['free_oracle_ref']['cert']}/{world_res['free_oracle_ref']['cost']} "
                f"cold={world_res['cold_billed']['cert']}/{world_res['cold_billed']['cost']} "
                f"cut={world_res['org_cut_billed']['cert']}/{world_res['org_cut_billed']['cost']} "
                f"org={world_res['org_paid_adaptive']['cert']}/{world_res['org_paid_adaptive']['cost']} "
                f"(org_fee={world_res['org_paid_adaptive']['wallet_total_org_fee']}, full_hit={world_res['org_paid_adaptive']['cond_full_hit']})",
                flush=True,
            )

    seconds = perf_counter() - t0
    files = {p.name: sha256(p.read_bytes()).hexdigest()
             for p in [Path(__file__), Path(__file__).with_name('online_partition.py'), SOURCE, REPORT]}
    return dict(
        schema=1,
        seconds=seconds,
        totals={k: dict(v) for k, v in totals.items()},
        worlds=worlds_out,
        cert_gain_witnesses=witnesses[:12],
        total_cert_gain_streams=len(witnesses),
        files=files,
    )


def main():
    if not __debug__:
        raise RuntimeError('assertions required')
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    out = run()
    print('WALLET_TOTALS:', json.dumps(out['totals'], indent=2, ensure_ascii=False))
    print('CERT_GAIN_STREAMS:', out['total_cert_gain_streams'])
    with args.output.open('w', encoding='utf-8') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)


if __name__ == '__main__':
    main()
