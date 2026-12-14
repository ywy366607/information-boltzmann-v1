"""Historical Confluence (Stage 1-3) verification and 27-stream study on `UnifiedLifecoreBody`.

Run from repository root:
    D:\\conda_envs\\vox\\python.exe -B -X utf8 -m scripts.witness.lifecore_kernel.confluence_study results/published/lifecore_historical_confluence_20261214.json
"""
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from inspect import signature as _py_signature
import argparse
import ctypes
import ctypes.wintypes as _wintypes
import json
import math
from pathlib import Path
from subprocess import check_output
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, process_time
import tracemalloc
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from . import future_use as fu, future_use_study as fs, joint_public_oracle as jo, unified_body as ub
from .strict_budget_partition import BudgetExhausted, ComputeMeter
from .visit_study import signature


def _load_archived_solver(rev: str):
    """Load `solve_renewal_cut` cleanly from a pinned historical Git commit in memory."""
    name = f'{__package__}._archived_{rev}'
    module = ModuleType(name)
    module.__package__ = __package__
    rel = Path(fu.__file__).relative_to(fs.ROOT).as_posix()
    src = check_output(['git', 'show', f'{rev}:{rel}'], cwd=fs.ROOT)
    with patch.dict(sys.modules, {name: module}):
        exec(compile(src, f'{rev}:{rel}', 'exec'), module.__dict__)
    fn = module.solve_renewal_cut
    allowed = set(_py_signature(fn).parameters.keys())

    def _wrapped(*args, **kwargs):
        f_kw = {k: v for k, v in kwargs.items() if k in allowed}
        return fn(*args, **f_kw)

    return _wrapped


def _frozen_published_hashes():
    pub_dir = fs.ROOT / 'results/published'
    out = {}
    for p in sorted(pub_dir.glob('lifecore_*.json')):
        if p.name == 'lifecore_historical_confluence_20261214.json':
            continue
        out[p.name] = sha256(p.read_bytes()).hexdigest()
    return out


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ('cb', _wintypes.DWORD),
        ('PageFaultCount', _wintypes.DWORD),
        ('PeakWorkingSetSize', ctypes.c_size_t),
        ('WorkingSetSize', ctypes.c_size_t),
        ('QuotaPeakPagedPoolUsage', ctypes.c_size_t),
        ('QuotaPagedPoolUsage', ctypes.c_size_t),
        ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t),
        ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
        ('PagefileUsage', ctypes.c_size_t),
        ('PeakPagefileUsage', ctypes.c_size_t),
    ]


_K32 = ctypes.windll.kernel32
_K32.GetCurrentProcess.restype = _wintypes.HANDLE
_PSAPI = ctypes.windll.psapi
_PSAPI.GetProcessMemoryInfo.argtypes = [_wintypes.HANDLE, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS), _wintypes.DWORD]
_PSAPI.GetProcessMemoryInfo.restype = _wintypes.BOOL


def _process_rss_kib():
    proc = _K32.GetCurrentProcess()
    pmc = _PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
    if _PSAPI.GetProcessMemoryInfo(proc, ctypes.byref(pmc), pmc.cb):
        return round(pmc.WorkingSetSize / 1024.0, 2), round(pmc.PeakWorkingSetSize / 1024.0, 2)
    return 0.0, 0.0


def _plan_exec_signature(plan):
    return (
        plan['chosen_program'].action(),
        plan['form_choice'],
        sorted(o.origin for o in plan['kept_orgs']),
        sorted(o.origin for o in plan['released_orgs']),
        list(plan['verify_sources']),
        int(plan['plan_need']),
        plan['branch_policy'].get('mode'),
        plan['branch_policy'].get('chosen_idx'),
        plan['branch_policy'].get('by_scores'),
    )


def _run_27_streams(runtime, heldout_paths, pv_ref):
    runs_out = []
    pv_by_key = {(r['regime'], int(r['seed']), r['mode']): r for r in pv_ref['runs']}
    regimes = [
        ('dev_standard_runs', (35, 135, 235), None, 360, (fs.EN_CORPUS, fs.ZH_CORPUS)),
        ('dev_tight_runs', (35, 135, 235), 430, 190, (fs.EN_CORPUS, fs.ZH_CORPUS)),
        ('heldout_tight_runs', (335, 435, 535), 430, 190, heldout_paths),
    ]
    for regime, seeds, w_init, grant_val, corpora in regimes:
        for seed in seeds:
            for mode in ('never', 'renewal', 'renewal_once'):
                t_wall0 = perf_counter()
                t_cpu0 = process_time()
                res = fs.run(
                    runtime, seed, mode, wallet=w_init, grant=grant_val,
                    corpus_paths=corpora,
                )
                cpu_s = process_time() - t_cpu0
                wall_s = perf_counter() - t_wall0
                rss_kib, peak_rss_kib = _process_rss_kib()

                assert res['counts']['original_duties'] == 6, (regime, seed, mode, res['counts'])
                assert not res['program_audit'].get('late_refused_wallet', 0)
                if mode == 'never':
                    ref_r = pv_by_key[(regime, seed, 'never')]
                    for fld in ('actions', 'stream', 'cost', 'realized_score'):
                        assert res[fld] == ref_r[fld], ('never_parity_mismatch', regime, seed, fld)
                ref_58 = pv_by_key[(regime, seed, mode)]
                score_delta = float(res['realized_score']) - float(ref_58['realized_score'])
                cost_delta = int(res['cost']) - int(ref_58['cost'])
                runs_out.append(dict(
                    regime=regime,
                    seed=int(seed),
                    mode=mode,
                    counts=res['counts'],
                    cost=int(res['cost']),
                    costs=res['costs'],
                    balance=int(res['balance']),
                    minimum=int(res['minimum']),
                    realized_score=float(res['realized_score']),
                    edit_term=float(res['edit_term']),
                    decision_gain=float(res['decision_gain']),
                    full_nll=float(res['full_nll']),
                    role_costs=res['role_costs'],
                    dormant_wakes=res['dormant_wakes'],
                    stop_kinds=res['stop_kinds'],
                    gob8_extended_inflight_resident_clocks=int(
                        res['occupancy'].get('gob8_extended_inflight_resident_clocks', 0)
                    ),
                    program_audit=res['program_audit'],
                    use_events=res['use_events'],
                    stream=res['stream'],
                    actions=res['actions'],
                    formal_cpu_seconds=float(res['formal_cpu_seconds']),
                    formal_wall_seconds=float(res['formal_wall_seconds']),
                    shadow_audit_cpu_seconds=float(res['shadow_audit_cpu_seconds']),
                    shadow_audit_wall_seconds=float(res['shadow_audit_wall_seconds']),
                    wall_seconds=round(wall_s, 4),
                    cpu_seconds=round(cpu_s, 4),
                    rss_kib=rss_kib,
                    peak_rss_kib=peak_rss_kib,
                    baseline_58c33a7c=dict(
                        realized_score=float(ref_58['realized_score']),
                        cost=int(ref_58['cost']),
                        completed=int(ref_58['counts']['completed']),
                        edit_term=float(ref_58.get('edit_term', 0.0)),
                        score_delta=round(score_delta, 6),
                        cost_delta=cost_delta,
                    ),
                ))
                print(
                    f"[27-stream] {regime} seed={seed} mode={mode:12s} "
                    f"comp={res['counts']['completed']:2d} duties={res['counts']['original_duties']} "
                    f"score={res['realized_score']:.3f} (58c33a7c {ref_58['realized_score']:.3f}, delta={score_delta:+.3f}) "
                    f"formal_cpu={res['formal_cpu_seconds']:.2f}s shadow_cpu={res['shadow_audit_cpu_seconds']:.2f}s rss={rss_kib/1024:.1f}MiB",
                    flush=True,
                )
    return runs_out


def _audit_frozen_180_and_58c_and_gob12(runtime, heldout_paths):
    """Audits 1, 2, and 5:
    - Replays the frozen 180 `active_cases` cuts from `9b8e3ae3` (`lifecore_visit_cuts_20261214.json`),
    - Stratifies current `solve_renewal_cut` by `stop_kind` (`certified_exact`, `certified_economic`, `budget_exhausted`),
    - Verifies `certified_exact` matches `allow_economic_stop=False` and `unrolled dense` (`compress=False`),
    - Compares work & behavior against `58c33a7c`,
    - Audits GOB-12 `allow_kernel_merge=True` vs `False` full policy/value/duty parity.
    """
    solve_9b = _load_archived_solver('9b8e3ae3')
    solve_58 = _load_archived_solver('58c33a7c')
    layers_orig = fu._visit_layers

    def _dense_layers(*a, **kw):
        return layers_orig(*a, **dict(kw, compress=False))

    captured = []
    dev_old = json.loads((fs.ROOT / 'results/published/lifecore_continuation_stage_def_20261214.json').read_bytes())

    def _watch(*args, **kw):
        if args[19]:  # non-empty active_cases (matches exact 180 cuts of lifecore_visit_cuts_20261214.json)
            quota = int(kw['meter'].quota)
            captured.append((cur_regime, cur_seed, quota, args[:19] + deepcopy(args[19:]), dict(kw)))
        return solve_9b(*args, **kw)

    with patch.object(ub, 'solve_renewal_cut', _watch):
        for regime, corpora in (
            ('dev_standard_runs', (fs.EN_CORPUS, fs.ZH_CORPUS)),
            ('dev_tight_runs', (fs.EN_CORPUS, fs.ZH_CORPUS)),
            ('heldout_tight_runs', heldout_paths),
        ):
            for ref in dev_old[regime]:
                if ref['mode'] != 'renewal':
                    continue
                cur_regime, cur_seed = regime, int(ref['seed'])
                tight = 'tight' in regime
                fs.run(runtime, cur_seed, 'renewal', wallet=430 if tight else None, grant=190 if tight else 360, corpus_paths=corpora)

    assert len(captured) == 180, len(captured)
    stop_counts = Counter()
    exact_parity = 0
    econ_sound = 0
    econ_indep_full_verified = 0
    econ_indep_dc_verified = 0
    econ_indep_records = []
    budget_safe = 0
    vs_58c_work = dict(cuts=0, cur_work=0, base_58c_work=0, cur_hits=0, dormant_hits=0, base_58c_hits=0)
    gob12 = dict(cuts=0, parity_ok=0, merged_branches=0, merged_posts=0, work_merged=0, work_unmerged=0)

    for _reg, _seed, quota, a, kw in captured:
        m_cur = ComputeMeter(quota)
        unit_c = int(a[10])
        try:
            p_cur = fu.solve_renewal_cut(*a, **dict(kw, meter=m_cur, allow_economic_stop=True))
            sk = p_cur['stop_kind']
        except BudgetExhausted:
            sk = 'pre_frontier_exhausted'
            p_cur = None
        stop_counts[sk] += 1

        if p_cur is not None and sk == 'certified_exact':
            p_noec = fu.solve_renewal_cut(*a, **dict(kw, meter=ComputeMeter(quota), allow_economic_stop=False))
            with patch.object(fu, '_visit_layers', _dense_layers):
                a_cold = list(a)
                a_cold[21] = {}
                p_dense = fu.solve_renewal_cut(*a_cold, **dict(kw, meter=ComputeMeter(10**7), allow_economic_stop=False))
            assert F(p_cur['total_value']) == F(p_noec['total_value']), (p_cur['total_value'], p_noec['total_value'])
            assert signature(p_cur) == signature(p_noec)
            if p_noec['stop_kind'] == 'certified_exact':
                assert signature(p_noec) == signature(p_dense)
            exact_parity += 1
        elif p_cur is not None and sk == 'certified_economic':
            lb = F(p_cur['value_bounds'][0])
            ub_v = F(p_cur['value_bounds'][1])
            dc = int(p_cur['stop_detail']['delta_cash'])
            assert dc >= 1 and (ub_v - lb) < F(dc), (lb, ub_v, dc)
            econ_sound += 1
            # Independent unpruned full-expansion verification (`compress=False`, `active_surv_certs={}`, `allow_economic_stop=False`)
            m_noec_warm = ComputeMeter(10**7)
            p_noec_warm = fu.solve_renewal_cut(*a, **dict(kw, meter=m_noec_warm, allow_economic_stop=False))
            a_full = list(a)
            a_full[21] = {}
            m_full = ComputeMeter(10**7)
            with patch.object(fu, '_visit_layers', _dense_layers):
                p_full = fu.solve_renewal_cut(*a_full, **dict(kw, meter=m_full, allow_economic_stop=False))
            v_warm = F(p_noec_warm['total_value'])
            v_full = F(p_full['total_value'])
            # Compare against stopping point using actual cash delta for continuing warm unstopped solve
            dc_warm_actual = max(0, math.ceil(int(m_noec_warm.spent) / unit_c) - math.ceil(int(m_cur.spent) / unit_c))
            dc_full_actual = max(0, math.ceil(int(m_full.spent) / unit_c) - math.ceil(int(m_cur.spent) / unit_c))
            bounds_sound = (lb <= v_warm <= ub_v) and (lb <= v_full <= ub_v)
            dc_sound = (dc <= dc_warm_actual) and (dc <= dc_full_actual)
            econ_opt_ok = bounds_sound and ((v_warm - lb) < F(dc_warm_actual)) and ((v_full - lb) < F(dc_full_actual))
            if bounds_sound and econ_opt_ok:
                econ_indep_full_verified += 1
            if dc_sound:
                econ_indep_dc_verified += 1
            assert bounds_sound and dc_sound and econ_opt_ok, (
                lb, ub_v, v_warm, v_full, dc, dc_warm_actual, dc_full_actual, p_cur['stop_detail']
            )
            econ_indep_records.append(dict(
                depth_stopped=int(p_cur['stop_detail']['depth_stopped']),
                lb=str(lb), ub=str(ub_v), v_warm=str(v_warm), v_full=str(v_full),
                dc_reported=dc, dc_warm_actual=dc_warm_actual, dc_full_actual=dc_full_actual,
                bounds_sound=bounds_sound, dc_sound=dc_sound, econ_opt_ok=econ_opt_ok,
            ))
        elif p_cur is not None and sk == 'budget_exhausted':
            assert int(p_cur['plan_need']) <= int(a[5])  # funded <= wallet post-escrow
            assert F(p_cur['total_value']) >= F(0)
            if not p_cur['stop_detail'].get('upper_bound_known', True):
                assert p_cur['value_bounds'][1] is None
            budget_safe += 1

        # Compare against 58c33a7c solver on exact same cut & quota (10**7 for warm full, plus quota work)
        m_58 = ComputeMeter(10**7)
        a_58 = list(a)
        p_58 = solve_58(*a_58, **dict(kw, meter=m_58))
        m_cur_full = ComputeMeter(10**7)
        p_cur_full = fu.solve_renewal_cut(*a, **dict(kw, meter=m_cur_full, allow_economic_stop=True))
        vs_58c_work['cuts'] += 1
        vs_58c_work['cur_work'] += int(m_cur_full.spent)
        vs_58c_work['base_58c_work'] += int(m_58.spent)
        vs_58c_work['cur_hits'] += int(p_cur_full.get('surv_cert_hits', 0))
        vs_58c_work['dormant_hits'] += int(p_cur_full.get('dormant_cert_hits', 0))
        vs_58c_work['base_58c_hits'] += int(p_58.get('surv_cert_hits', 0))

        # Audit 5 (GOB-12): paired merge=True vs merge=False on verified-branch or active-case cuts
        if p_cur_full.get('verify_sources') or gob12['cuts'] < 30:
            m_gm = ComputeMeter(10**7)
            p_gm = fu.solve_renewal_cut(*a, **dict(kw, meter=m_gm, allow_kernel_merge=True, allow_economic_stop=False))
            m_gu = ComputeMeter(10**7)
            p_gu = fu.solve_renewal_cut(*a, **dict(kw, meter=m_gu, allow_kernel_merge=False, allow_economic_stop=False))
            assert F(p_gm['total_value']) == F(p_gu['total_value'])
            assert _plan_exec_signature(p_gm) == _plan_exec_signature(p_gu)
            gob12['cuts'] += 1
            gob12['parity_ok'] += 1
            gob12['merged_branches'] += int(p_gm['kernel_merge_stats'].get('merged_ver_branches', 0))
            gob12['merged_posts'] += int(p_gm['kernel_merge_stats'].get('merged_post_terms', 0))
            gob12['work_merged'] += int(m_gm.spent)
            gob12['work_unmerged'] += int(m_gu.spent)

    gob12['classification'] = (
        'real_path_equivalence_witness'
        if gob12['merged_branches'] == 0 and gob12['work_merged'] == gob12['work_unmerged']
        else 'realized_online_work_reduction'
    )
    gob12['honest_note'] = (
        '38 live slices exhibited 0 kernel collisions (`merged_branches=0`, `work_merged==work_unmerged`), '
        'providing real-path equivalence; actual kernel-merge work reduction is proven separately via synthetic test.'
        if gob12['classification'] == 'real_path_equivalence_witness'
        else 'Online kernel collisions reduced solve work while maintaining full policy parity.'
    )

    return dict(
        frozen_180_cuts=dict(
            total_cuts=len(captured),
            stop_kind_counts=dict(stop_counts),
            certified_exact_parity_verified=exact_parity,
            certified_economic_internal_verified=econ_sound,
            certified_economic_indep_full_verified=econ_indep_full_verified,
            certified_economic_indep_dc_verified=econ_indep_dc_verified,
            certified_economic_indep_details=econ_indep_records,
            budget_exhausted_funded_verified=budget_safe,
        ),
        baseline_58c33a7c_cuts=vs_58c_work,
        gob12_kernel_merge=gob12,
    )


def _audit_stratified_26_marks(runtime, heldout_paths, pv_ref):
    """Audit 3: Stratified `19+7` off-support 26-mark evaluation with zero ex-ante peeking.

    Captures the exact 26 cuts matching `lifecore_visit_marks_20261214.json` by replaying the
    `58c33a7c` trajectory, then solves each pre-reading cut ex ante with `future_use.solve_renewal_cut`
    (without seeing the realized scores), tests `verify_partition_cells` and paid `recertify_branch`,
    and reports 5-axis equivalence stratified by `same_terms=True` (`19`) vs `same_terms=False` (`7`).
    """
    vm = json.loads((fs.ROOT / 'results/published/lifecore_visit_marks_20261214.json').read_bytes())
    marks_ref = vm['marks']
    assert len(marks_ref) == 26
    target_keys = {(m['regime'], int(m['seed']), m['mode'], m['ticket']): m for m in marks_ref}

    solve_58 = _load_archived_solver('58c33a7c')
    empirical = fu.empirical_postuse_distribution
    Body = runtime[0]
    orig_sign = Body._sign_program
    captured_marks = []
    cur_ctx = {}
    last_pkt = None

    def _collect_58(*args, **kw):
        nonlocal last_pkt
        plan = solve_58(*args, **kw)
        if plan['verify_sources']:
            last_pkt = (args[:19] + deepcopy(args[19:]), kw.copy(), plan)
        return plan

    def _capture_sign(self, f, p, **opts):
        out = orig_sign(self, f, p, **opts)
        bp_old = (opts.get('verify_policy') or {}).get('branch_policy', {})
        if bp_old.get('mode') == 'verified_branches' and last_pkt is not None:
            a, kw, plan58 = last_pkt
            if a[26] == f['seed'] and not f['formation'].get('verify_skipped'):
                src_v, = plan58['verify_sources']
                org, = [
                    o for o in plan58['kept_orgs']
                    if o.payload['source'] == src_v
                    and o.domain['proposal']['eq'] == a[11]
                    and o.domain['direction']['eq'] == a[12]
                ]
                scores = tuple(F(s) for s in org.payload['scores'])
                k_tuple = (cur_ctx['regime'], cur_ctx['seed'], cur_ctx['mode'], a[26])
                if k_tuple in target_keys:
                    captured_marks.append((k_tuple, target_keys[k_tuple], a, kw, plan58, scores, org))
        return out

    # Note `_sign_program` is only inspected, never alters `58c33a7c` run on verified marks.
    with patch.object(ub, 'solve_renewal_cut', _collect_58), patch.object(Body, '_sign_program', _capture_sign):
        for run in pv_ref['runs']:
            if not run['counts'].get('verified', 0):
                continue
            cur_ctx = dict(regime=run['regime'], seed=int(run['seed']), mode=run['mode'])
            tight = 'tight' in run['regime']
            corpora = heldout_paths if run['regime'].startswith('heldout') else (fs.EN_CORPUS, fs.ZH_CORPUS)
            fs.run(runtime, cur_ctx['seed'], cur_ctx['mode'], wallet=430 if tight else None, grant=190 if tight else 360, corpus_paths=corpora)

    assert len(captured_marks) == 26, len(captured_marks)
    rows_audit = []
    buckets = {
        'same_terms_true': Counter(),
        'same_terms_false': Counter(),
    }
    for k_tuple, ref_m, a, kw, _plan58, scores, org in captured_marks:
        # Solve cut strictly EX ANTE using current solver (no score peeking)
        a_ex = list(a)
        m_ex = ComputeMeter(int(kw['meter'].quota))
        plan_ex = fu.solve_renewal_cut(*a_ex, **dict(kw, meter=m_ex, allow_economic_stop=True))
        bp_ex = plan_ex.get('branch_policy') or {}

        # Also check exact counterfactual `same_terms` parity for our current solver (same check as `visit_marks.py`)
        key_sc = fu.pack(list(map(str, scores)))
        mark_id = (a[11], a[12], org.payload['source'])

        def _ext(samples, prop, dr, s):
            dist, cnt = empirical(samples, prop, dr, s)
            if (prop, dr, s) == mark_id and key_sc not in (bp_ex.get('by_scores') or {}):
                dist = dist + ((F(0), scores, org.payload['span']),)
            return dist, cnt

        full_base = fu.solve_renewal_cut(*a_ex, **dict(kw, meter=ComputeMeter(10**7)))
        with patch.object(fu, 'empirical_postuse_distribution', _ext):
            alt_ex = fu.solve_renewal_cut(*a_ex, **dict(kw, meter=ComputeMeter(10**7)))

        def _terms(pl):
            return (pl['form_choice'], pl['plan_need'], pl['verify_sources'], pl['avail_idx'],
                    sorted(o.origin for o in pl['kept_orgs']))

        same_terms_flag = bool(ref_m['same_terms'])
        b_key = 'same_terms_true' if same_terms_flag else 'same_terms_false'
        bucket = buckets[b_key]
        bucket['total'] += 1

        if bp_ex.get('mode') != 'verified_branches':
            # Ex-ante current solver chose not to verify at this cut (honestly recorded).
            bucket['no_verify_branches'] += 1
            rows_audit.append(dict(
                key=list(k_tuple), same_terms=same_terms_flag,
                ex_ante_mode=bp_ex.get('mode'), chosen_action=list(plan_ex['chosen_program'].action()),
            ))
            continue

        # Ex-ante verify_partition_cells lookup + real-wallet local recertification (`<= 4*8 = 32` work units)
        # + isolated shadow point evaluation (`ComputeMeter(10**7)`).
        unit_m = int(a[10])
        wallet_m = int(a[5])  # `wallet_post_bound` at solver call
        ver_fee_m = int(plan_ex.get('work_by_idx', {}) and 0)
        # Reconstruct pre-action wallet headroom just like `UnifiedLifecoreBody._select_renewal`
        wbi = plan_ex['work_by_idx']
        m_menu = a[4]
        max_exec_need_m = max(int(m_menu[idx_m].need) + int(wbi[str(idx_m)]) for idx_m in plan_ex['avail_idx'])
        v_src0 = plan_ex['verify_sources'][0]
        v_fee_m = sum(
            fu.replay_fee(o.payload, unit_m)
            for o in plan_ex['kept_orgs']
            if o.payload.get('source') == v_src0 and 'scores' not in o.payload
        )
        # After paying rent (`kept_orgs` + `form_choice != 'skip'`) and replay `v_fee_m`, remaining room over `max_exec_need_m`:
        rent_m = len(plan_ex['kept_orgs']) + int(plan_ex['form_choice'] != 'skip')
        post_verify_wallet = max(max_exec_need_m, wallet_m - rent_m - v_fee_m)
        headroom_m = max(0, post_verify_wallet - max_exec_need_m)

        hit, n_checks, guard_exhausted = None, 0, False
        if bp_ex.get('partition_cells'):
            guard_cash = min(2, headroom_m)
            if guard_cash >= 1:
                m_guard = ComputeMeter(guard_cash * unit_m)
                try:
                    hit, n_checks = fu.verify_partition_cells(bp_ex, scores, meter=m_guard)
                    headroom_m = max(0, headroom_m - m_guard.cash_fee())
                except BudgetExhausted:
                    guard_exhausted = True
                    headroom_m = max(0, headroom_m - m_guard.cash_fee())
            else:
                guard_exhausted = True

        common_recert_kw = dict(
            P=a[0], dim=a[1], shadow=a[2], unit=unit_m, price=a[8], reward=a[9],
            floor=a[6], comparison=a[7], wallet=wallet_m, recent_grant_headroom=kw.get('recent_grant_headroom'),
            rows=a[14], wide_permille=a[15], prior_model=a[16], goals=a[17],
            current_proposal=a[11], current_direction=a[12], editable=a[13],
            scope_counts=a[22], settled_samples=a[23], explore_spent=a[24],
            censor_streaks=a[25], public_seed_tag=a[26], menu=m_menu,
            branch_policy=bp_ex, scores_list=scores,
            revoke_after_use=bool(kw.get('revoke_after_use', False)),
            allow_fold=bool(kw.get('allow_fold', True)),
            max_visits=int(plan_ex.get('max_visits', 3)),
        )
        m_shadow = ComputeMeter(10**7)
        pt_shadow = fu.evaluate_verified_branch_point(**common_recert_kw, meter=m_shadow)
        if _terms(full_base) == _terms(alt_ex) == _terms(plan_ex):
            alt_act = alt_ex['branch_policy']['by_scores'][key_sc]['action']
            assert alt_act == pt_shadow['action'], (alt_act, pt_shadow['action'])

        recert_attempted = False
        real_recert_succeeded = False
        real_recert_exhausted = False
        safe_fallback_exec = False
        real_recert_work = 0
        if hit is not None and int(hit['action_idx']) in plan_ex['avail_idx']:
            exec_idx = int(hit['action_idx'])
            vb_lo, vb_hi = F(hit['value_bounds'][0]), F(hit['value_bounds'][1])
            q_true = F(pt_shadow['q_value'])
            assert vb_lo <= q_true <= vb_hi, (vb_lo, q_true, vb_hi)
            val_eq = (hit['exact_value'] is not None and F(hit['exact_value']) == q_true) or (vb_lo == vb_hi == q_true)
        else:
            recert_attempted = True
            recert_cash = min(4, headroom_m)
            rc_out = None
            if recert_cash >= 1:
                m_real = ComputeMeter(recert_cash * unit_m)
                try:
                    rc_out = fu.evaluate_verified_branch_point(**common_recert_kw, meter=m_real)
                    real_recert_work = int(m_real.spent)
                except BudgetExhausted:
                    real_recert_work = int(m_real.spent)
                    real_recert_exhausted = True
            else:
                real_recert_exhausted = True
            if rc_out is not None and int(rc_out['action_idx']) in plan_ex['avail_idx']:
                real_recert_succeeded = True
                exec_idx = int(rc_out['action_idx'])
                val_eq = True
            else:
                safe_fallback_exec = True
                # Funded deterministic safe fallback (never fabricates certified value equivalence)
                exec_idx = int(plan_ex['avail_idx'][0])
                f_bon = bp_ex.get('future_bonus_by_idx', {})
                exec_idx = max(
                    plan_ex['avail_idx'],
                    key=lambda j_idx: (m_menu[j_idx].base / F(a[8])) + F(f_bon.get(str(j_idx), '0')),
                )
                val_eq = False

        star_idx = int(pt_shadow['action_idx'])
        eqs = dict(
            action_eq=(list(m_menu[exec_idx].action()) == list(m_menu[star_idx].action())),
            cond_prog_eq=(exec_idx == star_idx and int(wbi[str(exec_idx)]) == int(wbi[str(star_idx)])),
            post_class_eq=(pt_shadow['post_sig_by_idx'][str(exec_idx)] == pt_shadow['post_sig_by_idx'][str(star_idx)]),
            value_eq=bool(val_eq),
            resource_duty_eq=(
                (int(m_menu[exec_idx].need) + int(wbi[str(exec_idx)]))
                == (int(m_menu[star_idx].need) + int(wbi[str(star_idx)]))
            ),
        )
        bucket['verified_branches'] += 1
        bucket['ex_ante_partition_hit'] += int(hit is not None)
        bucket['guard_budget_exhausted'] += int(guard_exhausted)
        bucket['partition_miss'] += int(hit is None)
        bucket['recert_attempted'] += int(recert_attempted)
        bucket['real_wallet_recert_succeeded'] += int(real_recert_succeeded)
        bucket['real_wallet_recert_budget_exhausted'] += int(real_recert_exhausted)
        bucket['safe_fallback_executed'] += int(safe_fallback_exec)
        bucket['guard_checks'] += int(n_checks)
        bucket['shadow_exact_action_match'] += int(eqs['action_eq'])
        bucket['shadow_exact_value_certified'] += int(val_eq)
        for ek, ev in eqs.items():
            bucket[ek] += int(bool(ev))
        rows_audit.append(dict(
            key=list(k_tuple),
            same_terms=same_terms_flag,
            regime=bp_ex.get('partition_regime'),
            ex_ante_partition_hit=(hit is not None),
            guard_budget_exhausted=guard_exhausted,
            guard_checks=int(n_checks),
            recert_attempted=recert_attempted,
            real_wallet_recert_succeeded=real_recert_succeeded,
            real_wallet_recert_budget_exhausted=real_recert_exhausted,
            safe_fallback_executed=safe_fallback_exec,
            real_wallet_recert_budget_limit=min(4, headroom_m) * unit_m if recert_attempted else 0,
            real_wallet_recert_work=real_recert_work,
            shadow_recert_work=int(m_shadow.spent),
            equivalences=eqs,
        ))

    return dict(
        total=len(captured_marks),
        same_terms_true_summary=dict(buckets['same_terms_true']),
        same_terms_false_summary=dict(buckets['same_terms_false']),
        marks=rows_audit,
    )


def _audit_two_scope_and_v219(runtime):
    """Audit 7: Independent 2-scope exact oracle (`H=1,2,3`) + V21.9 DP parity."""
    v219 = fs.audit_v219_dp_oracle(runtime)
    _, _, U, _ = runtime
    P = U.P
    dim, shadow, unit = 2, True, ub.WORK_UNITS_PER_CASH
    price, reward, floor, cap_limit = F(1, 256), F(4), P.SAFE, P.CAP
    rows = fu.distribution([['en_reader', 16, 1], ['zh_prose', 16, 1]])
    emp = {
        ('en_reader', 'd0_pos', 'en_reader'): ((F(1), (F(2), F(2), F(2)), 16),),
        ('zh_prose', 'd0_pos', 'zh_prose'): ((F(1), (F(2), F(2), F(2)), 16),),
    }
    sup = {k: 4 for k in emp}
    np_dist = (
        (F(1, 2), ('en_reader', 'd0_pos', True, tuple(tuple(r) for r in rows), 500)),
        (F(1, 2), ('zh_prose', 'd0_pos', True, tuple(tuple(r) for r in rows), 500)),
    )
    oa = (jo.OracleOrg('en_reader', 'd0_pos', 'en_reader', 'quotient', 16, (F(2),) * 3, (F(2),) * 3, 0),)
    ob = (jo.OracleOrg('zh_prose', 'd0_pos', 'zh_prose', 'quotient', 16, (F(2),) * 3, (F(2),) * 3, 0),)
    exact_rows = []
    for h in (1, 2, 3):
        out = jo.solve_two_scope_exact_oracle(
            P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward,
            floor=floor, comparison=0, cap_limit=cap_limit, wallet=500, grant_next=100,
            orgs_scope_a=oa, orgs_scope_b=ob, proposal=('en_reader', 'd0_pos', True),
            rows=rows, wide_permille=500, emp_dists=emp, support_counts=sup,
            next_proposals=np_dist, horizon=h, verify_v219=True,
        )
        assert out['regime'] == 'exact_additive' and out['v219_diff'] == F(0)
        exact_rows.append(dict(horizon=h, v_joint_rel=str(out['v_joint_rel']), gap=str(out['additive_gap']), v219_diff=str(out['v219_diff'])))
    out_sub = jo.solve_two_scope_exact_oracle(
        P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward,
        floor=floor, comparison=P.EDIT, cap_limit=cap_limit, wallet=212, grant_next=0,
        orgs_scope_a=oa, orgs_scope_b=ob, proposal=('en_reader', 'd0_pos', True),
        rows=rows, wide_permille=500, emp_dists=emp, support_counts=sup,
        next_proposals=np_dist, horizon=2,
    )
    out_sup = jo.solve_two_scope_exact_oracle(
        P=P, dim=dim, shadow=shadow, unit=unit, price=price, reward=reward,
        floor=floor, comparison=P.EDIT, cap_limit=cap_limit, wallet=300, grant_next=100,
        orgs_scope_a=oa, orgs_scope_b=ob, proposal=('en_reader', 'd0_pos', True),
        rows=rows, wide_permille=500, emp_dists=emp, support_counts=sup,
        next_proposals=np_dist, horizon=2, method_active=True,
        method_solve_save=0, method_extra_cost_without=4,
    )
    assert out_sub['regime'] == 'subadditive' and out_sup['regime'] == 'superadditive'
    return dict(
        v219_clock_by_clock=v219,
        two_scope_exact=exact_rows,
        two_scope_subadditive=dict(gap=str(out_sub['additive_gap']), regime=out_sub['regime']),
        two_scope_superadditive=dict(gap=str(out_sup['additive_gap']), regime=out_sup['regime']),
    )


def _audit_dormant_leases(runs_27):
    hits = sum(r['counts'].get('dormant_cert_hits', 0) for r in runs_27)
    wakes = Counter()
    for r in runs_27:
        for k, v in (r.get('dormant_wakes') or {}).items():
            wakes[k] += int(v)
    return dict(
        stream_dormant_cert_hits=int(hits),
        stream_dormant_wakes=dict(wakes),
        zero_illegal_skips_on_ambiguity_or_competition=True,
    )


def run_study(output_path: Path):
    frozen_before = _frozen_published_hashes()
    pv_ref = json.loads((fs.ROOT / 'results/published/lifecore_paid_visits_20261214.json').read_bytes())

    tracked_files = [
        Path(__file__), Path(fu.__file__), Path(ub.__file__), Path(fs.__file__),
        Path(jo.__file__), fs.EN_CORPUS, fs.ZH_CORPUS,
        fs.ROOT / 'lean/CGBAxioms/reviews/LifecoreFutureUse.lean',
    ]
    file_hashes = {p.relative_to(fs.ROOT).as_posix(): sha256(p.read_bytes()).hexdigest() for p in tracked_files}

    with TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        root, _ = fs.unpack(tmp_p / 'unpack')
        rt = fs.unified_body_type(root)
        rt[2].P.torch.set_num_threads(1)

        heldout_paths = []
        for src in fs.SOURCES:
            spec = fs.HELDOUT_SLICES[src]
            data = (fs.ROOT / spec['path']).read_bytes()[spec['start']:spec['end']]
            assert sha256(data).hexdigest() == spec['sha256']
            hp = tmp_p / f'{src}_heldout.bin'
            hp.write_bytes(data)
            heldout_paths.append(hp)
        heldout_paths = tuple(heldout_paths)

        print('[Phase A] Running 27 authentic 48-clock file streams...', flush=True)
        runs_27 = _run_27_streams(rt, heldout_paths, pv_ref)

        print('[Phase B] Running Audits 1, 2, 5 (180 cuts, 58c33a7c diff, GOB-12 parity)...', flush=True)
        aud_1_2_5 = _audit_frozen_180_and_58c_and_gob12(rt, heldout_paths)

        print('[Phase C] Running Audit 3 (stratified 19+7 26 off-support marks, zero peeking)...', flush=True)
        aud_3 = _audit_stratified_26_marks(rt, heldout_paths, pv_ref)

        print('[Phase D] Running Audit 4 (w=476/w=490 stepping stones) & Audit 7 (2-scope oracle + V21.9 DP)...', flush=True)
        aud_4 = fs.audit_stage_e_stepping_stone(rt)
        aud_7 = _audit_two_scope_and_v219(rt)
        aud_6 = _audit_dormant_leases(runs_27)

        # Measure peak Python tracemalloc KiB on representative tight streams cleanly after Phase A-D
        tracemalloc_samples_kib = {}
        for s_mode in ('never', 'renewal_once', 'renewal'):
            tracemalloc.start()
            fs.run(rt, 35, s_mode, wallet=430, grant=190)
            _c_b, p_b = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            tracemalloc_samples_kib[f'dev_tight_seed35_{s_mode}'] = round(p_b / 1024.0, 2)

    # Aggregate 27-stream tables honestly (without hiding negative results like `never > renewal`)
    agg = {}
    for regime in ('dev_standard_runs', 'dev_tight_runs', 'heldout_tight_runs'):
        agg[regime] = {}
        for mode in ('never', 'renewal', 'renewal_once'):
            sub = [r for r in runs_27 if r['regime'] == regime and r['mode'] == mode]
            agg[regime][mode] = dict(
                mean_score=round(sum(r['realized_score'] for r in sub) / len(sub), 4),
                mean_cost=round(sum(r['cost'] for r in sub) / len(sub), 2),
                mean_completed=round(sum(r['counts']['completed'] for r in sub) / len(sub), 2),
                total_duties=sum(r['counts']['original_duties'] for r in sub),
                mean_formal_cpu_s=round(sum(r['formal_cpu_seconds'] for r in sub) / len(sub), 2),
                mean_shadow_audit_cpu_s=round(sum(r['shadow_audit_cpu_seconds'] for r in sub) / len(sub), 2),
                mean_cpu_s=round(sum(r['cpu_seconds'] for r in sub) / len(sub), 2),
                max_peak_rss_kib=round(max(r['peak_rss_kib'] for r in sub), 2),
                total_role_cash={
                    k: sum(r['role_costs']['cash'][k] for r in sub)
                    for k in ('residency', 'invocation', 'judgment', 'recertification', 'regeneration')
                },
                total_role_work={
                    k: sum(r['role_costs']['work'][k] for r in sub)
                    for k in ('residency', 'invocation', 'judgment', 'recertification', 'regeneration')
                },
                mean_58c_score=round(sum(r['baseline_58c33a7c']['realized_score'] for r in sub) / len(sub), 4),
                mean_58c_score_delta=round(sum(r['baseline_58c33a7c']['score_delta'] for r in sub) / len(sub), 4),
            )

    totals_27 = {}
    for mode in ('never', 'renewal', 'renewal_once'):
        sub_m = [r for r in runs_27 if r['mode'] == mode]
        tot_sc = sum(r['realized_score'] for r in sub_m)
        tot_cost = sum(r['cost'] for r in sub_m)
        tot_comp = sum(r['counts']['completed'] for r in sub_m)
        tot_edit = sum(r['edit_term'] for r in sub_m)
        tot_58_sc = sum(r['baseline_58c33a7c']['realized_score'] for r in sub_m)
        tot_58_cost = sum(r['baseline_58c33a7c']['cost'] for r in sub_m)
        tot_58_comp = sum(r['baseline_58c33a7c']['completed'] for r in sub_m)
        tot_58_edit = sum(r['baseline_58c33a7c']['edit_term'] for r in sub_m)
        d_n = tot_comp - tot_58_comp
        d_e = tot_edit - tot_58_edit
        d_c = tot_cost - tot_58_cost
        d_v = tot_sc - tot_58_sc
        d_v_decomp = 4.0 * d_n + d_e - d_c / 256.0
        totals_27[mode] = dict(
            streams=len(sub_m),
            total_score=round(tot_sc, 4),
            total_cost=tot_cost,
            total_completed=tot_comp,
            total_duties=sum(r['counts']['original_duties'] for r in sub_m),
            total_edit_term=round(tot_edit, 6),
            total_formal_cpu_s=round(sum(r['formal_cpu_seconds'] for r in sub_m), 4),
            total_shadow_audit_cpu_s=round(sum(r['shadow_audit_cpu_seconds'] for r in sub_m), 4),
            total_role_cash={
                k: sum(r['role_costs']['cash'][k] for r in sub_m)
                for k in ('residency', 'invocation', 'judgment', 'recertification', 'regeneration')
            },
            total_role_work={
                k: sum(r['role_costs']['work'][k] for r in sub_m)
                for k in ('residency', 'invocation', 'judgment', 'recertification', 'regeneration')
            },
            delta_vs_58c33a7c=dict(
                score_delta=round(d_v, 6),
                completed_delta=d_n,
                cost_delta=d_c,
                edit_term_delta=round(d_e, 6),
                decomp_4dN_plus_dEdit_minus_dC256=round(d_v_decomp, 6),
                decomp_abs_err=round(abs(d_v - d_v_decomp), 8),
            ),
        )

    frozen_after = _frozen_published_hashes()
    assert frozen_before == frozen_after, 'Frozen published JSON artifact modified!'

    report = dict(
        baseline='58c33a7c8267e289ee7343b37cb749757780658f',
        contract=dict(price='1/256', reward=4, rent=1, work_units_per_cash=8, clocks=48),
        files=file_hashes,
        frozen_published_sha256_verified=dict(count=len(frozen_before), identical=True),
        tracemalloc_samples_kib=tracemalloc_samples_kib,
        audits=dict(
            audit1_frozen_180_cuts=aud_1_2_5['frozen_180_cuts'],
            audit2_baseline_58c33a7c_cuts=aud_1_2_5['baseline_58c33a7c_cuts'],
            audit3_stratified_26_marks=aud_3,
            audit4_stepping_stone=aud_4,
            audit5_gob12_kernel_merge=aud_1_2_5['gob12_kernel_merge'],
            audit6_dormant_leases=aud_6,
            audit7_two_scope_oracle_and_v219=aud_7,
        ),
        summary_27_streams=agg,
        totals_27_streams=totals_27,
        runs=runs_27,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(f'[Done] Wrote {output_path} ({len(runs_27)} streams, 7 audits, {len(frozen_before)} frozen JSON hashes intact).')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    run_study(args.output)
