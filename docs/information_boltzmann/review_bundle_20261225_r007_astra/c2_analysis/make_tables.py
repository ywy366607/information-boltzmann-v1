"""Print the markdown tables of REPORT.md from results.json (no computation beyond formatting)."""
import json
import sys

R = json.load(open('E:/mengli-runs/addressing/c2_analysis/results.json', encoding='utf-8'))
T = R['tables']
ARMS = ['enc_out', 'l28_in', 'l31_in', 'final', 'surface']
NAME = {'enc_out': '编码器出口', 'l28_in': '第28层输入', 'l31_in': '第31层输入', 'final': 'final_norm', 'surface': '表面对照'}


def f(x, d=3):
    return '—' if x is None else (f'{x:.{d}f}' if isinstance(x, float) else str(x))


def main_table(col, var, classes):
    print(f'\n列：{col}，填写顺序：{var}\n')
    print('| 类 | 臂 | n | 有正确条目 | 中位名次 | MRR | hit@1 | hit@16 | hit@64 | hit@256 | 质量 τ=0.03 | τ=0.1 | τ=0.3 | 自指率 | 随机排序 MRR | 随机 hit@64 |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for cls in classes:
        for a in ARMS:
            t = T.get(f'{a}|{col}|{var}|{cls}')
            if not t or not t['n']:
                continue
            print(f"| {cls} | {NAME[a]} | {t['n']} | {f(t['present'],2)} | {f(t['median_rank_present'],0)} | {f(t['mrr'])} | {f(t['hit1'],2)} | "
                  f"{f(t['hit16'],2)} | {f(t['hit64'],2)} | {f(t['hit256'],2)} | {f(t['mass64_0.03'])} | {f(t['mass64_0.1'])} | {f(t['mass64_0.3'])} | "
                  f"{f(t['selfref'],2)} | {f(t['chance_mrr'])} | {f(t['chance_hit64'],2)} |")


def tests(col, var, classes, metric='rr'):
    print(f'\n配对检验（主干层 − 表面对照），列 {col}，{var}，指标 {metric}\n')
    print('| 类 | 层 | 格数 | 任务簇 | 主干均值 | 对照均值 | 差 | 自助法单侧95%下界 | 胜/负/平 | 符号检验 p | 胜过对照 |')
    print('|---|---|---|---|---|---|---|---|---|---|---|')
    for cls in classes:
        for L in ARMS[:4]:
            v = R['tests'].get(f'{L}|{col}|{var}|{cls}|{metric}')
            if not v or not v.get('n_slots'):
                continue
            print(f"| {cls} | {NAME[L]} | {v['n_slots']} | {v['n_clusters']} | {f(v['mean_a'])} | {f(v['mean_b'])} | {f(v['mean_diff'])} | "
                  f"{f(v['boot_lo95_onesided'])} | {v['wins']}/{v['losses']}/{v['ties']} | {f(v['p_sign'])} | {'是' if v['beats'] else '否'} |")


def copy_split():
    print('\n按“示范值是否已等于真值”拆分（无书页、教师强制）\n')
    print('| 类 | 示范值=真值 | 臂 | n | MRR | hit@1 | hit@64 | 自指率 | 随机排序 MRR / hit@64 |')
    print('|---|---|---|---|---|---|---|---|---|')
    for cls in ('reach', 'interf', 'nomark'):
        for cp in ('True', 'False'):
            for a in ARMS:
                t = T.get(f'{a}|nobook|teacher|{cls}|copy={cp}')
                if not t or not t['n']:
                    continue
                print(f"| {cls} | {'是' if cp == 'True' else '否'} | {NAME[a]} | {t['n']} | {f(t['mrr'])} | {f(t['hit1'],2)} | {f(t['hit64'],2)} | {f(t['selfref'],2)} | {f(t['chance_mrr'])} / {f(t['chance_hit64'],2)} |")


def inline():
    print('\n行内定位参照（候选只含本任务行的词段）\n')
    print('| 类 | 臂 | n | 有正确条目 | MRR | hit@1 | 随机排序 MRR |')
    print('|---|---|---|---|---|---|---|')
    for cls in ('reach_task_id', 'reach_delegator', 'interf', 'aligned_marked'):
        for a in ARMS:
            t = T.get(f'{a}|inline|teacher|{cls}')
            if not t or not t['n']:
                continue
            print(f"| {cls} | {NAME[a]} | {t['n']} | {f(t['present'],2)} | {f(t['mrr'])} | {f(t['hit1'],2)} | {f(t['chance_mrr'])} |")


def ridge():
    print('\n线性上界（岭回归 查询→正确键，按任务交替二折，无书页列；每层取各 λ 中 hit@64 最高者，另列 MRR 最高者）\n')
    print('| 类 | 层 | n（有正确条目） | 最佳 λ（hit@64） | hit@64 | 短名单内正确条目数 | MRR | hit@1 | 原主干 hit@64 / MRR（全部格） | 随机排序 hit@64 / MRR |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    for cls in ('reach', 'interf', 'nomark', 'aligned_marked'):
        for L in ARMS[:4]:
            best = None
            for lam in ('0.1', '1.0', '10.0', '100.0'):
                t = T.get(f'ridge_{L}_lam{lam}|nobook|teacher|{cls}')
                if t and t['n'] and (best is None or t['hit64'] > best[1]['hit64']):
                    best = (lam, t)
            if best is None:
                continue
            lam, t = best
            raw = T[f'{L}|nobook|teacher|{cls}']
            print(f"| {cls} | {NAME[L]} | {t['n']} | {lam} | {f(t['hit64'],2)} | {f(t['ncorr64'],1)} | {f(t['mrr'])} | {f(t['hit1'],2)} | "
                  f"{f(raw['hit64'],2)} / {f(raw['mrr'])}（n={raw['n']}） | {f(t['chance_hit64'],2)} / {f(t['chance_mrr'])} |")


def tau():
    print('\nτ 与 K 的敏感性：无表面标记位与干扰格合并（无书页、教师强制）上，正确条目所得概率质量的均值\n')
    print('| 臂 | ' + ' | '.join(f'K={K} τ={t}' for K in (16, 64, 256) for t in (0.03, 0.1, 0.3)) + ' |')
    print('|---|' + '---|' * 9)
    for a in ARMS:
        v = R['tau'][a]
        print(f'| {NAME[a]} | ' + ' | '.join(f(v[f"K{K}_tau{t}"]) for K in (16, 64, 256) for t in (0.03, 0.1, 0.3)) + ' |')


def info():
    print('\n每个种子的索引规模与样本\n')
    print('| 种子 | 条目总数（含书页） | 不含书页 | 每拍新段 不含书页 均值/最大 | 含书页 均值/最大 | 任务 | 做法 | 段一致性（缺/多） |')
    print('|---|---|---|---|---|---|---|---|')
    for s in ('7', '11', '1', '2', '3'):
        i = R['info'][s]
        sc = i['segments_check']
        print(f"| {s} | {i['entries_total']} | {i['entries_nobook']} | {i['new_per_tick_nobook_mean']:.1f}/{i['new_per_tick_nobook_max']} | "
              f"{i['new_per_tick_book_mean']:.1f}/{i['new_per_tick_book_max']} | {i['n_tasks']} | {i['n_ways']} | {sc['missing_in_record']}/{sc['extra_in_record']} |")
    g = R['info'].get('geometry', {})
    if g:
        print('\n几何诊断（只作解释，不进裁决）：随机两条不含书页键的平均余弦；查询三项的平均范数\n')
        print('| 臂 | 平均成对余弦 | 位键范数 | 处境范数 | 已填前缀范数 |')
        print('|---|---|---|---|---|')
        for a in ARMS:
            d = g.get(a, {})
            vals = list(d.values())
            if not vals:
                continue
            m = lambda k: sum(v[k] for v in vals if v[k] is not None) / max(1, sum(v[k] is not None for v in vals))
            print(f"| {NAME[a]} | {m('mean_pair_cos_nobook'):.3f} | {m('slot_norm'):.2f} | {m('situation_norm'):.2f} | {m('prefix_norm'):.2f} |")


if __name__ == '__main__':
    what = sys.argv[1]
    if what == 'main':
        main_table(sys.argv[2], sys.argv[3], sys.argv[4].split(','))
    elif what == 'tests':
        tests(sys.argv[2], sys.argv[3], sys.argv[4].split(','), sys.argv[5] if len(sys.argv) > 5 else 'rr')
    else:
        globals()[what]()
