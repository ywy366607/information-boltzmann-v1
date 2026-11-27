"""Event-boundary adoption and bounded observations of the existing optimizer."""
import re

import torch

from information_boltzmann.budgeted_adamw import BudgetedAdamW, attach_budgeted_adamw
from information_boltzmann.cgb_cpd_optimizer import ClosedLoopPlasticityAdamW, attach_cgb_cpd


def configure(engine, config, policy, cycle):
    inherited = config.get('optimizer_plasticity', {}).get('kind', 'adamw')
    if policy is None:
        policy = inherited
    if policy not in ('adamw', 'budgeted', 'cgb_cpd'):
        raise ValueError('unknown optimizer policy')
    if policy == 'adamw' and isinstance(engine.optimizer, (BudgetedAdamW, ClosedLoopPlasticityAdamW)):
        raise ValueError('do not silently discard adopted budget observer history')
    if policy == 'budgeted' and isinstance(engine.optimizer, ClosedLoopPlasticityAdamW):
        raise ValueError('cannot downgrade CGB-CPD optimizer state silently back to BudgetedAdamW')
    if policy == 'budgeted' and not isinstance(engine.optimizer, BudgetedAdamW):
        attach_budgeted_adamw(engine.optimizer, allocation=True, cooling=True, fused=True)
        config['optimizer_plasticity'] = dict(schema=2, kind='budgeted', adopted_at_cycle=cycle,
            cold_start_rule='recent_signal_upper_v2',
            clocks='per-parameter Adam plus local observer; no global age annealing',
            boundary='after real loss, delayed credit and existing clipping; before state continuation',
            retained='all parameters/groups/lrs/m/v/steps; complete S/P/M, archives, world, pending actor',
            layout=64, allocation=True, cooling=True, fused=True)
    if policy == 'budgeted' and config['optimizer_plasticity'].get('cold_start_rule') != 'recent_signal_upper_v2':
        prior = config['optimizer_plasticity']
        config['optimizer_plasticity'] = dict(prior,schema=2,cold_start_rule='recent_signal_upper_v2',
            rule_recorded_at_cycle=cycle,prior_rule=prior.get('cold_start_rule','unversioned_admission'))
    if policy == 'cgb_cpd':
        if not isinstance(engine.optimizer, ClosedLoopPlasticityAdamW):
            attach_cgb_cpd(engine.optimizer, allocation=True, cooling=True, fused=True)
        config['optimizer_plasticity'] = dict(
            schema=3,
            kind='cgb_cpd',
            adopted_at_cycle=cycle,
            coherence_rule='common_weight_cross_energy_v1',
            shape_rule='fast_scale_slow_simplex_shape_v1',
            allocation_rule='positive_floor_balanced_cells_v1',
            clocks='integer per-parameter observation count; zero global age annealing',
            retained='all parameters/groups/lrs/m/v_shape_scale; complete S/P/M, archives, world, pending actor',
            layout=64,
            allocation=True,
            cooling=True,
            fused=True,
        )
    return policy


def configure_wiener_gate(engine, config, enabled: bool):
    opt = engine.optimizer
    if isinstance(opt, ClosedLoopPlasticityAdamW):
        return
    if not isinstance(opt, BudgetedAdamW):
        raise ValueError('wiener_gate requires BudgetedAdamW')
    opt.defaults['wiener_gate'] = bool(enabled)
    for group in opt.param_groups:
        group['wiener_gate'] = bool(enabled)
    policy = dict(config.get('optimizer_plasticity', {}))
    policy['wiener_gate'] = bool(enabled)
    config['optimizer_plasticity'] = policy


@torch.no_grad()
def diagnostics(engine):
    """One compact device read for per-layer real write fractions, not per-byte."""
    opt = engine.optimizer
    is_cpd = isinstance(opt, ClosedLoopPlasticityAdamW)
    if not isinstance(opt, BudgetedAdamW) and not is_cpd:
        return dict(kind='adamw')
    gate_key = 'cpd_gate' if is_cpd else 'budget_gate'
    state_prefix = 'cpd_' if is_cpd else 'budget_'
    groups = {}
    roles = {}
    for name, p in engine.model.named_parameters():
        state = opt.state.get(p, {})
        if gate_key not in state: continue
        match = re.match(r'body\.base\.layers\.(\d+)\.', name)
        key = f'L{int(match[1])+1}' if match else 'auxiliary'
        groups.setdefault(key, []).append((state[gate_key].reshape(-1), p.numel()))
        if not match:
            role = ('.'.join(name.split('.')[:2]) if name.startswith(('body.','kanli.'))
                    else name.split('.')[0])
            roles.setdefault(role, []).append((state[gate_key].reshape(-1), p.numel()))
    labels, summaries = [], []
    for key, entries in [*groups.items(), *((f'role:{k}',v) for k,v in roles.items())]:
        total = sum(n for _,n in entries)
        # Param-weighted gate: a large projection cannot disappear behind many
        # tiny bias tensors. Exact zero is an observed hold, never a cutoff.
        mean = sum(g.mean()*(n/total) for g,n in entries)
        zero = sum((g == 0).float().mean()*(n/total) for g,n in entries)
        summaries.append(torch.stack((mean, zero)))
        labels.append(key)
    values = torch.stack(summaries).cpu().tolist() if summaries else []
    stats = {key:dict(mean_write_fraction=v[0], held_fraction=v[1]) for key,v in zip(labels, values)}
    return dict(kind=('cgb_cpd' if is_cpd else 'budgeted'),
                layers={k:v for k,v in stats.items() if not k.startswith('role:')},
                mechanisms={k[5:]:v for k,v in stats.items() if k.startswith('role:')},
                extra_state_bytes=sum(v.numel()*v.element_size() for s in opt.state.values()
                    for k,v in s.items() if k.startswith(state_prefix) and torch.is_tensor(v)))
