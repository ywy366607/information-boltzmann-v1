"""Replay observed action–response pairs from an immutable event ledger."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.ib_local import shared_contact
from scripts.ib_local.body_weight_update import protect_body_update, step_optimizer
from scripts.ib_local.event_world_ledger import EventWorldStore
from scripts.ib_local.life_runtime import load_strict_engine
from scripts.native_policy_activation_storage import activation_storage


def factual_pairs(store, width):
    reads = {}
    for read in store.consumptions:
        if read.observer_id == 'mengli':
            reads.setdefault(read.event_id, []).append(read)
    cases = []
    for event in store.events.values():
        if len(event.reply_to_action_ids) != 1 or not event.payload_bytes:
            continue
        aid, = event.reply_to_action_ids
        action = store.actions.get(aid)
        if action is None or event.producer_id not in action.intended_recipients:
            continue
        if not (action.payload_bytes or action.references) or event.metadata.get('speech_end') in (
            'speaking', 'budget', 'interrupted', 'transport_error'
        ):
            continue
        if not any(r.payload_end == len(event.payload_bytes) and r.first_exposure_or_revisit == 'first_exposure'
                   for r in reads.get(event.event_id, ())):
            continue
        observed = shared_contact.observed_context(store, action.parent_context_event_ids,
                                                   action.actor_id, width, before=action.dispatched_at)
        refs = tuple(ref.content_bytes() for ref in action.references)
        if not observed and not refs:
            continue
        case = dict(observed=observed, anchors=(), recipients=action.intended_recipients,
                    words=action.payload_bytes, references=refs, responder=event.producer_id)
        cases.append((action.dispatched_at, aid, event.event_id, case, event.payload_bytes))
    return sorted(cases, key=lambda x: int(x[1].rsplit(':', 1)[-1]))


def select_even(rows, count):
    count = min(count, len(rows))
    return [rows[i*len(rows)//count] for i in range(count)]


def predict(engine, case, substitute=None):
    return shared_contact.forecast(engine, case, case['recipients'], case['words'] if substitute is None else substitute,
                                   case['references'], responder=case['responder'])


def shared_parent_pairs(store, rows, width):
    """Two factual effects on a shared, previously heard event."""
    groups = {}
    for row in rows:
        issued_at, aid, _, case, _ = row
        action = store.actions[aid]
        for parent in action.parent_context_event_ids:
            groups.setdefault((parent, case['responder']), []).append(row)
    pairs, seen = [], set()
    for (parent, _), group in groups.items():
        first = group[0]
        for second in group[1:]:
            if first[1] == second[1] or first[3]['words'] == second[3]['words']:
                continue
            identity = first[2], second[2]
            if identity in seen:
                continue
            action = store.actions[first[1]]
            condition = shared_contact.observed_context(store, (parent,), action.actor_id, width,
                                                        before=min(first[0], second[0]))
            if condition:
                seen.add(identity)
                pairs.append((first, second, condition))
                break
    return pairs


@torch.no_grad()
def evaluate_pairs(engine, pairs, targets):
    result = []
    for left, right, observed in pairs:
        first, second = [predict(engine, dict(r[3], observed=observed)) for r in (left, right)]
        delta = targets[left[2]] - targets[right[2]]
        difference = first - second
        correlation = float((delta * difference).mean())
        result.append(dict(events=(left[2], right[2]), direction=correlation,
                           delta_mse=float((delta - difference).square().mean())))
    return result


def accumulate(engine, case, wanted, params, directory, *, paired=None, mass=1., include_pos=True):
    with activation_storage(engine.params, directory, mode='tiered',
                            gpu_budget_bytes=256*1024**2, host_budget_bytes=512*1024**2):
        prediction = predict(engine, case)
        mse_pos = torch.nn.functional.mse_loss(prediction.float(), wanted.float())
        loss = mse_pos if include_pos else mse_pos.new_zeros(())
        if paired is not None:
            fixed_other, delta = paired
            loss = loss + .25 * torch.nn.functional.mse_loss(prediction.float() - fixed_other.float(), delta.float())
    grads = torch.autograd.grad(engine.outcome_weight * mass * loss, params, allow_unused=True)
    for param, grad in zip(params, grads, strict=True):
        if grad is not None:
            if param.grad is None:
                param.grad = grad
            else:
                param.grad.add_(grad)
    return float(loss.detach())


@torch.no_grad()
def evaluate(engine, panel, targets):
    result = []
    for i, (_, aid, eid, case, _) in enumerate(panel):
        target = targets[eid]
        all_alts = [row[3]['words'] for row in panel if row[3]['responder'] == case['responder']
                    and row[3]['words'] and row[3]['words'] != case['words']]
        long_alts = [w for w in all_alts if len(w) >= 12]
        real = float((predict(engine, case) - target).square().mean())
        swap_all = (float((predict(engine, case, all_alts[i % len(all_alts)]) - target).square().mean())
                    if all_alts else None)
        swap = (float((predict(engine, case, long_alts[i % len(long_alts)]) - target).square().mean())
                if len(case['words']) >= 12 and long_alts else None)
        alt_rec = 'book' if case['responder'] != 'book' else 'mother'
        swap_rec = float((shared_contact.forecast(
            engine, case, (alt_rec,), case['words'], case['references'], responder=alt_rec) - target).square().mean())
        result.append(dict(
            action_id=aid, event_id=eid, responder=case['responder'], mse=real,
            swap_mse=swap, contrast=None if swap is None else swap - real,
            all_word_contrast=None if swap_all is None else swap_all - real,
            swap_rec_mse=swap_rec, recipient_contrast=swap_rec - real,
        ))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', required=True, type=Path)
    p.add_argument('--work', required=True, type=Path)
    p.add_argument('--train-count', default=48, type=int)
    p.add_argument('--test-count', default=16, type=int)
    p.add_argument('--arm', choices=('head', 'shared', 'paired', 'contrast'), default='shared')
    p.add_argument('--save', action='store_true')
    a = p.parse_args()
    if min(a.train_count, a.test_count) < 1:
        p.error('train-count and test-count must be positive')
    t0 = time.monotonic()
    torch.set_num_threads(1)
    metadata = json.loads(a.source.with_name('last.metadata.json').read_text(encoding='utf-8'))
    data = metadata['mother_world']['mother_unified_port']['event_world_v21']['store']
    store = EventWorldStore()
    store.load_state_dict(data)
    all_cases = factual_pairs(store, int(metadata['config']['unified_world_port']['training_chunk_bytes']))
    action_ids = list(dict.fromkeys(row[1] for row in all_cases))
    later = set(action_ids[4*len(action_ids)//5:])
    early_cases = [row for row in all_cases if row[1] not in later]
    late_cases = [row for row in all_cases if row[1] in later]
    train_window = early_cases[-min(a.train_count, len(early_cases)):] if a.arm == 'contrast' else None
    seed_rows = (early_cases[max(0, len(early_cases) - len(train_window) - 32):len(early_cases) - len(train_window)]
                 if a.arm == 'contrast' else ())
    train = train_window if a.arm == 'contrast' else select_even(early_cases, a.train_count)
    holdout = select_even(late_cases, a.test_count)
    holdout_actions = {row[1] for row in holdout}
    assert train and holdout and not holdout_actions.intersection(row[1] for row in train)
    width = int(metadata['config']['unified_world_port']['training_chunk_bytes'])
    train_pairs = shared_parent_pairs(store, early_cases, width) if a.arm == 'paired' else ()
    test_pairs = shared_parent_pairs(store, late_cases, width)
    if a.arm == 'paired' and not train_pairs:
        p.error('paired training requires two factual actions with a shared heard event')
    if train_pairs:
        train_pairs = select_even(train_pairs, a.train_count)
        print(f'Using {len(train_pairs)} shared-event factual comparisons', flush=True)
    print(f'Loaded {len(all_cases)} factual pairs, using {len(train)} early and {len(holdout)} late', flush=True)
    a.work.mkdir(parents=True, exist_ok=False)
    spool = a.work / 'spool'
    spool.mkdir()
    os.environ['CGB_CHECKPOINT_SPOOL'] = str(spool)
    loaded = load_strict_engine(a.source, a.work, temp_dir=spool, warm_runtime=False)
    engine = loaded.engine
    engine.training_chunk_bytes = int(metadata['config']['unified_world_port']['training_chunk_bytes'])
    encoder = engine.model.encoder
    probe = engine.model.body.base.layers[-1].o_proj.weight
    before_weight = probe.detach().clone()
    print(f'Restored cycle {loaded.cycle} on {engine.device}', flush=True)
    fixed = {row[2]: row[-1] for row in (*seed_rows, *train, *holdout)}
    for left, right, _ in (*train_pairs, *test_pairs):
        fixed.update({left[2]: left[-1], right[2]: right[-1]})
    targets = {eid: shared_contact.target(engine, raw) for eid, raw in fixed.items()}
    before = evaluate(engine, holdout, targets)
    paired_before = evaluate_pairs(engine, test_pairs, targets)
    print('Frozen-target baseline ready', flush=True)
    train_scores = []
    params = tuple(encoder.parameters()) if a.arm == 'head' else engine.params
    contrast_donors = ([shared_contact._encode_donor(store, r[1], r[3], r[3]['responder'], targets[r[2]])
                        for r in seed_rows] if a.arm == 'contrast' else [])
    for i, (_, aid, eid, case, _) in enumerate(train):
        engine.optimizer.zero_grad(set_to_none=True)
        with protect_body_update(engine):
            if train_pairs:
                left, right, observed = train_pairs[i % len(train_pairs)]
                p_case, q_case = [dict(row[3], observed=observed) for row in (left, right)]
                p_label, q_label = targets[left[2]], targets[right[2]]
                with torch.no_grad():
                    p0, q0 = predict(engine, p_case), predict(engine, q_case)
                # Split the paired risk across two bounded backward passes,
                # leaving both baselines at the identical pre-update weights.
                p_loss = accumulate(engine, p_case, p_label, params, a.work/'activations',
                                    paired=(q0, p_label-q_label), mass=.5)
                q_loss = accumulate(engine, q_case, q_label, params, a.work/'activations',
                                    paired=(p0, q_label-p_label), mass=.5)
                row = dict(event_ids=(left[2], right[2]), risk=(p_loss+q_loss)/2)
            elif a.arm == 'contrast':
                matched = shared_contact._match_shared_donor(engine, store, contrast_donors, aid, case, case['responder'])
                pair_axis = None
                if matched is not None:
                    donor, shared_obs, pair_axis = matched
                    p_case = dict(case, observed=shared_obs)
                    q_case = dict(
                        observed=shared_obs,
                        anchors=(),
                        recipients=tuple(donor['recipients']),
                        words=bytes.fromhex(donor['words_hex']),
                        references=tuple(bytes.fromhex(h) for h in donor.get('references_hex', ())),
                        responder=donor['responder'],
                    )
                    d_target = torch.tensor(
                        donor['target'], device=targets[eid].device, dtype=targets[eid].dtype
                    ).view_as(targets[eid])
                    with torch.no_grad():
                        p0, q0 = predict(engine, p_case), predict(engine, q_case)
                    p_loss = accumulate(engine, p_case, targets[eid], params, a.work/'activations',
                                        paired=(q0, targets[eid] - d_target), mass=.5)
                    q_loss = accumulate(engine, q_case, d_target, params, a.work/'activations',
                                        paired=(p0, d_target - targets[eid]), mass=.5)
                    loss = 0.5 * (p_loss + q_loss)
                else:
                    loss = accumulate(engine, case, targets[eid], tuple(encoder.parameters()),
                                      a.work/'activations', mass=1.0)
                contrast_donors.append(shared_contact._encode_donor(store, aid, case, case['responder'], targets[eid]))
                del contrast_donors[:-32]
                row = dict(action_id=aid, event_id=eid, donor_paired=bool(matched is not None), pair_axis=pair_axis, mse=loss)
            else:
                loss = accumulate(engine, case, targets[eid], params, a.work/'activations')
                row = dict(action_id=aid, event_id=eid, mse=loss)
            for group in engine.groups:
                torch.nn.utils.clip_grad_norm_(group, 1., foreach=True, error_if_nonfinite=True)
            step_optimizer(engine)
        train_scores.append(row)
        if (i+1) % 8 == 0 or i+1 == len(train):
            print(f'Applied {i+1}/{len(train)} updates', flush=True)
    after = evaluate(engine, holdout, targets)
    report = dict(cycle=loaded.cycle, source_sha=loaded.source_sha, arm=a.arm,
                  all_factual_pairs=len(all_cases), train=train_scores, holdout_before=before, holdout_after=after,
                  matched_holdout_before=paired_before, matched_holdout_after=evaluate_pairs(engine, test_pairs, targets),
                  trunk_probe_displacement=float((probe.detach()-before_weight).norm()),
                  seconds=time.monotonic()-t0, device=str(engine.device),
                  peak_gpu_allocated=(torch.cuda.max_memory_allocated() if engine.device.type == 'cuda' else 0))
    if a.save:
        from scripts.ib_local.mother_checkpoint import save
        loaded.config['unified_world_port']['shared_contact'] = 'learn'
        report['checkpoint_sha256'] = save(engine, loaded.output, loaded.cycle, loaded.config)
    (a.work/'report.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    for name, rows in (('before', before), ('after', after)):
        cs = [r['contrast'] for r in rows if r.get('contrast') is not None]
        mean_c = (sum(cs) / len(cs)) if cs else None
        pos_c = sum(x > 0 for x in cs)
        ac = [r['all_word_contrast'] for r in rows if r.get('all_word_contrast') is not None]
        mean_ac = (sum(ac) / len(ac)) if ac else None
        pos_ac = sum(x > 0 for x in ac)
        rc = [r['recipient_contrast'] for r in rows if r.get('recipient_contrast') is not None]
        mean_rc = (sum(rc) / len(rc)) if rc else None
        pos_rc = sum(x > 0 for x in rc)
        print(name, 'MSE', sum(r['mse'] for r in rows)/len(rows),
              'word_contrast(>=12B)', mean_c, f'({pos_c}/{len(cs)})',
              'all_word_contrast', mean_ac, f'({pos_ac}/{len(ac)})',
              'recipient_contrast', mean_rc, f'({pos_rc}/{len(rc)})', flush=True)
    print('trunk displacement', report['trunk_probe_displacement'], flush=True)
    if a.arm == 'contrast':
        paired_rows = [r for r in train_scores if r.get('donor_paired')]
        by_axis = {}
        for r in paired_rows:
            ax = str(r.get('pair_axis'))
            by_axis[ax] = by_axis.get(ax, 0) + 1
        print(f'contrast donor_paired {len(paired_rows)}/{len(train_scores)} axes={by_axis}', flush=True)


if __name__ == '__main__':
    main()
