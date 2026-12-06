"""Build and restore the causal-water body used by native life and historical experiments."""
from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import fields, is_dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch import nn

from scripts.ib_local.gated_deltanet import GatedDeltaNetLM
from scripts.ib_local.language_navigation_kanli_v4b import attach_imagination
from scripts.ib_local.language_navigation_kanli_v4h import ReplyTopicWorld
from scripts.ib_local.language_navigation_kanli_v4m import WoodObservationBody
from scripts.ib_local.language_navigation_kanli_v4t import TypedWoodEngine
from scripts.ib_local.life_card import sha256_file
from scripts.ib_local.navigation_checkpoint import restore
from scripts.ib_local.navigation_read_credit import configure_read_credit
from scripts.ib_local.navigation_settlement import configure_settlement, configure_reward_memory
from scripts.ib_local.retrieved_table_credit import RetrievedCreditTable
from scripts.ib_local.table_gdn import TableGDN
from scripts.ib_local.world_source import decoded_world_bytes


class WaterReplyEngine(TypedWoodEngine):
    def plan(self, h):
        result = super().plan(h)
        if not torch.is_grad_enabled():
            enabled = self.model.memory.read_credit_enabled
            try:
                self.model.memory.read_credit_enabled = False
                blind = super().plan(h)[0]
            finally:
                self.model.memory.read_credit_enabled = enabled
            self._water_plan = dict(habit=result[0][0].detach().clone(),
                                    blind=blind[0].detach().clone())
        return result

    def step(self, *args, **kwargs):
        out = super().step(*args, **kwargs)
        return self.finish_water_choice(out)

    def finish_water_choice(self, out):
        record = self._pending_record
        logits = self._water_plan['habit'].new_tensor(record['choice_logits'])
        blind = logits-self._water_plan['habit']+self._water_plan['blind']
        out['water_direct_choice_tv'] = float((logits.softmax(-1)-blind.softmax(-1)).abs().sum()/2)
        out['water_preference_abs_max'] = float(self.model.memory.read_credit_mean.abs().max())
        out['water_credit_records'] = int((self.model.memory.read_credit_count > 0).sum())
        return out


def to_device(value, device):
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, nn.Module):
        return value.to(device)
    if is_dataclass(value) and not isinstance(value, type):
        return replace(value, **{field.name: to_device(getattr(value, field.name), device)
                                 for field in fields(value) if field.init})
    if isinstance(value, dict):
        return {k: to_device(v, device) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(to_device(v, device) for v in value)
    if isinstance(value, list):
        return [to_device(v, device) for v in value]
    return value


def configure_components(engine, cfg, *, restoring=False):
    """One component graph shared by native birth and complete-state restoration."""
    model = engine.model
    if cfg.get('wood_memory_features') == 14:
        # Reconstruct the known optional F input before strict state/optimizer
        # restore. Legacy checkpoints take the unchanged branch above.
        if cfg.get('wood_evidence_schema') != 2:
            raise ValueError('experimental F input lacks carried evidence; restore the declared predecessor')
        from scripts.ib_local.navigation_causal_wood import configure_causal_wood
        configure_causal_wood(engine, cfg['mode'])
        if cfg.get('wood_gain_mode') == 'direct_occurrence':
            from scripts.ib_local.navigation_direct_read import configure_direct_read
            configure_direct_read(engine, cfg['mode'])
    if cfg.get('internal_rollout') is not None:
        spec = cfg['internal_rollout']
        if spec['schema'] != 1:
            raise ValueError('unknown internal rollout schema')
        from scripts.ib_local.navigation_internal_rollout import configure_internal_rollout
        configure_internal_rollout(engine, spec['mode'])
    if cfg.get('bfss_dynamics') is not None:
        spec = cfg['bfss_dynamics']
        if spec['schema'] != 1:
            raise ValueError('unknown matrix momentum schema')
        from scripts.ib_local.navigation_bfss_dynamics import configure_momentum
        configure_momentum(engine, enabled=spec['enabled'], dt=spec['dt'],
                           frequency=spec['frequency'], coupling=spec['coupling'],
                           steps=spec['steps'])
    if cfg.get('momentum_wood') is not None:
        spec = cfg['momentum_wood']
        if spec['schema'] != 1:
            raise ValueError('unknown momentum-to-wood schema')
        from scripts.ib_local.navigation_momentum_wood import configure_momentum_wood
        configure_momentum_wood(engine)
    if cfg.get('relation_wood') is not None:
        spec = cfg['relation_wood']
        if spec['schema'] != 1:
            raise ValueError('unknown local relation schema')
        from scripts.ib_local.navigation_relation_wood import configure_relation_wood
        configure_relation_wood(engine, ridge=spec['ridge'], scale=spec['scale'])
    if cfg.get('question_context') is not None:
        if cfg['question_context']['schema'] != 1:
            raise ValueError('unknown question context schema')
        from scripts.ib_local.navigation_question_context import configure_question_context
        configure_question_context(engine)
    if cfg.get('shadow_preview') is not None:
        spec = cfg['shadow_preview']
        if spec['schema'] != 1:
            raise ValueError('unknown shadow preview schema')
        from scripts.ib_local.navigation_shadow_preview import configure_shadow_preview
        configure_shadow_preview(engine, samples=spec['samples'], mode=spec.get('mode', 'observe'),
                                 candidate_kind=spec.get('candidate_kind', 'raw'))
    if cfg.get('mother_boundary') is not None:
        if cfg['mother_boundary']['schema'] != 1:
            raise ValueError('unknown mother boundary schema')
        from scripts.ib_local.navigation_mother_boundary import configure_mother_boundary
        configure_mother_boundary(engine)
    if cfg.get('persistent_question') is not None:
        if cfg['persistent_question']['schema'] != 1:
            raise ValueError('unknown persistent question schema')
        from scripts.ib_local.navigation_persistent_question import configure_persistent_question
        configure_persistent_question(engine)
    if cfg.get('bound_question_shadow') is not None:
        if cfg['bound_question_shadow']['schema'] != 1 or cfg.get('persistent_question') is None:
            raise ValueError('invalid bound-question shadow schema')
        engine.bound_question_shadow = True
    if cfg.get('joint_question_update') is not None:
        if cfg['joint_question_update']['schema'] != 1 or cfg.get('bound_question_shadow') is None:
            raise ValueError('invalid joint-question update schema')
        engine.joint_question_update = True
    if cfg.get('align_question_boundary') is not None:
        if cfg['align_question_boundary']['schema'] != 1 or cfg.get('joint_question_update') is None:
            raise ValueError('invalid question boundary alignment schema')
        engine.align_question_boundary = True
    if cfg.get('mother_shadow') is not None:
        if cfg['mother_shadow']['schema'] != 1 or cfg.get('joint_question_update') is None:
            raise ValueError('invalid mother shadow schema')
        engine.mother_shadow_enabled = True
    if cfg.get('question_parent_carry') is not None:
        if cfg['question_parent_carry']['schema'] != 1 or not getattr(engine, 'mother_shadow_enabled', False):
            raise ValueError('question parent carry requires mother-shadow evidence')
        engine.question_parent_carry = True
    if cfg.get('causal_program') is not None:
        if cfg['causal_program']['schema'] != 1:
            raise ValueError('unknown shared causal program schema')
        from scripts.ib_local.navigation_causal_program import configure_causal_program
        configure_causal_program(engine, evidence_budget=cfg['causal_program'].get('evidence_budget'),
                                capacity=cfg['causal_program'].get('capacity',
                                    cfg['causal_program'].get('relation_capacity')))
    if cfg.get('gain_clipping') is not None:
        if cfg['gain_clipping']['schema'] != 1:
            raise ValueError('unknown gain clipping schema')
        from scripts.ib_local.navigation_gain_clipping import prepare_gain_clipping
        prepare_gain_clipping(engine)
    if cfg.get('small_native_replay') is not None:
        from scripts.ib_local.small_gdn_experience import configure_small_replay
        configure_small_replay(engine, cfg['small_native_replay'])
    if cfg.get('learned_head_coupling') is not None:
        if cfg['learned_head_coupling'].get('schema') != 1:
            raise ValueError('unknown learned head coupling schema')
        from scripts.ib_local.navigation_learned_coupling import configure_learned_coupling
        configure_learned_coupling(engine, cfg['learned_head_coupling']['kind'])
    if cfg.get('joint_world_cycle') is not None:
        spec = cfg['joint_world_cycle']
        if spec['schema'] != 1:
            raise ValueError('unknown joint world-cycle schema')
        from scripts.ib_local.navigation_joint_cycle import configure_joint_cycle
        configure_joint_cycle(engine, spec['proposal_budget'], binding_budget=spec.get('binding_budget'),
                              successor_budget=spec.get('successor_budget'))
    if cfg.get('generative_relations') is not None:
        if cfg['generative_relations']['schema'] != 1:
            raise ValueError('unknown generative relation schema')
        from scripts.ib_local.navigation_generative_cycle import configure_generative_cycle
        configure_generative_cycle(engine)
    if cfg.get('shared_relation_basis') is not None:
        spec=cfg['shared_relation_basis']
        if not (spec.get('schema') == 1 and spec.get('features') == [4,5] or
                spec.get('schema') == 2 and spec.get('kind') == 'native_diagonal'):
            raise ValueError('unknown shared causal mechanism coordinates')
        from scripts.ib_local.shared_relation_basis import configure_shared_relation_basis
        configure_shared_relation_basis(engine, schema=spec['schema'])
    if cfg.get('joint_relation_update') is not None:
        if cfg['joint_relation_update'].get('schema')!=1:
            raise ValueError('unknown joint relation update schema')
        engine.joint_relation_update_schema=model.joint_relation_update_schema=1
        revision=cfg['joint_relation_update'].get('implementation_revision',1)
        if revision not in (1,2,3,4):raise ValueError('unknown joint relation implementation revision')
        engine.joint_relation_update_revision=model.joint_relation_update_revision=revision
        if revision>=3:
            from scripts.ib_local.relation_evidence import configure_support_ids
            configure_support_ids(engine)
    if cfg.get('content_question') is not None:
        if cfg['content_question'].get('schema') != 1:
            raise ValueError('unknown content-conditioned question scope')
        from scripts.ib_local.question_language_port import configure_content_question
        configure_content_question(engine)
    if cfg.get('body_growth') is not None:
        from scripts.ib_local.navigation_body_growth import configure_body_growth
        configure_body_growth(engine, cfg['body_growth'], initialize=False)
    if cfg.get('variable_expression') is not None:
        from scripts.ib_local.variable_expression import configure_variable_expression
        configure_variable_expression(engine, initialize=False)
    if cfg.get('past_present_coevolution') is not None:
        from scripts.ib_local.past_present_coevolution import configure_coevolution
        configure_coevolution(engine, cfg['past_present_coevolution'], initialize=False)
    if cfg.get('adaptive_dynamics') is not None:
        from scripts.ib_local.adaptive_hamiltonian import configure as configure_adaptive
        split_theta = bool(cfg.get('adaptive_dynamics_split_theta'))
        configure_adaptive(engine, initialize=False, split_theta=split_theta)
    if cfg.get('contact_momentum') is not None:
        if cfg['contact_momentum']['schema'] != 1:
            raise ValueError('unknown contact momentum schema')
        from scripts.ib_local.contact_momentum import configure as configure_contact
        configure_contact(engine, initialize=False)
    if cfg.get('learnable_precision_scales') is not None:
        from scripts.ib_local.learnable_precision_scales import configure as configure_scales
        configure_scales(engine, cfg['learnable_precision_scales'], initialize=False)
    if cfg.get('learnable_alif_rhythm') is not None:
        r_cfg = cfg['learnable_alif_rhythm']
        if r_cfg.get('schema') != 1:
            raise ValueError('unknown learnable alif rhythm schema')
        from scripts.ib_local.learnable_alif_rhythm import configure as configure_rhythm_learn
        configure_rhythm_learn(
            engine, initialize=False,
            **{k: v for k, v in r_cfg.items() if k != 'schema'},
        )
    if cfg.get('phase_space_boltzmann') is not None:
        pb_cfg = cfg['phase_space_boltzmann']
        if pb_cfg.get('schema') != 1:
            raise ValueError('unknown phase_space_boltzmann schema')
        from scripts.ib_local.phase_space_boltzmann import configure as configure_psb
        configure_psb(
            engine, initialize=False,
            **{k: v for k, v in pb_cfg.items() if k != 'schema'},
        )
    if cfg.get('root_latent_planning') is not None:
        rlp_cfg = cfg['root_latent_planning']
        if rlp_cfg.get('schema') != 1:
            raise ValueError('unknown root_latent_planning schema')
        from scripts.ib_local.root_latent_planning import configure as configure_rlp
        configure_rlp(engine, **{k: v for k, v in rlp_cfg.items() if k != 'schema'})
    if cfg.get('hnet_chunking') is not None:
        h_cfg = cfg['hnet_chunking']
        if h_cfg.get('schema') != 1:
            raise ValueError('unknown hnet_chunking schema')
        from scripts.ib_local.hnet_chunking import configure as configure_hnet
        configure_hnet(
            engine, initialize=False,
            **{k: v for k, v in h_cfg.items() if k != 'schema'},
        )
    if cfg.get('gaze_pointer') is not None:
        g_cfg = cfg['gaze_pointer']
        if g_cfg.get('schema') not in (1, 2):
            raise ValueError('unknown gaze_pointer schema')
        from scripts.ib_local.gaze_pointer import configure as configure_gaze
        configure_gaze(
            engine, initialize=False,
            **{k: v for k, v in g_cfg.items() if k != 'schema'},
        )
    if cfg.get('question_evidence_chain') is not None:
        qc_cfg = cfg['question_evidence_chain']
        if qc_cfg.get('schema') not in (1, 2):
            raise ValueError('unknown question_evidence_chain schema')
        from scripts.ib_local.question_evidence_chain import configure as configure_question_chain
        configure_question_chain(
            engine, initialize=False,
            **{k: v for k, v in qc_cfg.items() if k != 'schema'},
        )
    if cfg.get('encoder_subspace_metric') is not None:
        esm_cfg = cfg['encoder_subspace_metric']
        if esm_cfg.get('schema') not in (1, 2):
            raise ValueError('unknown encoder_subspace_metric schema')
        from scripts.ib_local.encoder_subspace_metric import configure as configure_esm
        _esm_keys = ('damping', 'drift_budget', 'post_step', 'support_restricted', 'anchor_capacity', 'anchor_bound_source')
        configure_esm(engine, seed_anchors=False, **{k: esm_cfg[k] for k in _esm_keys if k in esm_cfg})
    if cfg.get('plasticity_contract') is not None:
        from scripts.ib_local.plasticity_contract import ensure_state as ensure_plasticity_state
        ensure_plasticity_state(engine)
    if cfg.get('alif_executive') is not None:
        pb = int(cfg['alif_executive'].get('piece_bytes', 0) or 0)
        if pb > int(getattr(engine.model, 'max_chunk', 0)):
            engine.model.max_chunk = pb
        if pb > 640 and hasattr(engine.model, 'memory'):
            engine.model.memory.max_commit_chunk = max(int(getattr(engine.model.memory, 'max_commit_chunk', 0)), pb)
    if not restoring and cfg.get('shared_revision_learning') is not None:
        from scripts.ib_local.finite_use_value import configure_revision_learning
        configure_revision_learning(engine, cfg, schema=cfg['shared_revision_learning']['schema'])
    return engine


def build(checkpoint, device='cuda', *, table_storage=None, allow_external_archive=False,
          return_world_state=False, checkpoint_state=None, checkpoint_sha=None):
    if checkpoint_state is None:
        from scripts.ib_local.compressed_checkpoint import checkpoint_stream
        with checkpoint_stream(checkpoint) as stream:
            checkpoint_state = torch.load(stream, map_location='cpu', weights_only=False)
    state = checkpoint_state
    cfg = state["config"]
    if cfg.get('causal_archive') is not None and not allow_external_archive:
        raise ValueError('use the mother continuation loader to restore the bound external causal archive')
    root = Path('data/ib_owt_10000')
    offset = json.loads((root/'tokenizer.json').read_text())['offset']
    if 'source_raw_bounds' in cfg:
        bounds = cfg['source_raw_bounds']
        window = cfg['topic_window']
    elif cfg.get('stage') == 'causal water in the complete real OWT reply loop':
        bounds = cfg['source']['source_raw_bounds']
        # The first saved reply-run schema used the fixed 4096-byte world
        # but only stored its size in the ancestor configuration. Admit that
        # known schema without requiring the ancestor checkpoint to exist.
        window = cfg['source'].get('topic_window', 4096)
    else:
        raise ValueError('unknown real-language checkpoint world contract')
    train = np.load(root/'train.npy', mmap_mode='r')
    raw = np.asarray(train[bounds[0]:min(bounds[1], len(train))])
    source = decoded_world_bytes(raw, offset)
    del train, raw
    if cfg.get('natural_text_corpus') is not None:
        from scripts.ib_local.natural_text_world import extended_source
        source = extended_source(source, cfg['natural_text_corpus'])
    world = ReplyTopicWorld(source, window=window, seed=cfg['seed'])
    if cfg.get('native_body') is not None:
        from scripts.ib_local.native_navigation_body import construct_engine
        engine = construct_engine(cfg, world, device=device, restoring=True,
            response_bytes=state['engine']['response_bytes'],
            holdout_bytes=state['engine']['holdout_bytes'])
        model, optimizer = engine.model, engine.optimizer
    else:
        base = TableGDN(GatedDeltaNetLM(256, 128, 4, 4, 'decay_then_delta', 256, 4, 32.,
                                       decay_init='log_timescale'), True).to(device)
        optimizer = torch.optim.AdamW(base.parameters(), lr=3e-4, foreach=True)
        model = attach_imagination(WoodObservationBody(base))
        optimizer.add_param_group(dict(params=[p for n,p in model.named_parameters()
                                              if not n.startswith('body.')], lr=3e-4))
        engine = WaterReplyEngine(model, optimizer, state['engine']['recurrent'].to(device),
            RetrievedCreditTable(orders=(0,), heads=1, slots_log2=1), world,
            state['engine']['pending'], np.random.default_rng(cfg['seed']), 'active',
            32, state['engine']['response_bytes'], state['engine']['holdout_bytes'], capture=False)
    configure_components(engine, cfg, restoring=True)
    state['engine'] = to_device(state['engine'], device)
    # This state came from a private torch.load and is discarded below; the
    # table may safely own its loaded arrays, avoiding a full duplicate.
    table_dir = None if table_storage is None else Path(table_storage) / uuid.uuid4().hex
    restore(engine, state, take_table_ownership=True, table_storage=table_dir)
    if 'gdn_association_binding' in cfg:
        from scripts.ib_local.gdn_process import restore as restore_association
        restore_association(engine, cfg)
    if cfg.get('body_growth') is not None or cfg.get('native_body') is not None:
        from scripts.ib_local.navigation_body_growth import validate_pending_participation
        validate_pending_participation(engine)
    engine.device = next(model.parameters()).device
    source_meta = dict(checkpoint=str(checkpoint), sha256=checkpoint_sha or sha256_file(checkpoint),
        cycle=state['cycle'], world_source_bytes=len(source),
        topic_window=window,
        world_source_sha256=hashlib.sha256(source).hexdigest(), source_raw_bounds=bounds,
        world='same restored OWT ReplyTopicWorld, including cursor, seen bitmap and RNG',
        optimizer_states=len(optimizer.state), pending_actor=engine.prev is not None)
    # The payload retains the complete world boundary. Metadata is only a
    # preview and may omit dynamic optimizer/session state.
    restored_world = state['world'] if return_world_state else None
    del state
    valid_raw = np.load(root/'validation.npy', mmap_mode='r')

    result = engine, valid_raw, offset, source_meta
    return (*result, restored_world) if return_world_state else result
