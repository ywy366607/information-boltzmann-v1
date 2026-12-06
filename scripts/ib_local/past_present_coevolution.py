"""One retrieved field co-evolves with causal language through every layer.

Facts are immutable versioned anchors. The extra recurrent coordinates are
contextual interpretations, not new observations or copies of an archive.
Every layer uses its actual shared language operators plus one shared compact
memory FFN. Work is bounded by slots*rank, independently of lifetime length.
"""
from __future__ import annotations

import math
import weakref

import torch
from torch import nn
from torch.nn import functional as F

from scripts.ib_local.causal_workspace_scan import causal_scan
from scripts.ib_local.quadratic_revision import diagonal_gain


class PastPresentField(nn.Module):
    def __init__(self, width, latent, slots=8, rank=32):
        super().__init__()
        if not 1 <= rank <= width or slots < 1:
            raise ValueError('invalid bounded co-evolution workspace')
        self.slots, self.rank = slots, rank
        self.candidate_limit = self.baseline_slots = slots
        self.admission = 'legacy'
        self.native = False
        self.key = nn.Linear(latent, rank, bias=False)
        self.bind = nn.Linear(4*latent, rank, bias=False)
        self.memory_norm = nn.RMSNorm(rank)
        self.memory_gate = nn.Linear(2*rank, 1)
        self.memory_ffn = nn.Sequential(nn.Linear(rank, 2*rank, bias=False), nn.SiLU(),
                                        nn.Linear(2*rank, rank, bias=False))
        self.read_gate = nn.Linear(rank, 1)
        self.null = nn.Linear(rank, 1)
        # Nonzero ordinary initialization: no zero multiplier blocks learning.
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        self.register_buffer('anchors', torch.zeros(4, slots, width))
        self.register_buffer('slots_id', torch.zeros(slots, dtype=torch.long))
        self.register_buffer('versions', torch.full((slots,), -1, dtype=torch.long))
        self.register_buffer('valid', torch.zeros(slots, dtype=torch.bool))
        self.register_buffer('preference', torch.zeros(slots))
        # Explicit scalar permits read-only no-field interventions, including
        # CUDA graphs, without changing workset identity or other parameters.
        self.register_buffer('enabled', torch.ones(()))

    @property
    def state_size(self):
        return 0 if self.native else self.slots*self.rank

    def use_native_state(self):
        if not self.native:
            latent = self.key.in_features
            self.register_buffer('applications', self.anchors.new_zeros(3, self.slots, latent))
            self.native = True

    def project(self, owner):
        """Real contacts are observations; applicable laws contribute changes."""
        encoded = owner.encoder(self.anchors)
        source = encoded[0]
        bound = self.bind(encoded.permute(1, 0, 2).flatten(1))
        if self.native:
            z, a, change = self.applications.unbind()
            state_map, action_map, effect_map, _ = self.bind.weight.chunk(4, dim=1)
            application = F.linear(z, state_map) + F.linear(a, action_map) + F.linear(change, effect_map)
            is_law = self.slots_id[:, None] < 0
            source = torch.where(is_law, z, source)
            bound = torch.where(is_law, application, bound)
        return F.normalize(self.key(source), dim=-1), bound.tanh()

    def condition(self, owner, hidden):
        """The conditional read is part of the input to the sole recurrent body."""
        from scripts.ib_local.native_replay_batch import for_field

        values, keys, bias = self.prepare(owner, *hidden.shape[:2])
        layer = owner.base.layers[0]
        q = F.linear(layer.norm(hidden), layer.q_proj.weight[:self.rank])
        directions = self.memory_norm(values)
        local_keys = F.linear(directions, layer.k_proj.weight[:self.rank, :self.rank])
        score = ((keys + F.normalize(local_keys, dim=-1)) * F.normalize(q, dim=-1)[:, :, None]).sum(-1)
        panel = for_field(self)
        valid = self.valid[None, None] if panel is None else panel.valid[:, None]
        score = (score / math.sqrt(self.rank) + bias).masked_fill(~valid, -torch.inf)
        weights = torch.cat((score, self.null(q)), -1).softmax(-1)[..., :-1]
        write = F.linear(layer.norm(hidden), layer.v_proj.weight[:self.rank]).tanh()
        proposal = (values + self.memory_ffn(directions) + weights[..., None] * write[:, :, None]).tanh()
        gate = diagonal_gain(self.memory_gate(torch.cat((q[:, :, None].expand_as(values), directions), -1)))
        recalled = (weights[..., None] * gate * proposal).sum(-2)
        dose = self.read_gate(q).sigmoid() * self.enabled
        return hidden + F.linear(recalled, layer.o_proj.weight[:, :self.rank]) * dose

    def identities(self):
        """Versioned workset inputs, including both episodes and executable laws."""
        return tuple(
            (slot, version) for slot, version, valid in
            zip(self.slots_id.tolist(), self.versions.tolist(), self.valid.tolist(), strict=True)
            if valid
        )

    def prepare(self, owner, batch, length):
        cached = getattr(self, '_decode_projection_cache', None) if not torch.is_grad_enabled() else None
        if cached is None:
            keys, values = self.project(owner)
        else:
            keys, values = cached
        values = values*self.valid[:, None]*self.enabled
        self._training_indices=(torch.nonzero(self.valid).flatten()
            if not self.native and torch.is_grad_enabled() and self.admission!='legacy' else None)
        # One shared receipt for the entire layer/time computation: its
        # derivative is the aggregate responsibility of this frozen workset.
        bias = self.preference.clone()
        memory = owner.memory
        if torch.is_grad_enabled() and memory._read_credit_active and memory.read_credit_enabled:
            from scripts.ib_local.navigation_read_credit import ReadParticipation
            bias.requires_grad_()
            memory._read_participation.append(ReadParticipation(
                bias, self.slots_id.clone(), self.versions.clone(), self.valid.clone()))
            memory._read_credit_entries += self.slots
        incoming = values[None, None].expand(batch, length, -1, -1)
        from scripts.ib_local.native_replay_batch import for_model
        panel = for_model(owner)
        if panel is not None:
            incoming = incoming*panel.valid[:, None, :, None]
        return incoming, keys, bias

    def exchange(self, layer, hidden, incoming, previous, keys, bias):
        indices=getattr(self,'_training_indices',None) if torch.is_grad_enabled() else None
        if indices is not None and len(indices)<self.slots:
            carried=previous.reshape(hidden.shape[0],self.slots,self.rank)
            if not len(indices):
                return hidden,carried[:,None].expand(-1,hidden.shape[1],-1,-1),{}
            output,active,diag=self._exchange(layer,hidden,incoming[:,:,indices],
                carried[:,indices],keys[indices],bias[indices],indices=indices)
            packed=carried[:,None].expand(-1,hidden.shape[1],-1,-1).clone()
            packed[:,:,indices]=active
            return output,packed,diag
        return self._exchange(layer,hidden,incoming,previous,keys,bias)

    def _exchange(self, layer, hidden, incoming, previous, keys, bias, *, indices=None):
        """A causal depth/time cell, before the ordinary language block.

        Affine recurrence coefficients depend on current language and the
        previous-depth, same-time field; never on a future token. Convex time
        updates bound the contextual field while preserving differentiability.
        """
        from scripts.ib_local.native_replay_batch import for_field
        panel = for_field(self)
        valid = self.valid[None, None] if panel is None else panel.valid[:, None]
        slots=self.slots if indices is None else len(indices)
        if indices is not None:valid=valid[...,indices]
        if (panel is None and hidden.is_cuda and not torch.is_grad_enabled() and
                getattr(self, '_decode_fused_exchange', False)):
            from scripts.ib_local.coev_decode_fused import exchange
            fused = exchange(self, layer, hidden, incoming, previous, keys, bias)
            if fused is not None:
                return fused
        r = self.rank
        h = layer.norm(hidden)
        q = F.linear(h, layer.q_proj.weight[:r])
        write = F.linear(h, layer.v_proj.weight[:r]).tanh()
        normed = self.memory_norm(incoming)
        shared_key = F.linear(normed, layer.k_proj.weight[:r, :r])
        score = (F.normalize(q, dim=-1)[:, :, None] * (
            keys[None, None]+F.normalize(shared_key, dim=-1))).sum(-1)/math.sqrt(r)
        score = score+bias[None, None]
        score = score.masked_fill(~valid, -torch.inf if self.admission != 'legacy' else -1e4)
        weights = torch.cat((score, self.null(q)), -1).softmax(-1)[..., :-1]
        weights = weights*valid*self.enabled
        # Shared FFN restricted to the bounded workspace subspace. It uses
        # the actual language matrices, rather than a private memory backbone.
        shared = 0.
        if layer.mlp is not None:
            n = min(2*r, layer.mlp['gate'].weight.shape[0])
            shared = F.linear(F.silu(F.linear(normed, layer.mlp['gate'].weight[:n, :r])) *
                F.linear(normed, layer.mlp['up'].weight[:n, :r]), layer.mlp['down'].weight[:r, :n])
        proposal = (incoming+shared+self.memory_ffn(normed)+
                    weights[..., None]*write[:, :, None]).tanh()
        query = q[:, :, None].expand_as(incoming)
        beta = diagonal_gain(self.memory_gate(torch.cat((query, normed), -1)))
        beta = beta*valid[..., None]*self.enabled
        workspace = causal_scan((1-beta).expand_as(proposal), beta*proposal,
                                previous.reshape(hidden.shape[0], slots, r))
        recalled = (weights[..., None]*workspace).sum(-2)
        delta = F.linear(recalled, layer.o_proj.weight[:, :r]) * self.read_gate(q).sigmoid()
        if getattr(self, '_decode_no_diagnostics', False) and not torch.is_grad_enabled():
            return hidden+delta, workspace, {}
        return hidden+delta, workspace, dict(
            workspace_write=beta.detach().mean(), workspace_read_mass=weights.detach().sum(-1).mean(),
            workspace_residual_rms=delta.detach().square().mean().sqrt())


@torch.no_grad()
def refresh_inputs(owner, field, memory):
    """Lower a bounded set of real contacts and conditional applications into one input."""
    from scripts.ib_local.preview_runtime import preview_scope
    from scripts.ib_local.experience_consolidation import bounded_preference, consolidates_reads

    query = memory.pending[-1:] if memory.pending_count else memory.source[:1]*0
    source = owner.encoder(query)
    with preview_scope(owner):
        pool = memory.read_encoded(source, owner.encoder, topk=field.candidate_limit)
    episodes = pool.slots[0]
    episodes = episodes[memory.occupied[episodes]]
    preference = bounded_preference(memory) if consolidates_reads(memory) else memory.read_credit_mean.tanh()
    ep_pref = preference[episodes]
    changes, law_ids, law_versions, law_pref = [], [], [], []
    archive = getattr(owner, '_causal_archive', None)
    if (archive is not None and memory.pending_count and len(episodes)
            and not getattr(owner, '_isolate_discovered_relations', False)):
        from scripts.ib_local.lifecore_change import get_lifecore_store, object_net_worth
        from scripts.ib_local.native_retention_feedback import law_preference
        from scripts.ib_local.relation_discovery import evaluate_single_law

        store = get_lifecore_store(archive)
        memory._lifecore_store_ref = store
        memory._lifecore_archive_ref = archive
        laws = [o for o in store.records.values() if o.obj_id.startswith('disc_rel:')
                and o.lifecycle.call_worth == 'callable' and o.lifecycle.residency == 'hot'
                and o.lifecycle.support_state in ('supported', 'scoped')]
        laws.sort(key=lambda o: (-object_net_worth(store, o.obj_id), o.obj_id))
        # Reapply a learned mechanism to the present, conditional on an action
        # drawn from a real comparable contact. No new observation is asserted.
        action = owner.encoder(memory.action[episodes[:1]])
        proposals = []
        for law in laws[:field.candidate_limit]:
            change = evaluate_single_law(owner, store, law, source, action)
            worth = law_preference(memory, law, fallback=math.tanh(object_net_worth(store, law.obj_id)))
            uid = store.ensure_uid(law.obj_id, preferred_uid=law.metadata.get('lifecore_uid'))
            proposals.append((change, uid, law.version, worth))
        if proposals:
            deltas = torch.cat([p[0] for p in proposals])
            applies = torch.isfinite(deltas).all(-1) & deltas.ne(0).any(-1)
            for proposal, valid in zip(proposals, applies.tolist(), strict=True):
                if valid:
                    change, uid, version, worth = proposal
                    changes.append(torch.cat((source, action, change)))
                    law_ids.append(-uid)
                    law_versions.append(version)
                    law_pref.append(worth)

    ids = torch.cat((episodes, episodes.new_tensor(law_ids)))
    versions = torch.cat((memory.read_credit_version[episodes], episodes.new_tensor(law_versions)))
    priors = torch.cat((ep_pref, ep_pref.new_tensor(law_pref)))
    # The same learned read geometry and preference select both realizations.
    # Relevance is measured before selection; residency is not evidence.
    anchors = torch.stack([getattr(memory, name)[episodes]
                           for name in ('source', 'action', 'successor', 'long_successor')])
    keys = owner.encoder(anchors[0])
    if changes:
        keys = torch.cat((keys, source.expand(len(changes), -1)))
    relevance = F.normalize(field.key(keys), dim=-1) @ F.normalize(field.key(source), dim=-1).T
    chosen = (relevance.flatten() / math.sqrt(field.rank) + priors).argsort(descending=True, stable=True)[:field.slots]
    n = len(chosen)
    selected, selected_versions = ids[chosen], versions[chosen]
    retained = ((selected[:, None] == field.slots_id) & (selected_versions[:, None] == field.versions)
                & field.valid).any(-1)
    episode_mask = selected >= 0
    field.slots_id.zero_(); field.versions.fill_(-1); field.valid.zero_(); field.preference.zero_()
    field.anchors.zero_(); field.applications.zero_()
    field.slots_id[:n].copy_(selected); field.versions[:n].copy_(selected_versions)
    field.valid[:n] = True
    field.preference[:n].copy_(priors[chosen])
    field.anchors[:, :n][:, episode_mask] = anchors[:, chosen[episode_mask]]
    if changes:
        applications = torch.stack(changes, dim=1)
        field.applications[:, :n][:, ~episode_mask] = applications[:, chosen[~episode_mask] - len(episodes)]
    return dict(valid=n, retained=int(retained.sum()), law_slots=int((~episode_mask).sum()),
                slots=field.slots_id.tolist(), versions=field.versions.tolist(),
                candidates=field.candidate_limit, capacity=field.slots, admission='native')


@torch.no_grad()
def refresh_workset(engine):
    """Select once at a real event boundary; never mutate facts during a draft.

    Stable (slot,version) identity transports recurrent interpretations. A
    recycled address cannot inherit the previous occupant's working state.
    """
    owner = engine.model
    field, memory = owner.body.coevolution, owner.memory
    if field.native:
        return refresh_inputs(owner, field, memory)
    if memory.pending_count:
        query = memory.pending[-1:]
    else:
        query = memory.source[:1]*0
    law_slot_specs = []
    if field.admission == 'legacy':
        read = memory.read(query, owner.encoder)
        slots = read.slots[0, :field.slots]
        valid = memory.occupied[slots]
        versions = memory.read_credit_version[slots]
    else:
        from scripts.ib_local.preview_runtime import preview_scope
        with preview_scope(owner):
            latent_query = owner.encoder(query)
            base = memory.read_encoded(latent_query, owner.encoder, topk=field.baseline_slots)
            pool = memory.read_encoded(latent_query, owner.encoder, topk=field.candidate_limit)
        baseline = base.slots[0]
        candidates = pool.slots[0]
        # Signed dose credit is estimated from actual predictive derivatives.
        # It is not an absolute utility certificate or a new policy reward.
        extra = candidates[(~torch.isin(candidates, baseline)) & memory.occupied[candidates] &
                           (memory.read_credit_count[candidates] > 0) &
                           (memory.read_credit_mean[candidates] > 0)]

        from scripts.ib_local.experience_consolidation import bounded_preference, consolidates_reads
        base_pref = bounded_preference(memory) if consolidates_reads(memory) else memory.read_credit_mean.tanh()

        # S03 finite-degree-of-freedom metabolism: inject hot D_exec laws into freed workspace slots
        archive = getattr(owner, '_causal_archive', None)
        from scripts.ib_local.revision_rules import Revision, revision_of, inherited_model_revision
        use_lifecore = (
            archive is not None
            and max(revision_of(engine), revision_of(owner), inherited_model_revision(owner)) >= Revision.GENERATIVE_DISCOVERY
        )
        if use_lifecore:
            from scripts.ib_local.lifecore_change import get_lifecore_store, object_net_worth
            from scripts.ib_local.native_retention_feedback import law_preference
            from scripts.ib_local.relation_discovery import _body_mother_prior, evaluate_single_law, predict_discovered

            store = get_lifecore_store(archive)
            active_laws = [
                o for rid, o in sorted(store.records.items())
                if rid.startswith('disc_rel:')
                and o.lifecycle.call_worth == 'callable'
                and o.lifecycle.support_state in ('supported', 'scoped')
                and o.lifecycle.residency == 'hot'
                and not (int(store.usage_stats.get(rid, {}).get('post_uses', 0)) >= 4 and object_net_worth(store, rid) < 0.0)
            ]
            active_laws.sort(key=lambda o: object_net_worth(store, o.obj_id), reverse=True)
            free_from_base = 0
            if active_laws and len(baseline) > 0:
                b_occ = memory.occupied[baseline]
                if bool(b_occ.any()):
                    sb = owner.encoder(memory.source[baseline])
                    ab = owner.encoder(memory.action[baseline])
                    yb = owner.encoder(memory.mother_next[baseline])
                    pb = _body_mother_prior(owner, sb, ab) if hasattr(owner, 'long_predictor') else torch.zeros_like(sb)
                    rb = yb - pb
                    db = predict_discovered(owner, archive, sb, ab)
                    eb = rb.square().sum(-1)
                    ea = (rb - db).square().sum(-1)
                    kappa_b = (1.0 - ea / (eb + 1e-6)).clamp(0.0, 1.0)
                    comp_mask = b_occ & (kappa_b >= 0.5) & (eb > 1e-6)
                    if bool(comp_mask.any()):
                        free_from_base = int(comp_mask.sum().item())
                        baseline = torch.cat((baseline[~comp_mask], baseline[comp_mask]))

            if active_laws and extra.numel() > 0:
                s_c = owner.encoder(memory.source[extra])
                a_c = owner.encoder(memory.action[extra])
                y_c = owner.encoder(memory.mother_next[extra])
                prior_c = _body_mother_prior(owner, s_c, a_c) if hasattr(owner, 'long_predictor') else torch.zeros_like(s_c)
                r_before = y_c - prior_c
                d_pred = predict_discovered(owner, archive, s_c, a_c)
                err_b = r_before.square().sum(-1)
                err_a = (r_before - d_pred).square().sum(-1)
                kappa_extra = (1.0 - err_a / (err_b + 1e-6)).clamp(0.0, 1.0)
                keep_extra = extra[kappa_extra < 0.5]
                extra = keep_extra if keep_extra.numel() > 0 else extra[:0]

            if active_laws:
                uncompressed_base = max(0, int(len(baseline)) - free_from_base)
                room = max(0, min(8, field.slots - uncompressed_base))
                selected_laws = active_laws[:room]
                memory._lifecore_store_ref = store
                memory._lifecore_archive_ref = archive
                if selected_laws and hasattr(owner.encoder, 'weight'):
                    ew = owner.encoder.weight
                    ew_ver = int(getattr(ew, '_version', 0))
                    pc = getattr(owner, '_lifecore_pinv_cache', None)
                    if pc is None or pc[0] != ew_ver or pc[1].device != ew.device or pc[1].dtype != ew.dtype:
                        w_cpu = ew.detach().to(device='cpu', dtype=torch.float64)
                        gram = w_cpu @ w_cpu.T + 1e-6 * torch.eye(w_cpu.shape[0], dtype=torch.float64)
                        pinv = (w_cpu.T @ torch.linalg.inv(gram)).to(device=ew.device, dtype=ew.dtype)
                        owner._lifecore_pinv_cache = (ew_ver, pinv)
                    else:
                        pinv = pc[1]
                    q_s0 = owner.encoder(memory.source[:1])
                    q_a0 = owner.encoder(memory.action[:1])
                    for law_obj in selected_laws:
                        uid = store.ensure_uid(law_obj.obj_id, preferred_uid=law_obj.metadata.get('lifecore_uid'))
                        slot_id = -int(uid)
                        # Canonical lifted 4-tuple anchors computed strictly for THIS individual law
                        d_lat = int(q_s0.shape[-1])
                        mu = law_obj.metadata.get('mu_in') or law_obj.closure.captured_env.get('mu_in')
                        last_use = store.usage_stats.get(law_obj.obj_id, {})
                        lg_sa = last_use.get('last_good_sa', law_obj.metadata.get('last_good_sa'))
                        if mu is not None and len(mu) >= d_lat:
                            z_s = q_s0.new_tensor(mu[:d_lat]).reshape(1, -1)
                        elif lg_sa is not None and len(lg_sa) >= d_lat:
                            z_s = q_s0.new_tensor(lg_sa[:d_lat]).reshape(1, -1)
                        else:
                            z_s = q_s0
                        if lg_sa is not None and len(lg_sa) >= 2 * d_lat:
                            z_a = q_a0.new_tensor(lg_sa[d_lat:2 * d_lat]).reshape(1, -1)
                        elif law_obj.metadata.get('action_probe_delta') is not None:
                            d_raw = law_obj.metadata['action_probe_delta']
                            if len(d_raw) == memory.action.shape[-1]:
                                z_a = z_s + owner.encoder(memory.action.new_tensor(d_raw).reshape(1, -1))
                            else:
                                z_a = q_a0
                        else:
                            z_a = q_a0
                        z_shift = evaluate_single_law(owner, store, law_obj, z_s, z_a)
                        z_y = z_s + z_shift
                        anc = torch.cat([z_s @ pinv.T, z_a @ pinv.T, z_y @ pinv.T, z_y @ pinv.T], dim=0)
                        pref_v = law_preference(
                            memory, law_obj, fallback=math.tanh(object_net_worth(store, law_obj.obj_id)),
                        )
                        law_slot_specs.append((slot_id, int(law_obj.version), anc, pref_v))

        ep_cap = field.slots - len(law_slot_specs)
        chosen = torch.cat((baseline[:ep_cap], extra[:max(0, ep_cap - len(baseline[:ep_cap]))]))
        active = memory.occupied[chosen]
        pad_len = max(0, ep_cap - len(chosen))
        ep_slots = torch.cat((chosen, chosen.new_zeros(pad_len)))
        ep_valid = torch.cat((active, active.new_zeros(pad_len)))
        ep_versions = memory.read_credit_version[ep_slots]
        ep_prefs = base_pref[ep_slots].clone()

        if law_slot_specs:
            l_ids = torch.tensor([x[0] for x in law_slot_specs], device=ep_slots.device, dtype=ep_slots.dtype)
            l_vers = torch.tensor([x[1] for x in law_slot_specs], device=ep_versions.device, dtype=ep_versions.dtype)
            l_val = torch.ones(len(law_slot_specs), device=ep_valid.device, dtype=ep_valid.dtype)
            l_prefs = torch.tensor([x[3] for x in law_slot_specs], device=ep_prefs.device, dtype=ep_prefs.dtype)
            slots = torch.cat((ep_slots, l_ids))
            versions = torch.cat((ep_versions, l_vers))
            valid = torch.cat((ep_valid, l_val))
            pref_final = torch.cat((ep_prefs, l_prefs))
        else:
            slots = ep_slots
            versions = ep_versions
            valid = ep_valid
            pref_final = ep_prefs

    same = ((slots[:, None] == field.slots_id[None]) &
            (versions[:, None] == field.versions[None]) & field.valid[None] & valid[:, None])
    # Stable identities, not similarity, are used for state transport.
    index = same.to(torch.int64).argmax(-1)
    retained = same.any(-1)
    physical = owner.base.layers[0].state_size
    old = engine.recurrent[..., physical:].reshape(
        len(owner.base.layers), engine.recurrent.shape[1], field.slots, field.rank)
    work = old[:, :, index]*retained[None, None, :, None]
    engine.recurrent = torch.cat((engine.recurrent[..., :physical], work.flatten(2)), -1)
    field.slots_id.copy_(slots); field.versions.copy_(versions); field.valid.copy_(valid)
    ep_count = len(ep_slots) if field.admission != 'legacy' else len(slots)
    for i, name in enumerate(('source', 'action', 'successor', 'long_successor')):
        buf_ep = getattr(memory, name)[slots[:ep_count].clamp_min(0)]
        field.anchors[i, :ep_count].copy_(buf_ep)
    if field.admission != 'legacy' and law_slot_specs:
        for idx_l, (_sid, _ver, anc, _pv) in enumerate(law_slot_specs):
            pos = ep_count + idx_l
            field.anchors[:, pos].copy_(anc)
        field.preference.copy_(pref_final)
    else:
        from scripts.ib_local.experience_consolidation import bounded_preference, consolidates_reads
        preference = bounded_preference(memory) if consolidates_reads(memory) else memory.read_credit_mean.tanh()
        field.preference.copy_(preference[slots.clamp_min(0)])
    return dict(valid=int(valid.sum()), retained=int(retained.sum()),
                slots=slots.cpu().tolist(), versions=versions.cpu().tolist(),
                law_slots=len(law_slot_specs),
                candidates=field.candidate_limit, capacity=field.slots, admission=field.admission)


def _step(self, parent_step, *args, **kwargs):
    receipt = refresh_workset(self)
    # The wrapper is installed once, above the existing complete engine.
    result = parent_step(self, *args, **kwargs)
    field = self.model.body.coevolution
    workspace = self.recurrent[..., self.model.base.layers[0].state_size:]
    result['past_present'] = dict(receipt, layers=len(self.model.base.layers), rank=field.rank,
        state_bytes=workspace.numel()*workspace.element_size(),
        workspace_rms=float(workspace.square().mean().sqrt()) if workspace.numel() else 0.0)
    return result


@torch.no_grad()
def adopt_native_state(engine, config):
    """Keep the physical GDN prefix of each carried state at a complete boundary."""
    from scripts.ib_local.preview_runtime import _scope

    field = engine.model.body.coevolution
    if field.native:
        return
    if (_scope.get() is not None or getattr(engine, '_rhythm_runtime', None) is not None
            or getattr(engine, '_reading_option_session', None) is not None
            or engine.model.memory._read_credit_active):
        raise ValueError('finish world execution before changing the state representation')
    layers, _, packed = engine.recurrent.shape
    physical = engine.model.base.layers[0].state_size
    if packed != physical + field.state_size:
        raise ValueError('expected a physical state with the separate working field')
    seen = {}

    def transport(value):
        key = id(value)
        if key in seen:
            return seen[key]
        result = value
        if torch.is_tensor(value) and value.ndim == 3 and value.shape[0] == layers and value.shape[-1] == packed:
            result = value[..., :physical].contiguous()
        elif type(value) is dict:
            result = {k: transport(v) for k, v in value.items()}
        elif type(value) in (list, tuple):
            result = type(value)(transport(v) for v in value)
        seen[key] = result
        return result

    for name, value in vars(engine).copy().items():
        if name not in ('model', 'optimizer', 'params', 'groups', 'decision', 'world', 'table'):
            setattr(engine, name, transport(value))
    field.use_native_state()
    refresh_workset(engine)
    rebuild_workspace_runtime(engine)
    config['past_present_coevolution'] = dict(config['past_present_coevolution'], realization='native',
        semantics='versioned contact evidence and applicable law changes condition the physical recurrence')
    return dict(old_state_width=packed, state_width=physical, layers=layers)


def configure_coevolution(engine, spec, *, initialize=True):
    if spec.get('schema') != 1 or spec.get('layers') != 'all':
        raise ValueError('unknown all-layer causal co-evolution contract')
    owner, body = engine.model, engine.model.body
    if hasattr(body, 'coevolution'):
        raise ValueError('co-evolution already attached')
    if not all(l.conv_kernel and l.state_size == owner.base.layers[0].state_size
               for l in owner.base.layers):
        raise ValueError('packed co-evolution requires homogeneous convolutional GDN states')
    old_parameters = list(engine.params)
    w = owner.encoder.weight
    with torch.random.fork_rng(devices=[w.device] if w.is_cuda else []):
        torch.manual_seed(spec.get('seed', 151132))
        field = PastPresentField(owner.memory.width, owner.encoder.out_features,
            spec['slots'], spec['rank']).to(device=w.device, dtype=w.dtype)
    field.candidate_limit = spec.get('candidate_limit', field.slots)
    field.baseline_slots = spec.get('baseline_slots', field.slots)
    field.admission = spec.get('admission', 'legacy')
    if spec.get('realization') == 'native':
        field.use_native_state()
    if not 1 <= field.baseline_slots <= field.slots <= field.candidate_limit <= owner.memory.capacity:
        raise ValueError('workspace baseline/capacity/candidate pool must fit actual memory')
    if field.admission not in ('legacy', 'positive_read_credit'):
        raise ValueError('unknown workspace admission')
    body.coevolution = field
    body._coev_owner = weakref.ref(owner)
    extra = list(field.parameters())
    engine.optimizer.add_param_group(dict(params=extra, lr=engine.optimizer.param_groups[0]['lr']))
    engine.params = list(owner.parameters())
    engine.groups = (*engine.groups, extra)
    if initialize:
        old_size = owner.base.layers[0].state_size
        old_shape = tuple(engine.recurrent.shape)
        def transport(v):
            if torch.is_tensor(v) and tuple(v.shape) == old_shape:
                return torch.cat((v, v.new_zeros(*v.shape[:-1], field.state_size)), -1)
            if isinstance(v, (tuple, list)) and len(v) == len(old_parameters) and all(
                    x is None or torch.is_tensor(x) for x in v):
                saved = {id(p): x for p, x in zip(old_parameters, v)}
                return type(v)(saved.get(id(p)) for p in engine.params)
            if isinstance(v, dict):
                return {k: transport(x) for k, x in v.items()}
            if isinstance(v, (tuple, list)):
                return type(v)(transport(x) for x in v)
            return v
        for name, value in list(vars(engine).items()):
            if name not in ('model', 'optimizer', 'params', 'groups', 'decision', 'world', 'table'):
                setattr(engine, name, transport(value))
        assert engine.recurrent.shape[-1] == old_size+field.state_size
    parent = type(engine)
    def step(self, *args, **kwargs):
        return _step(self, parent.step, *args, **kwargs)
    engine.__class__ = type('PastPresentEngine', (parent,), {'step': step})
    engine.past_present_schema = 1
    from scripts.ib_local.scoped_decision_graph import ScopedDecisionGraph
    engine.decision = ScopedDecisionGraph(owner, capture=w.is_cuda)
    from scripts.ib_local.navigation_body_growth import validate_pending_participation
    validate_pending_participation(engine)
    return dict(added_parameters=sum(p.numel() for p in extra),
                total_parameters=sum(p.numel() for p in owner.parameters()),
                layers=len(owner.base.layers), slots=field.slots, rank=field.rank,
                physical_state_preserved=True, old_optimizer_preserved=True,
                state_bytes=len(owner.base.layers)*field.state_size*w.element_size())


def validate_workspace_expansion(engine, spec):
    field = getattr(engine.model.body, 'coevolution', None)
    if field is None:
        raise ValueError('workspace expansion requires the original co-evolving field')
    slots, pool, baseline = (spec[k] for k in ('workspace_slots','workspace_candidates','workspace_baseline'))
    if any(isinstance(v,bool) or not isinstance(v,int) for v in (slots,pool,baseline)):
        raise ValueError('explicit integer workspace capacities required')
    if not 1 <= baseline <= slots <= pool <= engine.model.memory.capacity or slots < field.slots:
        raise ValueError('workspace resources must preserve old slots and fit actual memory')
    if spec.get('workspace_admission') != 'positive_read_credit':
        raise ValueError('expanded workspace requires existing signed read-use admission')
    if getattr(engine.model.memory,'_read_credit_active',False):
        raise ValueError('finish the current read-credit transaction before expanding')
    from scripts.ib_local.preview_runtime import _scope
    if (_scope.get() is not None or getattr(engine,'_rhythm_runtime',None) is not None or
            getattr(engine,'_reading_option_session',None) is not None):
        raise ValueError('workspace expansion requires a finished execution transaction')


@torch.no_grad()
def expand_workspace(engine, config, spec):
    """Expand state coordinates, preserving parameters, original cells and IDs."""
    validate_workspace_expansion(engine,spec)
    field=engine.model.body.coevolution
    old_slots, rank = field.slots, field.rank
    slots=spec['workspace_slots']
    old_shape=tuple(engine.recurrent.shape)
    extra=0 if field.native else (slots-old_slots)*rank
    memo={}
    def transport(value):
        if id(value) in memo:return memo[id(value)]
        result=value
        if torch.is_tensor(value) and tuple(value.shape)==old_shape and extra:
            result=torch.cat((value,value.new_zeros(*value.shape[:-1],extra)),-1)
        elif isinstance(value,dict):
            mapped={k:transport(v) for k,v in value.items()}
            if any(mapped[k] is not value[k] for k in value):result=mapped
        elif isinstance(value,(list,tuple)):
            mapped=[transport(v) for v in value]
            if any(a is not b for a,b in zip(mapped,value)):result=type(value)(mapped)
        memo[id(value)]=result
        return result
    for name,value in list(vars(engine).items()):
        if name not in ('model','optimizer','params','groups','decision','world','table'):
            setattr(engine,name,transport(value))
    buffers = ('anchors', 'slots_id', 'versions', 'valid', 'preference')
    if field.native:
        buffers += ('applications',)
    for name in buffers:
        old=getattr(field,name)
        shape=list(old.shape);axis=1 if name in ('anchors', 'applications') else 0;shape[axis]=slots
        new=old.new_full(shape,-1 if name=='versions' else 0)
        index=[slice(None)]*old.ndim;index[axis]=slice(0,old_slots)
        new[tuple(index)].copy_(old)
        field._buffers[name]=new
    field.slots=slots
    field.candidate_limit=spec['workspace_candidates']
    field.baseline_slots=spec['workspace_baseline']
    field.admission=spec['workspace_admission']
    field._decode_projection_cache=None
    config['past_present_coevolution']=dict(config['past_present_coevolution'],
        slots=slots,candidate_limit=field.candidate_limit,baseline_slots=field.baseline_slots,
        admission=field.admission)
    return dict(old_slots=old_slots,slots=slots,candidates=field.candidate_limit,
        baseline=field.baseline_slots,new_parameters=0,
        recurrent_extra_bytes=extra*engine.recurrent.shape[0]*engine.recurrent.shape[1]*engine.recurrent.element_size())


def rebuild_workspace_runtime(engine):
    """Keep the existing decoder execution policy when state width grows."""
    from scripts.ib_local.scoped_decision_graph import ScopedDecisionGraph
    old=engine.decision
    engine.decision=ScopedDecisionGraph(engine.model,capture=old.capture,
        optimize=getattr(old,'optimize',True),
        pack_inputs=getattr(old,'_input_host',None) is not None,
        capture_handover=hasattr(old,'_capture_handover_budget'),
        fused_step=bool(getattr(old,'step_bundles',())))
