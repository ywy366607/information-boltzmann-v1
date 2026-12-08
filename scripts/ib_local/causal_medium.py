"""The inherited language medium used for both actual and prospective reads."""
from __future__ import annotations

from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
import json
import math
import sqlite3
import weakref

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.ib_local.causal_archive import sha256
from scripts.ib_local.causal_tangent_revision import revise
from scripts.ib_local.compressed_checkpoint import checkpoint_stream
from scripts.ib_local.contact_episode_archive import CONTACT_ID_BASE
from scripts.ib_local.gated_deltanet import GatedDeltaNetLM
from scripts.ib_local.language_action import prefix_history, read_only_live_probs
from scripts.ib_local.native_replay_batch import interpretation_scope
from scripts.ib_local.past_present_coevolution import PastPresentField
from scripts.ib_local.retrieved_table_credit import RetrievedCreditTable
from scripts.ib_local.table_gdn import FLOOR, TableGDN


class CausalMedium(nn.Module):
    """One live GDN and its trained all-layer experience interpretation."""

    def __init__(self, config, *, slots, rank):
        super().__init__()
        spec = config["native_body"]
        base = GatedDeltaNetLM(**spec["backbone"])
        self.body = TableGDN(base, True, inject_layer=spec["byte_table_layer"])
        self.encoder = nn.Linear(base.d, spec["latent_dim"], bias=False)
        self.body.coevolution = PastPresentField(base.d, spec["latent_dim"], slots, rank)
        self.body.coevolution.admission = config["past_present_coevolution"].get("admission", "legacy")
        self.body._coev_owner = weakref.ref(self)
        self.memory = SimpleNamespace(_read_credit_active=False, read_credit_enabled=False)
        self.contacts = None

    @classmethod
    def inherit(cls, checkpoint, digest, *, device, spool, table_storage=None):
        path = Path(checkpoint)
        if sha256(path) != digest:
            raise ValueError("checkpoint identity does not match the agreed source")
        with checkpoint_stream(path, spool_directory=spool) as stream:
            saved = torch.load(stream, map_location="cpu", weights_only=False)
        config = saved["config"]
        coevolution = config["past_present_coevolution"]
        if coevolution["layers"] != "all" or coevolution.get("realization") == "native":
            raise ValueError("source must carry the trained all-layer recurrent workspace")
        model = cls(config, slots=coevolution["slots"], rank=coevolution["rank"])
        inherited = {name: saved["model"][name] for name in model.state_dict()}
        model.load_state_dict(inherited, strict=True)
        # This medium optimizes the recurrent state. Freezing parameters keeps
        # the actual state derivative while omitting the weight-update graph.
        model.to(device).eval().requires_grad_(False)
        state = saved["engine"]["recurrent"]
        if state.shape != model.body.initial_state(1).shape:
            raise ValueError("source recurrent coordinates do not match the inherited medium")
        model.state = state.detach().to(device)
        model.pending = int(saved["engine"]["pending"])
        model.cycle = int(saved["cycle"])
        model.table = RetrievedCreditTable.from_state_dict(
            saved["table"], take_ownership=True, storage_directory=table_storage)
        manifest = config["causal_archive"]
        model.archive = Path(manifest["snapshot"]).resolve()
        if sha256(model.archive) != manifest["sha256"]:
            raise ValueError("episode archive identity does not match the checkpoint")
        model._adopt_archive_identities()
        return model

    @torch.no_grad()
    def _adopt_archive_identities(self):
        field = self.body.coevolution
        with closing(sqlite3.connect(self.archive.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            hot = json.loads(db.execute("SELECT value FROM meta WHERE key='hot'").fetchone()[0])
        for position, (slot, version) in enumerate(zip(field.slots_id.tolist(), field.versions.tolist())):
            if not field.valid[position].item():
                continue
            witness = hot.get(str(slot))
            if witness is None or witness["signature"][1] != version:
                raise ValueError("inherited workset does not identify a unique archived episode")
            field.slots_id[position] = int(witness["id"])

    def _evaluate(self, raw, state, probabilities, **options):
        ids = torch.from_numpy(raw.astype(np.int64)).to(state.device)[None]
        logp = torch.from_numpy(np.log(np.maximum(probabilities, FLOOR))).to(state.device)[None]
        return self.body.predict(ids.expand(state.shape[1], -1), state,
                                 logp.expand(state.shape[1], -1, -1), **options)

    def preview(self, payload, state=None, *, history=None, **options):
        """Run a bounded private read without advancing the table or body."""
        if not 0 < len(payload) <= 512:
            raise ValueError("preview requires a nonempty bounded block")
        raw = np.frombuffer(payload, np.uint8)
        probabilities = read_only_live_probs(self.table, raw, advance_history=False, history=history)
        return self._evaluate(raw, self.state if state is None else state, probabilities, **options)

    @torch.no_grad()
    def neutral_span(self, payload):
        """Re-read real bytes in the current medium with no candidate supplied."""
        field = self.body.coevolution
        if not payload:
            raise ValueError("cannot encode an empty evidence span")
        state, history = self.body.initial_state(1), 0
        accumulated = state.new_zeros(self.body.base.d)
        with interpretation_scope(self, torch.zeros_like(field.valid[None])):
            for offset in range(0, len(payload), 512):
                block = payload[offset:offset + 512]
                _, state, out = self.preview(block, state, decode=False,
                                             span_summary=True, history=history)
                accumulated += out["span_sum"][0]
                history = prefix_history(history, block)
        return accumulated / len(payload)

    def future_span(self, condition, horizons, *, state, history):
        """Read several future horizons through the same native forward.

        A private query supplies only the log byte distance. It does not
        provide future bytes, advance the live state, or teach the fast table.
        """
        if not condition or not 1 <= len(horizons) <= 8 or min(horizons) < 1:
            raise ValueError("future prediction requires a condition and bounded positive horizons")
        logits, carry, _ = self.preview(condition, state, history=history)
        embedding = self.body.base.source.embedding.weight
        prior = logits[0, -1].softmax(dim=-1) @ embedding
        frequency = torch.exp(-math.log(10_000) * torch.arange(
            0, prior.numel(), 2, device=prior.device, dtype=prior.dtype) / prior.numel())
        distance = prior.new_tensor(horizons).log2()
        phase = distance[:, None] * frequency
        clock = torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1)[:, :prior.numel()]
        query = prior[None] + embedding.detach().square().mean().sqrt() * clock
        ids = torch.zeros((len(horizons), 1), dtype=torch.long, device=prior.device)
        # Virtual input carries no lexical evidence. A constant table row
        # contributes zero through the centered TableGDN integration.
        table = query.new_zeros((len(horizons), 1, self.body.base.vocab_size))
        _, _, out = self.body.predict(ids, carry.expand(-1, len(horizons), -1), table,
                                      embeddings=query[:, None], decode=False, endpoint=True)
        return self.encoder(out["endpoint"][:, 0])

    @torch.no_grad()
    def recall_contact(self, context):
        """One condition-matched reactivation from a fixed recent candidate window."""
        if self.contacts is None:
            return None
        recent = self.contacts.recent(4)
        if not recent:
            return None
        field = self.body.coevolution
        sources = self.encoder(field.anchors[0, field.valid])
        center = sources.mean(0) if sources.numel() else 0.
        query = F.normalize(self.encoder(self.neutral_span(context)) - center, dim=-1)
        ranked = []
        for identity in recent:
            episode = self.contacts.get(identity)
            if episode is not None:
                key = F.normalize(self.encoder(self.neutral_span(episode.context)) - center, dim=-1)
                ranked.append((float(key @ query), identity))
        if not ranked:
            return None
        similarity, identity = max(ranked)
        if similarity <= 0. or not self.reactivate([identity]):
            return None
        return dict(id=identity, similarity=similarity)

    @torch.no_grad()
    def observe(self, payload, *, comparison=None):
        """Commit actual bytes after assigning their prequential fast-table reads."""
        if not 0 < len(payload) <= 512:
            raise ValueError("observation requires a nonempty bounded block")
        raw = np.frombuffer(bytes([self.pending]) + payload, np.uint8)
        _, probabilities, _ = self.table.run_credit(raw, max_window=len(payload))
        logits, self.state, diagnostics = self._evaluate(raw[:-1], self.state, probabilities)
        if comparison is not None:
            _, diagnostics["comparison_state"], _ = self._evaluate(raw[:-1], comparison, probabilities)
        self.pending = int(raw[-1])
        return logits, diagnostics

    @torch.no_grad()
    def issued_expression(self, payload):
        """An actual output enters the live recurrence without teaching the table."""
        if not 0 < len(payload) <= 512:
            raise ValueError("issued expression requires a nonempty bounded block")
        raw = np.frombuffer(bytes([self.pending]) + payload, np.uint8)
        probabilities = read_only_live_probs(self.table, raw[:-1])
        _, self.state, _ = self._evaluate(raw[:-1], self.state, probabilities)
        self.pending = int(raw[-1])

    def _continuation_loss(self, context, received, state):
        if not context or not received:
            raise ValueError("a prediction needs its actual context and evidence")
        logits, _, _ = self.preview(context + received[:-1], state)
        targets = torch.tensor(list(received), device=state.device)
        return F.cross_entropy(logits[0, len(context) - 1:], targets)

    @torch.enable_grad()
    def revise_received(self, context, received, protected, *, radius,
                        diagnostic_scale, noise_floor, fit_tolerance, drift_budget):
        def likelihood(state):
            return self._continuation_loss(context, received, state)

        return self.revise_likelihood(likelihood, protected, radius=radius,
                                       diagnostic_scale=diagnostic_scale, noise_floor=noise_floor,
                                       fit_tolerance=fit_tolerance, drift_budget=drift_budget)

    @torch.enable_grad()
    def revise_likelihood(self, likelihood, protected, *, radius,
                          diagnostic_scale, noise_floor, fit_tolerance, drift_budget, steps=2):
        """Relinearize inside the common tangent and validate every nonlinear write.

        Both protection and evidence are measured on actual continuations. A
        trial step is written only if it passes those reads in the nonlinear
        medium as well. This method leaves the lexical table and event cursor alone.
        """
        if (len(protected) > 8 or drift_budget < 0. or noise_floor < 0.
                or radius <= 0. or diagnostic_scale <= 1. or not 1 <= steps <= 4):
            raise ValueError("invalid protected read or noise budget")
        initial = self.state.detach().requires_grad_(True)
        normals, original = [], []
        for prefix, target in protected:
            score = self._continuation_loss(prefix, target, initial)
            normals.append(torch.autograd.grad(score, initial)[0].flatten())
            original.append(score.detach())
        basis = torch.stack(normals) if normals else initial.new_empty(0, initial.numel())
        candidate = initial.detach()
        final = before = None
        accepted_steps = 0
        drift = 0.
        for index in range(steps):
            state = candidate.detach().requires_grad_(True)
            nll = likelihood(state)
            derivative = torch.autograd.grad(nll, state)[0].flatten()
            residual = (nll.detach() - noise_floor).clamp_min(0).sqrt()
            divisor = 2 * residual.clamp_min(torch.finfo(nll.dtype).eps)
            local = revise(residual.reshape(1), (derivative / divisor)[None], basis,
                           radius=radius / steps, diagnostic_scale=diagnostic_scale * steps,
                           fit_tolerance=fit_tolerance)
            if index == 0:
                # Diagnose over the full enlarged radius at the original state.
                report, before = local, float(nll.detach())
                final = before
            with torch.no_grad():
                delta = local.step.reshape_as(candidate)
                for gain in (1., .5, .25):
                    trial = candidate + gain * delta
                    trial_loss = float(likelihood(trial))
                    if not trial_loss < final:
                        continue
                    trial_drift = max((float((self._continuation_loss(prefix, target, trial) - score).abs())
                                       for (prefix, target), score in zip(protected, original, strict=True)),
                                      default=0.)
                    if trial_drift <= drift_budget:
                        final, drift, candidate = trial_loss, trial_drift, trial
                        accepted_steps += 1
                        break
                else:
                    break
        if accepted_steps:
            self.state = candidate
        return report, dict(before=before, trial=final, protected_drift=drift,
                            accepted=bool(accepted_steps), accepted_steps=accepted_steps)

    @torch.no_grad()
    def reactivate(self, identities):
        """Rebind selected cold experiences to field coordinates, at most eight at a time."""
        field = self.body.coevolution
        if len(identities) > min(8, field.slots) or len(set(identities)) != len(identities):
            raise ValueError("workset replacement requires distinct, bounded episode identities")
        if not identities:
            return
        known = {}
        inherited = [identity for identity in identities if identity < CONTACT_ID_BASE]
        if inherited:
            known.update(self._inherited_anchors(inherited))
        for identity in identities:
            if identity < CONTACT_ID_BASE:
                continue
            episode = self.contacts.get(identity) if self.contacts is not None else None
            if episode is None:
                return False
            resident = (field.slots_id == identity) & field.valid
            if resident.any():
                known[identity] = (field.anchors[:, resident][:, 0], 1)
                continue
            source = self.neutral_span(episode.context)
            action = self.neutral_span(b"To " + episode.port.encode("utf-8") + b": " + episode.expression)
            actual = self.neutral_span(episode.receipt)
            known[identity] = (torch.stack((source, action, actual, actual)), 1)
        anchors, versions = zip(*(known[identity] for identity in identities), strict=True)
        n = len(identities)
        device = self.state.device
        ids = torch.tensor(identities, device=device)
        version = torch.tensor(versions, device=device)
        existing = (ids[:, None] == field.slots_id) & (version[:, None] == field.versions) & field.valid
        retained = existing.any(-1)
        available = ~existing.any(0)
        occupied = torch.where(field.valid & available)[0]
        lowest_preference = field.preference[occupied].argsort(stable=True)
        vacancies = torch.cat((torch.where(~field.valid & available)[0],
                               occupied[lowest_preference]))
        positions = existing.long().argmax(-1)
        positions[~retained] = vacancies[:n - int(retained.sum())]
        work = self.state[..., -field.state_size:].unflatten(-1, (field.slots, field.rank))
        field.anchors[:, positions] = torch.stack(anchors, dim=1)
        field.slots_id[positions] = ids
        field.versions[positions] = version
        field.valid[positions] = True
        replaced = positions[~retained]
        field.preference[replaced] = 0.
        field._decode_projection_cache = None
        if replaced.numel():
            _, values = field.project(self)
            work[..., replaced, :] = values[replaced]
        return True

    def _inherited_anchors(self, identities):
        known = {}
        with closing(sqlite3.connect(self.archive.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            schema = json.loads(db.execute("SELECT value FROM meta WHERE key='schema'").fetchone()[0])
            columns = {}
            offset = 0
            for name, spec in sorted(schema.items()):
                dtype = np.dtype(spec["dtype"])
                count = int(np.prod(spec["shape"]))
                columns[name] = (dtype, count, offset)
                offset += dtype.itemsize * count
            for identity in identities:
                row = db.execute("SELECT payload FROM episodes WHERE id=?", (identity,)).fetchone()
                if row is None or len(row[0]) != offset:
                    raise ValueError(f"episode {identity} is outside the inherited archive")
                payload = row[0]
                decoded = [np.frombuffer(payload, dtype, count, position)
                           for dtype, count, position in
                            (columns[name] for name in ("source", "action", "successor", "long_successor"))]
                dtype, count, position = columns["read_credit_version"]
                version = int(np.frombuffer(payload, dtype, count, position)[0])
                known[identity] = (self.state.new_tensor(np.stack(decoded)), version)
        return known
