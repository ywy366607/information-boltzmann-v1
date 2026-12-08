"""Contact and delayed assimilation through the inherited continuous medium."""
from __future__ import annotations

import json
from uuid import uuid4

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from scripts.ib_local.contact_episode_archive import CONTACT_PIN_BYTES, MAX_RECEIPT_BYTES, ContactEpisode
from scripts.ib_local.event_world_ledger import (
    ActionRecord, EventReference, _sha256_bytes, truncate_utf8_safe,
    verify_external_reply_receipt,
)
from scripts.ib_local.language_action import prefix_history
from scripts.ib_local.native_replay_batch import interpretation_scope


MODAL_BLOCK_BYTES = 64


def utf8_choices(prefix: bytes, remaining: int) -> list[int]:
    """Allow only bytes that can finish a valid UTF-8 utterance within budget."""
    try:
        prefix.decode("utf-8")
    except UnicodeDecodeError as error:
        if error.reason != "unexpected end of data":
            raise
        tail = prefix[error.start:]
        first = tail[0]
        width = 2 if first < 0xE0 else 3 if first < 0xF0 else 4
        if remaining < width - len(tail):
            raise ValueError("incomplete UTF-8 exceeds speech budget")
        exceptional = {0xE0: (0xA0, 0xC0), 0xED: (0x80, 0xA0),
                       0xF0: (0x90, 0xC0), 0xF4: (0x80, 0x90)}
        limits = exceptional.get(first, (0x80, 0xC0)) if len(tail) == 1 else (0x80, 0xC0)
        return list(range(*limits))
    legal = list(range(32 if prefix else 33, 127))
    for width, start, end in ((2, 0xC2, 0xE0), (3, 0xE0, 0xF0), (4, 0xF0, 0xF5)):
        if remaining >= width:
            legal.extend(range(start, end))
    if prefix:
        legal.append(10)
    return legal


def information(log_profiles, log_prior):
    """Mutual information of the represented alternatives and outcome codes."""
    joint = log_profiles + log_prior[:, None]
    mixture = joint.logsumexp(dim=0)
    return (joint.exp() * (log_profiles - mixture)).sum().clamp_min(0.)


def receipt_log_scores(log_profiles, log_prior, targets):
    """Predictive log scores: marginalize hypotheses before scoring evidence."""
    mixture = (log_profiles + log_prior[:, None]).logsumexp(dim=-2)
    return mixture @ targets.mT


def matched_receipt_loss(scores):
    """Relative calibration on two observed interventions at the same context."""
    diagonal = scores.diagonal().mean()
    swapped = scores.flip(-1).diagonal().mean()
    return -diagonal + F.softplus(swapped - diagonal)


class CausalContactLife:
    """Open commitments live in the membrane; cognition lives in the medium."""

    def __init__(self, medium, world):
        self.medium, self.world = medium, world
        self.open_direction = medium.state.new_zeros(medium.encoder.out_features)
        self.last_recall = None

    def _positions(self, identities):
        current = dict((identity, i) for i, identity in enumerate(
            self.medium.body.coevolution.slots_id.tolist()))
        return [current[key] for key in identities]

    @torch.no_grad()
    def _alternatives(self, context):
        body = self.medium
        field = body.body.coevolution
        candidates = field.valid.nonzero().flatten()
        if len(candidates) < 2:
            return None
        centers = body.encoder(field.anchors[:, candidates]).mean(dim=1)
        _, _, out = body.preview(context, decode=False, span_summary=True)
        source = F.normalize(body.encoder(out["span_sum"][0] / len(context)) - centers[0], dim=-1)
        sources = F.normalize(body.encoder(field.anchors[0]) - centers[0], dim=-1)
        scores = sources @ source + field.preference
        ranked = candidates[scores[candidates].argsort(descending=True, stable=True)]
        positions = ranked[:2]
        codes = F.normalize(body.encoder(field.anchors[2, positions]) - centers[2], dim=-1)
        if torch.linalg.vector_norm(codes[0] - codes[1]) < 1e-4:
            return None
        identities = field.slots_id[positions].tolist()
        return identities, codes, scores[positions].log_softmax(dim=0), centers

    def _modal_forward(self, payload, start, positions, *, history=None, **options):
        field = self.medium.body.coevolution
        mask = field.valid.expand(2, -1).clone()
        mask[0, positions[1]] = False
        mask[1, positions[0]] = False
        state = start.expand(-1, 2, -1)
        history = self.medium.table.history if history is None else history
        span_sum = None

        def read(carry, block, lexical):
            with interpretation_scope(self.medium, mask):
                return self.medium.preview(block, carry, history=lexical, **options)

        for offset in range(0, len(payload), MODAL_BLOCK_BYTES):
            block = payload[offset:offset + MODAL_BLOCK_BYTES]
            if torch.is_grad_enabled() and state.requires_grad and len(payload) > MODAL_BLOCK_BYTES:
                logits, state, diagnostics = checkpoint(read, state, block, history,
                                                        use_reentrant=False)
            else:
                logits, state, diagnostics = read(state, block, history)
            if options.get("span_summary"):
                part = diagnostics["span_sum"]
                span_sum = part if span_sum is None else span_sum + part
            history = prefix_history(history, block)
        if span_sum is not None:
            diagnostics["span_sum"] = span_sum
        return logits, state, diagnostics

    def _profile(self, payload, start, positions, codes, *, history=None, embeddings=None,
                 centers=None, prefix_sum=None, prefix_count=0):
        """Read the same modal trajectory for generation, forecasting and repair."""
        field = self.medium.body.coevolution
        _, _, out = self._modal_forward(payload, start, positions, decode=False,
                                        span_summary=centers is not None, endpoint=centers is None,
                                        history=history, embeddings=embeddings)
        if centers is None:
            features = self.medium.encoder(out["endpoint"][:, 0])
            condition_center = 0.
        else:
            total = out["span_sum"]
            if prefix_sum is not None:
                total = total + prefix_sum
            condition_center = centers[:2].mean(dim=0)
            features = self.medium.encoder(total / (prefix_count + len(payload))) - condition_center
        features = F.normalize(features + self.open_direction, dim=-1)
        # An actual archived outcome supplies a continuation of the same
        # predictive space. Its dose depends on the fit of the current action
        # encoding to that episode's context and action, not on its identity.
        antecedents = F.normalize(self.medium.encoder(field.anchors[:2, positions].mean(0))
                                  - condition_center, dim=-1)
        dose = (features * antecedents).sum(-1, keepdim=True).clamp_min(0.).square()
        features = F.normalize(features.lerp(codes, dose), dim=-1)
        logits = 4. * (features @ codes.mT)
        return F.pad(logits, (0, 1)).log_softmax(dim=-1)

    @torch.no_grad()
    def _reply_code(self, payload, codes, centers):
        """Encode real evidence without conditioning it on the winning prediction."""
        if centers is None:  # Outstanding commitments issued with endpoint geometry.
            ids = torch.tensor(list(truncate_utf8_safe(payload, 512)), device=codes.device)[None]
            _, _, info = self.medium.body.base.predict_logits(ids, endpoint=True)
            feature = self.medium.encoder(info["endpoint"][0])
        else:
            feature = self.medium.encoder(self.medium.neutral_span(payload)) - centers[2]
        unit = F.normalize(feature, dim=-1)
        return F.pad(4. * (codes @ unit), (0, 1)).softmax(dim=-1)

    @torch.no_grad()
    def _speech_input(self, prompt, initial, positions, log_prior, *, history):
        logits, state, out = self._modal_forward(prompt, initial, positions, history=history,
                                                 span_summary=True)
        logp = (logits[:, -1].log_softmax(-1) + log_prior[:, None]).logsumexp(dim=0)
        return logp, state, out["span_sum"]

    @torch.enable_grad()
    def _tilt(self, logits, start, legal, positions, codes, log_prior, temperature, **prefix):
        embedding = self.medium.body.base.source.embedding.weight.detach()
        prior = logits[legal].softmax(dim=0)
        origin = (prior @ embedding[legal]).reshape(1, 1, -1).requires_grad_()
        profile = self._profile(b" ", start, positions, codes,
                                embeddings=origin.expand(2, -1, -1), **prefix)
        potential = information(profile, log_prior)
        derivative, = torch.autograd.grad(potential, origin)
        linear = ((embedding[legal] - origin.detach().flatten()) @ derivative.flatten()).detach()
        weights = logits[legal] + linear / temperature
        best = weights.topk(2).indices
        if weights[best[0]] - weights[best[1]] < 0.5:
            with torch.no_grad():
                for index in best.tolist():
                    candidate = bytes([int(legal[index])])
                    exact = information(self._profile(candidate, start, positions, codes,
                                                      **prefix), log_prior)
                    weights[index] = logits[legal[index]] + (exact - potential.detach()) / temperature
        return weights

    @torch.no_grad()
    def decide(self, endpoints, context, *, generator, available_bytes=16,
               contact_cost=0.001, temperature=0.02, reference=None, recall=True,
               matched_context=None):
        """Choose a port, then generate at that port with a one-step value pullback."""
        if (not 1 <= available_bytes <= 64 or not temperature > 0 or contact_cost < 0
                or not context or len(context) > 160 or reference and not isinstance(reference, EventReference)):
            raise ValueError("invalid contact budget or reference")
        if reference is not None:
            self.world.validate_reference(reference, "mengli", self.world.clocks.world_time)
        self.last_recall = self.medium.recall_contact(context) if recall else None
        alternatives = self._alternatives(context)
        if alternatives is None:
            return None, {}
        identities, codes, log_prior, centers = alternatives
        if self.last_recall is not None:
            self.last_recall["selected_as_mode"] = self.last_recall["id"] in identities
        positions = self._positions(identities)
        start = self.medium.state
        history = self.medium.table.history
        costs, port_roots = {}, {}
        for port in endpoints:
            if port not in self.world.objects or self.world.objects[port].presence != "present":
                raise ValueError("a contact port must be present in the membrane")
            cue = bytes([self.medium.pending]) + context + b"\nTo " + port.encode("utf-8") + b": "
            quote = (truncate_utf8_safe(reference.content_bytes(), 160)
                     if reference is not None else b"")
            # Port and expression share a potential over feasible completions.
            prior, empty, span_sum = self._speech_input(cue, start, positions, log_prior, history=history)
            lexical_prefix = prefix_history(history, cue)
            legal = torch.tensor(utf8_choices(b"", available_bytes), device=start.device)
            p0 = prior[legal].softmax(dim=0)
            # Two high-mass byte continuations and remaining mass at the local value.
            best = p0.topk(2).indices
            masses = torch.cat((p0[best], (1. - p0[best].sum()).clamp_min(0.).reshape(1)))
            preferred = [bytes([int(legal[j])]) for j in best]
            estimates = [information(self._profile(byte, empty, positions, codes,
                                                   history=lexical_prefix, centers=centers,
                                                   prefix_sum=span_sum, prefix_count=len(cue)), log_prior)
                         for byte in preferred + [b" "]]
            root = temperature * (masses.log() + torch.stack(estimates) / temperature).logsumexp(0)
            if quote:
                quoted_utility = information(self._profile(cue + quote, start, positions, codes,
                                                           centers=centers), log_prior)
                root = temperature * (torch.stack((root, quoted_utility)) / temperature).logsumexp(0)
                root -= temperature * torch.log(root.new_tensor(2.))
            costs[port] = float(root) - contact_cost
            port_roots[port] = cue, quote
        if not costs:
            return None, costs
        port = max(costs, key=costs.get)
        if costs[port] <= 0.:
            return None, costs
        cue, quote = port_roots[port]
        logits, carry, span_sum = self._speech_input(cue, start, positions, log_prior, history=history)
        lexical_prefix = prefix_history(history, cue)
        expression = bytearray()
        for index in range(available_bytes):
            legal = torch.tensor(utf8_choices(expression, available_bytes - index), device=start.device)
            weights = self._tilt(logits, carry, legal, positions, codes, log_prior, temperature,
                                 history=lexical_prefix, centers=centers, prefix_sum=span_sum,
                                 prefix_count=len(cue) + index)
            choice = int(legal[torch.multinomial(weights.softmax(0), 1, generator=generator)])
            if choice == 10:
                break
            expression.append(choice)
            byte = bytes([choice])
            logits, carry, part = self._speech_input(byte, carry, positions, log_prior,
                                                    history=lexical_prefix)
            span_sum += part
            lexical_prefix = prefix_history(lexical_prefix, byte)
        expression = bytes(expression)
        used_reference = ()
        profile = self._profile(cue + expression, start, positions, codes, centers=centers)
        if quote:
            quoted = self._profile(cue + quote, start, positions, codes, centers=centers)
            if information(quoted, log_prior) > information(profile, log_prior):
                expression, profile, used_reference = quote, quoted, (reference,)
        if float(information(profile, log_prior)) <= contact_cost:
            return None, costs
        identity = "action:" + uuid4().hex
        preview = dict(context_hex=cue.hex(), episode_context_hex=context.hex(),
                       identities=identities, codes=codes.tolist(),
                       log_prior=log_prior.tolist(), log_profiles=profile.tolist(),
                       source=port, issued_at=self.medium.table.events, cost=contact_cost,
                       lexical_history=history, centers=centers.tolist(),
                       protected=self._read_protection(context))
        if matched_context is not None:
            preview["matched_context"] = matched_context
        context_events = (reference.event_id,) if reference is not None else ()
        action = ActionRecord(identity, identity, "mengli", identity, context_events, None, 0,
                              "speak", (port,), "directed_private", expression,
                              _sha256_bytes(expression), 1, self.world.clocks.world_time,
                              references=used_reference, contact_preview=preview)
        return action, costs

    def _read_protection(self, context):
        # Protect an unrelated, actually read continuation when available.
        for event_id in reversed(self.world.event_order):
            event = self.world.events[event_id]
            length = self.world.cursors.get(("mengli", event_id), 0)
            passage = truncate_utf8_safe(event.payload_bytes[:length], 80)
            if len(passage) >= 12 and passage not in context and context not in passage:
                cut = len(passage) // 2
                return [[passage[:cut].hex(), passage[cut:].hex()]]
        if len(context) < 12:
            return []
        cut = len(context) // 2
        return [[context[:cut].hex(), context[cut:].hex()]]

    def dispatch(self, action):
        """Commit the selected expression and recipient together at the boundary."""
        port, = action.intended_recipients
        if action.contact_preview is None or action.contact_preview["source"] != port:
            raise ValueError("the generated contact must retain its forecast port")
        if self.medium.contacts is not None and action.idempotency_key not in self.world.action_by_key:
            self.medium.contacts.pin(action.contact_preview["identities"],
                                     action.contact_preview["issued_at"] + CONTACT_PIN_BYTES)
        record, duplicate = self.world.record_action(action)
        if not duplicate:
            self.medium.issued_expression(b"\n" + action.payload_bytes + b"\n")
        return record

    def consume(self, event_id, limit=128, *, learn=True, comparison=None, defer_revision=False):
        """Feed only actual reachable bytes; delayed revisions use the issued anchor."""
        world = self.world
        event = world.events[event_id]
        decision, = event.reply_to_action_ids or (None,)
        action = world.actions[decision] if decision is not None else None
        if action is not None and (action.contact_preview is None
                                   or (event.producer_id,) != action.intended_recipients):
            raise ValueError("receipt does not belong to this commitment")
        _, _, read = world.consume_span("mengli", event_id, limit)
        report = None
        learner = "causal_contact"
        if action is not None and verify_external_reply_receipt(
            world, event_id=event_id, action_id=action.action_id,
            expected_recipients=action.intended_recipients, learner_id=learner,
        )[0]:
            received = truncate_utf8_safe(event.payload_bytes, MAX_RECEIPT_BYTES)
            report = self._settle(action, received, learn=learn and not defer_revision,
                                  comparison=comparison)
            episode_context = action.contact_preview.get("episode_context_hex")
            archive = getattr(self.medium, "contacts", None)
            if learn and archive is not None and episode_context is not None:
                episode = ContactEpisode(action.action_id, event_id, event.producer_id,
                                         bytes.fromhex(episode_context), action.payload_bytes, received)
                report["archived_episode"] = archive.remember(episode, now=self.medium.table.events)
                report["archived_receipt_bytes"] = len(received) if report["archived_episode"] else 0
            world.apply_credit_once(event_id, action.action_id, learner, 1)
        if read is None:
            return report
        raw = event.payload_bytes[read.payload_start:read.payload_end]
        for offset in range(0, len(raw), 512):
            start = comparison.get("state") if comparison is not None else None
            _, diagnostics = self.medium.observe(raw[offset:offset + 512], comparison=start)
            if start is not None:
                comparison["state"] = diagnostics["comparison_state"]
        if comparison is not None and "direction" in comparison:
            comparison["direction"] *= 0.95
        self.open_direction.mul_(0.95)
        return report

    def _settle(self, action, raw, *, learn, comparison):
        saved = action.contact_preview
        medium = self.medium
        like = medium.state
        codes = like.new_tensor(saved["codes"])
        log_prior = like.new_tensor(saved["log_prior"])
        issued = like.new_tensor(saved["log_profiles"])
        centers = like.new_tensor(saved["centers"]) if "centers" in saved else None
        target = self._reply_code(raw, codes, centers)
        issued_scores = (issued * target).sum(dim=-1) + log_prior
        frozen_error = -receipt_log_scores(issued, log_prior, target[None]).squeeze()
        responsibility = issued_scores.softmax(dim=0)
        report = dict(action=action.action_id, source=saved["source"],
                      byte_gap=medium.table.events - saved["issued_at"],
                      issued_error=float(frozen_error), responsibility=responsibility.tolist())
        context = bytes.fromhex(saved["context_hex"]) + action.payload_bytes
        identities = saved["identities"]
        # Re-open the original evidence in the current body, with the immutable
        # forecast retained separately for prequential calibration.
        if not medium.reactivate(identities):
            if comparison is not None:
                comparison.update(state=medium.state.clone(), direction=self.open_direction.clone())
            report["anchor_expired"] = True
            return report
        if comparison is not None:
            comparison.update(state=medium.state.clone(), direction=self.open_direction.clone())
        positions = self._positions(identities)

        def likelihood(state):
            law = self._profile(context, state, positions, codes,
                                history=saved.get("lexical_history"), centers=centers)
            return -(responsibility * (law * target).sum(dim=-1)).sum()

        if learn:
            entropy = -(target * target.log()).sum().item()
            protected = [(bytes.fromhex(a), bytes.fromhex(b)) for a, b in saved["protected"]]
            solve, audit = medium.revise_likelihood(
                likelihood, protected, radius=0.05, diagnostic_scale=4.,
                noise_floor=entropy, fit_tolerance=1e-5, drift_budget=5e-4)
            if solve.conflict > 1e-5:
                # Relative posterior motion determines the direction rather
                # than allowing surprise to excite all available expressions.
                self.open_direction += solve.conflict * ((responsibility - log_prior.exp()) @ codes)
            report.update(audit, protected_conflict=solve.conflict,
                          limited=solve.diagnostic_limited, latent_ceiling=entropy)
        return report

    def revise_matched_receipts(self, action_ids, event_ids, *, learn=True, comparison=None):
        """A controlled pair shares issue-time geometry and uses two actual outcomes."""
        if len(action_ids) != 2 or len(event_ids) != 2 or len(set(action_ids)) != 2 or len(set(event_ids)) != 2:
            raise ValueError("two distinct executed contacts and consumed receipts are required")
        world, medium = self.world, self.medium
        learner = "matched_causal_contact"
        actions = tuple(world.actions[identity] for identity in action_ids)
        saved = tuple(action.contact_preview for action in actions)
        left, right = saved
        if left is None or right is None or "centers" not in left or "centers" not in right:
            raise ValueError("the pair must have shared span forecasts")
        common = ("matched_context", "episode_context_hex", "issued_at", "lexical_history", "centers",
                  "identities", "codes", "log_prior")
        if (not left.get("matched_context") or any(left.get(key) != right.get(key) for key in common)
                or (actions[0].intended_recipients == actions[1].intended_recipients
                    and actions[0].payload_bytes == actions[1].payload_bytes)):
            raise ValueError("a matched pair must share its issuing condition and vary its intervention")
        # Canonicalize the identity of a pair, independent of processing order.
        decision_key = json.dumps(sorted(action_ids))
        event_key = json.dumps(sorted(event_ids))
        if (event_key, decision_key, learner, 1) in world.applied_credit_keys:
            return None
        for action, event_id in zip(actions, event_ids, strict=True):
            valid, reason = verify_external_reply_receipt(
                world, event_id=event_id, action_id=action.action_id,
                expected_recipients=action.intended_recipients, require_unused=False)
            if not valid:
                raise ValueError(f"invalid matched receipt: {reason}")
        like = medium.state
        centers, codes, log_prior = (like.new_tensor(left[key]) for key in ("centers", "codes", "log_prior"))
        raw = [truncate_utf8_safe(world.events[identity].payload_bytes, MAX_RECEIPT_BYTES)
               for identity in event_ids]
        targets = torch.stack([self._reply_code(receipt, codes, centers) for receipt in raw])
        issued = like.new_tensor([forecast["log_profiles"] for forecast in saved])
        frozen = receipt_log_scores(issued, log_prior, targets)

        def record(scores):
            return dict(scores=scores.tolist(),
                        observed_score=float(scores.diagonal().mean()),
                        margin=float((scores.diagonal() - scores.flip(-1).diagonal()).mean()))

        result = dict(actions=list(action_ids), receipts=list(event_ids), issued=record(frozen),
                      outcome_distance=float((targets[0] - targets[1]).abs().sum()))
        if not medium.reactivate(left["identities"]):
            result["anchor_expired"] = True
            return result
        if comparison is not None:
            comparison.update(state=medium.state.clone(), direction=self.open_direction.clone())
        positions = self._positions(left["identities"])
        prompts = [bytes.fromhex(forecast["context_hex"]) + action.payload_bytes
                   for forecast, action in zip(saved, actions, strict=True)]

        def scores_at(state):
            profiles = torch.stack([self._profile(
                prompt, state, positions, codes, history=left["lexical_history"], centers=centers)
                for prompt in prompts])
            return receipt_log_scores(profiles, log_prior, targets)

        with torch.no_grad():
            result["before"] = record(scores_at(medium.state))
        if learn:
            protected = [(bytes.fromhex(a), bytes.fromhex(b)) for a, b in left["protected"]]
            _, audit = medium.revise_likelihood(
                lambda state: matched_receipt_loss(scores_at(state)), protected, radius=0.05,
                diagnostic_scale=4., noise_floor=0., fit_tolerance=1e-5, drift_budget=5e-4)
            result["revision"] = audit
            with torch.no_grad():
                result["after"] = record(scores_at(medium.state))
            world.apply_credit_once(event_key, decision_key, learner, 1)
        return result
