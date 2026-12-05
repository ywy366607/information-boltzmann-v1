"""Expected downstream work of a witnessed reference, in the verifier's units.

Only a recipient that actually replied can teach this readout. A later verifier
must finish the task before computing the displacement of its public fallback.
Both totals refer to the same verified result and the same available resources.
"""
from __future__ import annotations

import json
import math

from scripts.ib_local.event_world_ledger import CreditReceipt


def _key(contract, participant, complete):
    return json.dumps([contract, participant, bool(complete)], separators=(',', ':'))


def expected_saving(pointer, contract, participant, complete):
    key = _key(contract, participant, complete)
    record = getattr(pointer, 'verified_contact_work', {}).get(key)
    return None if not record else record['saved'] / record['count']


def observe(adapter, pointer, *, contract, action_id, reply_id, verified_id,
            direct_work, work_with_reply, comparison_basis):
    """The verifier supplies measured or exactly reconstructible work after use."""
    if not isinstance(comparison_basis, str) or not comparison_basis.strip():
        raise ValueError('the verifier must identify the basis for the cost comparison')
    if not all(math.isfinite(x) and x >= 0 for x in (direct_work, work_with_reply)):
        raise ValueError('work must be finite and nonnegative')
    store = adapter.store
    action = store.actions[action_id]
    reply, verified = store.events[reply_id], store.events[verified_id]
    if len(action.references) != 1 or reply.reply_to_action_ids != (action_id,):
        raise ValueError('expected a uniquely linked response to an issued reference')
    if (reply.producer_id not in action.intended_recipients
            or dict(action.delivery_receipts).get(reply.producer_id) != 'delivered'):
        raise ValueError('the addressed partner must have received the inquiry')
    if (verified_id == reply_id or not verified.reply_to_action_ids
            or store.event_order.index(verified_id) <= store.event_order.index(reply_id)):
        raise ValueError('verification must follow the response')
    for event in (reply, verified):
        if not event.payload_bytes or store.cursors.get((action.actor_id, event.event_id), 0) != len(event.payload_bytes):
            raise ValueError('work can settle only after actual consumption')
    ref, = action.references
    verifier, = verified.reply_to_action_ids
    check = store.actions[verifier]
    if (ref.event_id not in check.parent_context_event_ids
            or reply_id not in check.parent_context_event_ids
            or check.actor_id != action.actor_id
            or dict(check.delivery_receipts).get(verified.producer_id) != 'delivered'):
        raise ValueError('verification must concern the same submitted material')
    seen = store.events[ref.event_id]
    complete = (not seen.payload_bytes[:ref.payload_start].strip()
                and not seen.payload_bytes[ref.payload_end:].strip())
    key = _key(contract, reply.producer_id, complete)
    sid = json.dumps([contract, action_id, reply_id, verified_id])
    if sid in store.credit_receipts:
        return False
    saved = direct_work - work_with_reply
    history = vars(pointer).setdefault('verified_contact_work', {})
    record = history.setdefault(key, dict(count=0, saved=0.))
    receipt = CreditReceipt(sid, contract, 1, (reply_id, verified_id), (),
                            (action.decision_id,), saved, 'measured_external',
                            'verifier operations', dict(source_event=ref.event_id,
                            direct_work=direct_work, work_with_reply=work_with_reply,
                            comparison_basis=comparison_basis),
                            store.clocks.world_time, ('contact_work',), 'applied')
    store.credit_receipts[sid] = receipt
    record['count'] += 1
    record['saved'] += saved
    return True
