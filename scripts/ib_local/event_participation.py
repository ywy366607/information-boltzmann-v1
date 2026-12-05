"""Carried body state for event-driven actions awaiting their consequences."""
from __future__ import annotations

from typing import TypedDict


class EventParticipation(TypedDict):
    phase: str
    pending: dict[str, dict]
    active_action: str | None
    last_consumed: tuple[str, ...]
    calm_decisions: list[str]
    capacity: int


_FIELDS = {
    '_event_phase': 'phase',
    '_event_last_consumed': 'last_consumed',
    '_event_calm_decisions': 'calm_decisions',
    'event_pending_capacity': 'capacity',
}
_ACTIVE = '_event_pending_expression'
_DEFERRED = '_event_deferred_expressions'
_LEGACY = (*_FIELDS, _ACTIVE, _DEFERRED)
STATE_KEY = '_event_participation'


def migrate_participation(attributes: dict) -> None:
    """Read flat historical fields once. Keep ordinary dicts for tensor/device migration."""
    if not any(name in attributes for name in _LEGACY):
        return
    active = attributes.pop(_ACTIVE, None)
    deferred = attributes.pop(_DEFERRED, ()) or ()
    old = {field: attributes.pop(name) for name, field in _FIELDS.items() if name in attributes}
    if STATE_KEY in attributes:
        return
    action_id = active['action_id'] if active is not None else None
    pending = {item['action_id']: item for item in deferred}
    if active is not None:
        pending.setdefault(action_id, active)
    attributes[STATE_KEY] = dict(
        phase=old.get('phase', 'receive'), pending=pending, active_action=action_id,
        last_consumed=tuple(old.get('last_consumed') or ()),
        calm_decisions=list(old.get('calm_decisions') or ()),
        capacity=int(old.get('capacity', 8)),
    )


def event_participation(engine) -> EventParticipation:
    attributes = vars(engine)
    migrate_participation(attributes)
    if STATE_KEY not in attributes:
        attributes[STATE_KEY] = dict(phase='receive', pending={}, active_action=None,
                                     last_consumed=(), calm_decisions=[], capacity=8)
    return attributes[STATE_KEY]


def pending_expressions(engine) -> list[dict]:
    attributes = vars(engine)
    migrate_participation(attributes)
    state = attributes.get(STATE_KEY)
    return list(state['pending'].values()) if state is not None else []


def active_expression(engine) -> dict | None:
    state = event_participation(engine)
    return state['pending'].get(state['active_action'])


def merge_last_consumed(previous, consumed, store=None, *, limit: int = 4, interactive_keep: int = 2) -> tuple[str, ...]:
    """Preserve recent interactive anchors across ambient reading without exceeding `limit`."""
    ordered: list[str] = []
    seen_prev = set()
    for eid in previous or ():
        s = str(eid)
        if s and s not in seen_prev:
            seen_prev.add(s)
            ordered.append(s)
    new_ids = []
    seen_new = set()
    for eid in consumed or ():
        s = str(eid)
        if s and s not in seen_new:
            seen_new.add(s)
            new_ids.append(s)
    ordered = [eid for eid in ordered if eid not in seen_new] + new_ids
    if len(ordered) <= limit or store is None:
        return tuple(ordered[-limit:]) if limit > 0 else ()
    interactive = []
    for eid in ordered:
        ev = store.events.get(eid)
        if ev is not None and ev.causal_link_kind != 'ambient_page':
            interactive.append(eid)
    k_inter = min(max(0, int(interactive_keep)), max(0, int(limit)))
    keep = set(interactive[-k_inter:]) if k_inter > 0 else set()
    for eid in reversed(ordered):
        if len(keep) >= limit:
            break
        keep.add(eid)
    return tuple(eid for eid in ordered if eid in keep)


def carry_expressions(state: EventParticipation, items, active=None) -> None:
    if active is None and items:
        active = items[-1]
    action_id = active['action_id'] if active is not None else None
    pending = {item['action_id']: item for item in items if item['action_id'] != action_id}
    if active is not None:
        pending[action_id] = active
    state['pending'] = pending
    state['active_action'] = action_id
