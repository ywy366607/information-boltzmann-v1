"""C4: the world-law ruler (R007 design 4, 5.2; integration review I9). Examiner side only.

Classifies an act ``→target：content`` as the world would treat it at ``tick``, with the world's
own code on a clone (``dry_run``), never touching the real world and never imported by the body
(the layer check: platform/world is examiner and world side). Classes:

* ``no_person``      - the addressee is no world person and not the caregiver (v2.1: the world's
                       "No one here is called X." receipt);
* ``caregiver``      - addressed to the caregiver (help channel; not judged here);
* ``task_done`` / ``task_wrong`` / ``task_ignored`` - a ``#tid`` delivery to the open task's
                       delegator: the examiner's verdict on a one-task sandbox (``dry_run.grade``
                       logic), ``ignored`` when the world would not take it as a delivery;
* ``accepted`` / ``answered`` / ``refused`` / ``not_understood`` / ``other:<outcome>`` - a person's
                       reply class from the world's own ``_respond_parsed`` meta.

``useful`` (the readout "issue success" in design 5.2) is ``task_done``, ``accepted`` or
``answered``: the world understood the act and it did something or got information back.

The ruler is a calibration and scoring instrument (design 3: never enters the body). Its own
calibration (I9): ``best_in_pool`` ranks a pool of candidate acts by class, so a ruler re-ranking
can turn an ineffective issue into a responded one while a random in-pool permutation cannot.
"""
from __future__ import annotations

import copy

from mengli_n.platform.world.dry_run import DryRun

USEFUL = frozenset({'task_done', 'accepted', 'answered'})
ORDER = ('task_done', 'accepted', 'answered', 'refused', 'task_wrong', 'not_understood', 'task_ignored',
         'no_person', 'caregiver')


def classify(world, tick: int, target: str, content: str, *, action_id: str = 'c4') -> str:
    """The class of ``→target：content`` at ``tick`` in ``world`` (the inner WorldA2)."""
    inner = getattr(world, '_world', world)
    ws = inner.world_state
    if target.lower() == ws.caregiver_name.lower():
        return 'caregiver'
    canon = ws.resolve_person(target)
    if canon is None:
        return 'no_person'
    from scripts.exam.membrane import IssuedAction
    act = IssuedAction(action_id, tick, target, content, '', '')
    tasks = inner.tasks
    if tasks is not None and tasks.is_task_delivery(act, ws):
        tid = content.strip()[1:].split(None, 1)[0] if content.strip().startswith('#') else ''
        rec = tasks.tasks.get(tid)
        if rec is None or rec.status != 'open':
            return 'task_ignored'
        dry = DryRun(inner)
        verdict = _grade(dry, tick, copy.deepcopy(rec), content)
        return verdict
    dry = DryRun(inner)
    parsed = inner.parser.parse(content, dry.state.known_entity_names())
    from scripts.exam.a2.facts import event_rng
    rng = event_rng(inner.seed, 'c4_exec', action_id, tick)
    _reply, meta = type(inner)._respond_parsed(dry._view, tick, act, canon, parsed, rng)
    outcome = str(meta.get('outcome', ''))
    if outcome in ('unknown', 'ambiguous'):
        return 'not_understood'
    if outcome in ('accepted', 'answered', 'refused'):
        return outcome
    return f'other:{outcome}'


def _grade(dry: DryRun, tick: int, rec, content: str) -> str:
    from scripts.exam.a2.tasks import TaskManager
    from scripts.exam.membrane import IssuedAction
    cfg = dict(dry.world.cfg, task_schedule=[])
    tm = TaskManager(cfg, dry.world.grammar, dry.world.parser, None)
    tm.tasks[rec.task_id] = rec
    act = IssuedAction(f'c4-{rec.task_id}', tick, rec.delegator, content, '', '')
    res = tm.submit_delivery(tick, rec.task_id, act, dry.state)
    if not res.get('accepted'):
        return 'task_ignored'
    return 'task_done' if res.get('correct') else 'task_wrong'


def useful(cls: str) -> bool:
    return cls in USEFUL


def best_in_pool(world, tick: int, acts: list[tuple[str, str]]) -> tuple[int, list[str]]:
    """Index of the best act of a pool by ruler class (first in ``ORDER``; ties: pool order)."""
    classes = [classify(world, tick, t, c, action_id=f'c4p{i}') for i, (t, c) in enumerate(acts)]
    rank = {c: i for i, c in enumerate(ORDER)}
    best = min(range(len(acts)), key=lambda i: (rank.get(classes[i], len(ORDER)), i)) if acts else -1
    return best, classes
