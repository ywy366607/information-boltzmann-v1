"""C4 world-law ruler: real world code on clones, real world untouched (R007 design 4)."""
import json

from mengli_n import a2_life
from mengli_n.platform.world import ruler


class Silent:
    def step(self, obs):
        return b''


def _world_at(tmp_path, ticks):
    holder = {}
    orig = a2_life.make_world

    def make_world(*a, **kw):
        out = orig(*a, **kw)
        holder['world'] = out[2]
        return out

    a2_life.make_world = make_world
    try:
        a2_life.live(Silent(), tmp_path / 'life', ticks=ticks, seed=7, log_every=0,
                     switches={'d1_demo': True, 'roster_g1': True})
    finally:
        a2_life.make_world = orig
    return holder['world']


def test_ruler_classes_and_world_untouched(tmp_path):
    world = _world_at(tmp_path, 12)
    inner = getattr(world, '_world', world)
    open_tasks = [r for r in inner.tasks.tasks.values() if r.status == 'open']
    assert open_tasks, 'a task is open by tick 12 on seed 7'
    rec = next(r for r in open_tasks if r.expected_answer in ('yes', 'no'))
    before = json.dumps(inner.world_state.to_dict(), sort_keys=True, default=str)
    status_before = {k: r.status for k, r in inner.tasks.tasks.items()}
    right, wrong = rec.expected_answer, {'yes': 'no', 'no': 'yes'}[rec.expected_answer]
    assert ruler.classify(world, 12, rec.delegator, f'#{rec.task_id} {right}') == 'task_done'
    assert ruler.classify(world, 12, rec.delegator, f'#{rec.task_id} {wrong}') == 'task_wrong'
    assert ruler.classify(world, 12, 'Zorblax', 'give book') == 'no_person'
    assert ruler.classify(world, 12, 'mother', 'hello') == 'caregiver'
    person = next(p for p in inner.world_state.persons if p.lower() != rec.delegator.lower())
    assert ruler.classify(world, 12, person, 'blorp frumious') == 'not_understood'
    # nothing in the real world moved
    assert json.dumps(inner.world_state.to_dict(), sort_keys=True, default=str) == before
    assert {k: r.status for k, r in inner.tasks.tasks.items()} == status_before
    best, classes = ruler.best_in_pool(world, 12, [('Zorblax', 'x'), (rec.delegator, f'#{rec.task_id} {right}')])
    assert best == 1 and classes[0] == 'no_person'
    assert ruler.useful('task_done') and not ruler.useful('not_understood')
