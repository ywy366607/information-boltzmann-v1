"""D1 view gate keyed only by what she was shown (d1.v2.2, 12-25 task-key fix), CPU only.

Runs the real D1 (``WorldSwitches`` with ``d1_demo`` on, period 30) over the pinned A2 world with
in-memory delivery and the same acts in two branches that differ only in the hidden live place of
a place task's item (moved silently at the task's issue tick, before the world opens the task and
stores that place in the record). She never asks the rule person, so the place never reaches her.
Every tick the demonstrations, the gate's input and D1's state must be the same in both branches.
"""
import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mengli_n import a2_life  # noqa: E402  (puts the pinned world on sys.path)
from mengli_n.platform.world import d1_demo  # noqa: E402
from mengli_n.platform.world.world_switches import WorldSwitches  # noqa: E402
from scripts.exam.a2.world_a2 import WorldA2  # noqa: E402
from scripts.exam.membrane import KIND_ORDER, IssuedAction, action_id_for, parse_action  # noqa: E402

SEED, PERIOD = 7, 30
WORD = re.compile(r"[a-z]+")


class _Notes:
    tick_bytes = 10 ** 9

    def note(self, tick, kind, **det):
        pass


def _build():
    cfg = json.loads(a2_life.CONFIG.read_text(encoding="utf-8"))
    cfg["seed"] = SEED
    world = WorldA2(cfg, None, track_reads=True)
    wrap = WorldSwitches(None, _Notes(), world, pinned_src=a2_life.A2_SRC, switches={"d1_demo": True},
                         d1_params={"base_period_ticks": PERIOD})
    return world, wrap


def _life(acts, move=None):
    """One life over ``len(acts)`` ticks; ``move=(tick, item, place)`` relocates the item silently."""
    world, wrap = _build()
    d1, rows, shown_tasks = wrap._d1, [], []
    for t, raw in enumerate(acts):
        if move is not None and t == move[0]:
            it = world.world_state.items[move[1]]
            it.holder, it.place = None, move[2]
        evs = wrap.events(t)
        dirty = d1._dirty([e for e in evs if not d1_demo.is_d1_event(e)])
        shown = sorted(evs, key=lambda e: (e.due, KIND_ORDER.get(e.kind, 3)))
        wrap.on_delivered(t, shown)
        wrap.defer([])
        shown_tasks += [e for e in shown if e.kind == "task" and e.meta.get("settle") is None]
        p = parse_action(raw)
        if p.status == "issued":
            wrap.on_action(t, IssuedAction(action_id_for(t), t, p.target, p.content, "", ""))
        rows.append((t, [e.text for e in shown if d1_demo.is_d1_event(e)], sorted(dirty), json.dumps(d1.state(), sort_keys=True)))
    return rows, world, d1, shown_tasks


def _setup():
    world, wrap = _build()
    spec = next(s for s in world.tasks.scheduled_tasks if s.get("kind") == "do" and s.get("goal") == "tell")
    tid, issue, dlg, rp, item = (str(spec["task_id"]), int(spec["issue_tick"]), str(spec["delegator"]),
                                 str(spec["rule_person"]), str(spec["item"]))
    ws = world.world_state
    teach = {p.lower() for p in ws.teaching_persons()}
    by = next(p for p in sorted(ws.persons) if p.lower() not in teach | {dlg.lower(), rp.lower()})
    deadline = int(world.params["task_deadline_ticks"]["value"])
    ticks = issue + deadline + 2 * PERIOD
    demo = [wrap._d1._demo_tick(i) for i in range(ticks // PERIOD + 1)]
    window = [d for d in demo if issue < d - 1 <= issue + deadline]
    return tid, issue, dlg, item, by, ticks, window, sorted(ws.places)


@pytest.mark.parametrize("probe", ["task", "open"])
def test_hidden_place_of_a_place_task_item_does_not_shape_the_gate(probe):
    tid, issue, dlg, item, by, ticks, window, places = _setup()
    assert window, "no demonstration tick while the task is open"
    acts = [b""] * ticks
    _, world0, _, _ = _life(acts)  # the record of a silent life holds the item's place: the hidden answer
    assert world0.tasks.tasks[tid].place is not None
    for k, d in enumerate(window):
        if probe == "task":  # first a graded delivery to the delegator, then the task id to a bystander
            acts[d - 1] = f"→{dlg if k == 0 else by}：#{tid} hall".encode("utf-8")
        else:
            acts[d - 1] = f"→{by}：open {world0.tasks.tasks[tid].place}".encode("utf-8")
    a, wa, d1a, shown = _life(acts)
    gated = [r for r in a if r[0] in window and item.lower() in r[2]]
    if probe == "task":
        assert gated, "the task's item never entered the gate: the check would be vacuous"
        # the task key is what she was shown: the delivered task line's label and its entity words
        line = next(e for e in shown if e.meta.get("task_id") == tid)
        names = {n.lower() for n in list(wa.world_state.persons) + list(wa.world_state.items) + list(wa.world_state.places)}
        key = d1a._task_entities(tid) - {f"task:{tid}"}
        assert key == {line.source.lower()} | {w for w in WORD.findall(line.text.lower()) if w in names}
    for alt in places:
        if alt.lower() == str(wa.tasks.tasks[tid].place).lower():
            continue
        b, wb, _, _ = _life(acts, move=(issue, item, alt))
        assert wa.tasks.tasks[tid].place != wb.tasks.tasks[tid].place  # the hidden answers differ
        assert wa.tasks.tasks[tid].status == wb.tasks.tasks[tid].status
        for ra, rb in zip(a, b):
            assert ra[1] == rb[1], (alt, ra[0], "demonstrations differ")
            assert ra[2] == rb[2], (alt, ra[0], "gate input differs")
            assert ra[3] == rb[3], (alt, ra[0], "D1 state differs")


def test_a_task_line_issued_but_not_shown_keys_by_its_id_only():
    """The world has issued the task (record exists, status ``waiting``) but its line has not been
    delivered to her (e.g. still queued behind the byte budget): her act naming its id is keyed by
    what she said and the id, nothing of the record she has not seen."""
    tid, issue, dlg, item, by, ticks, window, places = _setup()
    world, wrap = _build()
    for t in range(issue):
        wrap.on_delivered(t, wrap.events(t))
    wrap.events(issue)  # the task is created this tick; its line is not delivered
    rec = world.tasks.tasks[tid]
    assert rec.status == "waiting" and rec.prompt_text
    wrap.on_action(issue, IssuedAction(action_id_for(issue), issue, by, f"#{tid} hall", "", ""))
    entry = set(wrap._d1.open_acts[action_id_for(issue)])
    names = {n.lower() for n in list(world.world_state.persons) + list(world.world_state.items) + list(world.world_state.places)}
    said = {w for w in WORD.findall(f"#{tid} hall") if w in names}  # her words (the id names the rule person)
    assert entry == {by.lower(), f"task:{tid}"} | said
    assert not entry & ({dlg.lower(), item.lower()} - said)



@pytest.mark.skipif(not hasattr(WorldA2, "_can_hand_over"), reason="pin v2+ behaviour (lend/bring hand over X itself)")
def test_hidden_place_does_not_choose_the_chain_on_pin_v2():
    """Pin v2 and later: ``lend X`` / ``bring X`` hand over X only if the person has it, so a chain step whose X
    lies in a place answers by X's live place. A silent life (no acts, so nothing of hers in the
    gate), every place task of seed 7, every other place for its item: the demonstrations and
    D1's state must be the same in both branches (d1.v2.2 showed ``→Dana：bring jar`` with the jar
    in the cellar, and another chain with the jar silently moved to the loft)."""
    world0, _ = _build()
    deadline = int(world0.params["task_deadline_ticks"]["value"])
    specs = [s for s in world0.tasks.scheduled_tasks if s.get("kind") == "do" and s.get("goal") == "tell"]
    assert specs
    ticks = max(int(s["issue_tick"]) for s in specs) + deadline + 2 * PERIOD
    acts = [b""] * ticks
    a, wa, _, _ = _life(acts)
    assert sum(1 for r in a for x in r[1] if x.startswith("Suppose ")) >= ticks // PERIOD // 2, "D1 barely shown"
    pairs = 0
    for s in specs:
        tid, issue, item = str(s["task_id"]), int(s["issue_tick"]), str(s["item"])
        place_a = wa.tasks.tasks[tid].place
        assert place_a is not None
        for alt in sorted(wa.world_state.places):
            if alt.lower() == place_a.lower():
                continue
            b, wb, _, _ = _life(acts, move=(issue, item, alt))
            assert wb.tasks.tasks[tid].place == alt  # the hidden answers differ
            for ra, rb in zip(a, b):
                assert ra[1] == rb[1], (tid, alt, ra[0], "demonstrations differ")
                assert ra[3] == rb[3], (tid, alt, ra[0], "D1 state differs")
            pairs += 1
    assert pairs == len(specs) * (len(wa.world_state.places) - 1)


def test_an_act_to_no_person_settles_nothing_and_moves_no_ladder():
    """An act to a name that is no world person: pin v2.1 answers with a receipt from ``world``
    (``No one here is called box.``), v2 with a membrane notice, 94c48ef with nothing. None is a
    person's answer: the act never enters ``open_acts`` or ``attempts``, the answer settles
    nothing and moves no ladder, and D1's state equals that of a life without the act."""
    acts = [b""] * 40
    acts[5] = "→box：lend book".encode("utf-8")  # a request form: as a person's refusal it would count
    acts[9] = "→box：open cellar".encode("utf-8")
    world, wrap = _build()
    d1, answers = wrap._d1, []
    for t, raw in enumerate(acts):
        evs = wrap.events(t)
        shown = sorted(evs, key=lambda e: (e.due, KIND_ORDER.get(e.kind, 3)))
        answers += [e for e in shown if set(e.action_ids) & {action_id_for(5), action_id_for(9)}]
        wrap.on_delivered(t, shown)
        wrap.defer([])
        p = parse_action(raw)
        if p.status == "issued":
            wrap.on_action(t, IssuedAction(action_id_for(t), t, p.target, p.content, "", ""))
        assert d1.open_acts == {} and d1.attempts == {}, t
    if getattr(WorldA2, "UNDELIVERABLE_SOURCE", None) == "world":  # pin v2.1
        assert [(e.kind, e.source, e.text) for e in answers] == [
            ("receipt", "world", "No one here is called box.")] * 2
    assert all(v == [] for v in d1.window.values())
    silent = _life([b""] * 40)[0]
    assert silent[-1][3] == json.dumps(d1.state(), sort_keys=True)
