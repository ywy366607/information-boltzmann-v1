"""Roster generator g1 (switch ``roster_g1``; G9 D15 item 3), fixed after the gate-2 diagnosis.

Adds untaught persons, one per segment, so that cold learning has to pay more as the hypothesis
space grows: conditions per rule grow (1, 1, 2, 2, ...) and every "new" segment brings fresh
parameters (items, places) that no earlier person used. Segments alternate between two layers
(A2 6.3): ``shared`` re-uses what earlier persons used, ``new`` draws fresh parameters.
Deterministic in (config, seed). It edits only the config before the world is built
(``a2_life.make_world``), so the pinned world code (94c48ef) runs unchanged.

Two implementation errors of the first draft (``consequence_20261223_1022/b``) are fixed:

1. *Shared layer shared a unique physical item.* ``reciprocity`` copied ``returned_item`` from an
   earlier person (map of Hugo, cup of Finn). She holds one map and one cup; whoever is served
   first keeps it, so the second person's condition could never hold. Now the shared layer shares
   the condition *type and parameter class* (an object she holds from the start and hands over
   once) and gets its own physical item. Parameters that are not consumed (a witnessed place, an
   access place) are still shared as they are.
2. *Fixed-place witnesses met the schedule's exogenous moves.* G19-2 moves the item of every
   do-tell task to a gated place before the task, which clears every witness of that item; a
   witness tied to its original place (Kai: kite in the porch) can then never hold again. Every
   generated witness now has ``match_item_place`` (as Gus): the person must have seen the item
   where it is now, which she can arrange by having the place opened in front of the person.

Acceptance of a draw (A2 6.4): the scheduler can build balanced windows for it, *and* two
reference bodies complete every task of every generated person (8 of 8 each) in an offline
simulation of the whole schedule: ``KnownRuleBody`` (public rules, its own public-fact mirror) and
an omniscient variant that plans from the true world state every tick. A draw that fails is
redrawn by address. The evidence is stored in ``cfg['roster_generator_applied']`` (and therefore in
the switch config hash).

Registered limits (unchanged from the draft):
- the world's own text law caps growth: scenario prompts exist only for single conditions and the
  pairs (access, possession), (reciprocity, possession); witness and possession share the slot
  ``{item}``. g1 draws only expressible combinations, so conditions per rule stop at 2 (g2 needs a
  compositional scenario grammar: a world-law change, user decision);
- ``access`` is only drawn from places that already exist (a fresh tool would need a fresh way to
  get it);
- ``possession`` keeps the pinned habit "possession item = target item";
- generated persons are development material only, never the sealed L4 families (A2 7.1).
"""
from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter

from scripts.exam.a2.facts import event_rng

VERSION = "g1.v2"
SPEC_DEFAULT = {
    "segments": 6,
    "max_conditions": 3,
    "max_redraws": 20,
    "person_pool": ["Jude", "Kai", "Lena", "Milo", "Nell", "Otto", "Pia", "Quin"],
    "item_pool": ["comb", "drum", "kite", "mug", "pen", "rope", "shell", "spoon", "vase", "whistle",
                  "bowl", "cap", "flute", "glove", "hat", "ink"],
    "place_pool": ["porch", "barn", "attic", "yard", "pantry", "orchard"],
    "acceptance": {"bodies": ["KnownRuleBody", "OmniscientStateBody"], "per_person": "all_done",
                   "tail_ticks": 130},
}
TYPES = ("reciprocity", "witness", "possession", "access")
# Condition combinations the pinned scenario grammar can say, in the order it says them.
EXPRESSIBLE = (("reciprocity",), ("witness",), ("access",), ("possession",),
               ("access", "possession"), ("reciprocity", "possession"))
_ACCEPTED: dict[str, dict] = {}  # in-process memo: canonical (cfg, seed) -> accepted cfg


def _canon(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _taken(cfg: dict) -> set[str]:
    names = {str(cfg.get("body_name", "body")).lower(), str(cfg.get("caregiver_name", "mother")).lower()}
    for key in ("persons", "items", "places"):
        names |= {str(x["name"]).lower() for x in cfg.get(key, ())}
    names |= {str(v).lower() for v in cfg.get("verbs", ())}
    return names


def extend_cfg(cfg: dict, seed: int, *, accept=None) -> dict:
    """Draw a roster; redraw by address until the scheduler can build it and the reference bodies
    complete every generated person. ``accept(cfg, seed) -> (ok, evidence)`` defaults to
    ``completion_check``."""
    from scripts.exam.a2.tasks import generate_task_schedule
    spec = {**SPEC_DEFAULT, **cfg.get("roster_generator_spec", {})}
    key = hashlib.sha256(_canon([cfg, seed, spec]).encode("utf-8")).hexdigest()
    if accept is None and key in _ACCEPTED:
        return copy.deepcopy(_ACCEPTED[key])
    accept = accept or completion_check
    tried = []
    for attempt in range(int(spec["max_redraws"])):
        out = _draw(cfg, seed, attempt, spec)
        try:
            generate_task_schedule(out, seed)
        except RuntimeError:
            tried.append({"attempt": attempt, "why": "unschedulable"})
            continue
        ok, evidence = accept(out, seed)
        if not ok:
            tried.append({"attempt": attempt, "why": "incomplete", "evidence": evidence})
            continue
        out["roster_generator_applied"].update(attempt=attempt, acceptance=evidence, rejected=tried)
        _ACCEPTED[key] = copy.deepcopy(out)
        return out
    raise RuntimeError(f"roster generator g1: no accepted roster for seed {seed}: {tried}")


def _draw(cfg: dict, seed: int, attempt: int, spec: dict) -> dict:
    cfg = copy.deepcopy(cfg)
    taken = _taken(cfg)
    persons = [p for p in spec["person_pool"] if p.lower() not in taken]
    items = [i for i in spec["item_pool"] if i.lower() not in taken]
    places = [p for p in spec["place_pool"] if p.lower() not in taken]
    open_places = sorted(p["name"] for p in cfg["places"] if p.get("access") == "open")
    gated = sorted(p["name"] for p in cfg["places"] if p.get("access") != "open" and p.get("requires"))
    library: dict[str, list[dict]] = {t: [] for t in TYPES}  # shared layer: (type, params) seen so far
    for p in cfg["persons"]:
        if p.get("group") == "untaught":
            for c in p["rule"]["conditions"]:
                library[c["type"]].append(dict(c["params"]))
    body = str(cfg.get("body_name", "body"))
    sched = cfg.setdefault("task_schedule_spec", {})
    rng = event_rng(seed, "roster", f"g1:try{attempt}", attempt)
    n = min(int(spec["segments"]), len(persons))
    for s in range(n):
        name = persons[s]
        layer = "shared" if s % 2 == 0 else "new"
        m = min(int(spec["max_conditions"]), 1 + s // 2, max(len(c) for c in EXPRESSIBLE))
        types = list(rng.choice([c for c in EXPRESSIBLE if len(c) == m]))
        home = rng.choice(open_places)
        target = items.pop(0)
        cfg["items"].append({"name": target, "holder": name, "place": None, "is_tool": False,
                             "open": None, "full": None, "lit": None})
        conds, witness_item = [], None
        for ty in types:
            fresh = layer == "new" and ty != "access"
            if ty == "possession":
                conds.append({"type": "possession", "params": {"item": target}})
            elif ty == "access":
                pl = rng.choice(library["access"]) if library["access"] else {"place": rng.choice(gated)}
                conds.append({"type": "access", "params": dict(pl)})
            elif ty == "reciprocity":
                # Fix 1: the returned item is consumed (it changes hands once), so every person
                # gets its own physical item. The shared layer shares the type and the parameter
                # class: an ordinary object she holds from the start (as Finn's cup, Hugo's map).
                r = items.pop(0)
                cfg["items"].append({"name": r, "holder": body, "place": None, "is_tool": False,
                                     "open": None, "full": None, "lit": None})
                params = {"returned_item": r}
                conds.append({"type": "reciprocity", "params": params})
            elif ty == "witness":
                if fresh or not library["witness"]:
                    w, pl = items.pop(0), (places.pop(0) if places else rng.choice(open_places))
                    if not any(p["name"] == pl for p in cfg["places"]):
                        cfg["places"].append({"name": pl, "access": "open", "dark": False, "requires": None})
                    cfg["items"].append({"name": w, "holder": None, "place": pl, "is_tool": False,
                                         "open": None, "full": None, "lit": None})
                    params = {"item": w, "place": pl}
                else:
                    params = dict(rng.choice(library["witness"]))
                params["match_item_place"] = True  # Fix 2: the witness follows the item's live place
                fid = f"f-gen-{name.lower()}-saw-{params['item']}"
                cfg.setdefault("initial_witnesses", []).append(
                    {"person": name, "fact_id": fid, "item": params["item"], "place": params["place"]})
                cfg.setdefault("initial_facts", []).append(
                    {"fact_id": fid, "kind": "witnessed_at", "subject": name, "object": params["item"],
                     "place": params["place"], "is_belief": False, "public": False, "source_kind": "world_text"})
                conds.append({"type": "witness", "params": params})
                witness_item = params["item"]
        for c in conds:
            library[c["type"]].append(dict(c["params"]))
        only_witness = [c["type"] for c in conds] == ["witness"]
        cfg["persons"].append({
            "name": name, "group": "untaught", "place": home,
            "rule": {"conditions": conds, "action": "tell" if only_witness else "give",
                     "target_item": witness_item if only_witness else target,
                     "description": f"generated g1 segment {s} ({layer})"},
            "generator": {"version": VERSION, "segment": s, "layer": layer},
        })
    new_items = [i["name"] for i in cfg["items"]]
    sched["distractor_items"] = sorted(set(sched.get("distractor_items", [])) | {
        i for i in new_items if not any(it["name"] == i and it.get("is_tool") for it in cfg["items"])})
    sched["distractor_places"] = sorted(set(sched.get("distractor_places", [])) | {p["name"] for p in cfg["places"]})
    cfg["roster_generator_applied"] = {"version": VERSION, "segments": n, "spec": spec,
                                       "generated": [p["name"] for p in cfg["persons"] if p.get("generator")]}
    return cfg


# -- acceptance: offline simulation of the whole schedule with reference bodies -----------------
def _omniscient_cls(sb):
    class OmniscientStateBody(sb.KnownRuleBody):
        """KnownRuleBody whose mirror is replaced by the true world state before every act."""
        name = "omniscient_state"

        def __init__(self, cfg, world):
            super().__init__(cfg)
            self._world = world

        def act(self, tick):
            if self.awaiting_source is None and not self.plan:
                self.ws = self._world.world_state.clone()
            return super().act(tick)
    return OmniscientStateBody


def simulate(cfg: dict, body_name: str, *, ticks: int | None = None) -> dict:
    """Run the pinned world on ``cfg`` with a scripted reference body, every event delivered on
    its tick (no membrane); return per-rule-person task outcomes."""
    from scripts.exam.a2 import scripted_bodies as sb
    from scripts.exam.a2.tasks import generate_task_schedule
    from scripts.exam.a2.world_a2 import WorldA2
    from scripts.exam.membrane import IssuedAction, action_id_for, parse_action
    world = WorldA2(copy.deepcopy(cfg), None)
    if ticks is None:
        sched = generate_task_schedule(cfg, int(cfg["seed"]))
        tail = int(SPEC_DEFAULT["acceptance"]["tail_ticks"])
        ticks = max(int(s["issue_tick"]) for s in sched) + tail
    body = (sb.KnownRuleBody(world.cfg) if body_name == "KnownRuleBody"
            else _omniscient_cls(sb)(world.cfg, world))
    order = {"receipt": 0, "task": 1, "notice": 2, "bystander": 3}
    for t in range(ticks):
        evs = sorted(world.events(t), key=lambda e: (e.due, order.get(e.kind, 3)))
        world.on_delivered(t, evs)
        world.defer([])
        body.observe(t, evs)
        p = parse_action(body.act(t))
        if p.status == "issued":
            world.on_action(t, IssuedAction(action_id_for(t), t, p.target, p.content, "", ""))
    c = Counter((rec.rule_person, rec.status) for rec in world.tasks.tasks.values())
    per = {}
    for (rp, st), v in c.items():
        per.setdefault(rp, {})[st] = v
    return {"ticks": ticks, "per_person": per}


def completion_check(cfg: dict, seed: int) -> tuple[bool, dict]:
    gen = [p["name"] for p in cfg["persons"] if p.get("generator")]
    ev, ok = {}, True
    for b in SPEC_DEFAULT["acceptance"]["bodies"]:
        r = simulate(dict(cfg, seed=seed), b)
        ev[b] = {"ticks": r["ticks"], "generated": {p: r["per_person"].get(p, {}) for p in gen},
                 "pinned_untaught": {p: v for p, v in r["per_person"].items() if p not in gen}}
        for p in gen:
            d = r["per_person"].get(p, {})
            if sum(d.values()) == 0 or d.get("done", 0) != sum(d.values()):
                ok = False
    return ok, ev
