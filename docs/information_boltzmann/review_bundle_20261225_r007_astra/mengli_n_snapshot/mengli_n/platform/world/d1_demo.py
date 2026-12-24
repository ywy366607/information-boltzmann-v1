"""D1: demonstrations of every act form the A2 examiner accepts (F5 C7, C11; request R-012).

Version d1.v2.3 (fix for world pin v2, ``a2_world_pins/v2_20261225``, and v2.1; d1.v2.2 was the
12-25 task-key fix ruled by the core group, d1.v2.1 the same-round fix after the close reviews,
d1.v2 the gate-2 limited re-verification, v1 the S3 draft). Experimental until a kept verdict (CLAUDE.md rule 6): expires 2027-01-05 unless kept.

What it reads. The world state (on clones, through ``DryRun``), grammar, parser, cfg, params, the
world's delivery queues (``world.deferred``, ``world.tasks.pending_notices``: which verdict notices
are still on their way, never their verdict), and ``world.tasks`` in two places, both keyed by a
task id that appeared in her own public acts or in a verdict notice already queued for her:
* ``_task_entities``: only fields she was shown in the task line: the delegator (the line's
  label), the task id and the world entity words of ``prompt_text`` (the line's text, through the
  world's own ``format_task_notice_text``), plus whether the line has reached her (status is no
  longer ``waiting``; the world opens a task when its line is delivered). They widen the set of
  entities the caregiver must not narrate while her act on that task is unsettled (it never
  chooses *what* is shown, only what is withheld);
* ``_world_ignores``: whether her ``#tid`` act went to that task's delegator and its verdict notice
  has already been delivered (the world then answers nothing: ``tasks.submit_delivery`` ignores a
  task that is not open).
Neither reads the record's place, item, target person, rule person, ``relevant_entities``,
expected answer or verdict (v2.1 keyed a task by those; for place tasks they hold the item's live
place, the hidden answer, and its key, so the gate's shape depended on the hidden place).

Default period 30 ticks (base_period_ticks): the only period whose CPU calibration passed every
cell (ledger, follow-up 33; ``d1_g1_fix_20261225/results/calib.json``). With 60 the situation
demos came after seed 7's J3 tasks had expired (G2 failed); with 120 on seeds 7 and 11.

What it does. At an address-random tick in each base period it picks one form family the
examiner grades, instantiates it on *teaching* persons only, executes the whole episode with the
world's own code on a clone of the current world state (``dry_run.DryRun``: requester = her, as if
she acted now), and narrates it into her observation stream as caregiver lines:

    Suppose Ada asks: #d-3 If body asks Eli, will Eli lend lantern? Tell Ada.
    You can say: →Ada：#d-3 no
    Then Ada says: Task d-3 done.

Every act line is in the membrane's own frame; every consequence line is the exact text the
world's handler / grader returned on the clone. Episodes whose last consequence is not success
are discarded, so a demonstration is executable at the tick it was made and reaches the use it
shows. Nothing is written into the real world. Demo task ids live in their own namespace ``d-N``.

Changes in v2 (gate-2 reviews, ledger 31):
* the sandbox is ``dry_run.DryRun`` (no ``__new__`` shells; works on patched trees too);
* the caregiver's delivered view: mother narrates only what she can know. A candidate episode is
  rejected when any state it read (the clone's read tracker) or any entity it names touches a
  change not yet delivered to her (receipts of her acts still queued or blocked this tick,
  verdict notices still queued, undelivered world events). Rule answers use ``DryRun.rule_ok``
  (favours only for verdicts she has seen); the examiner must agree, else the episode is dropped;
* the situation family always shows a pair: one ``yes`` and one ``no`` case (order by address).
  D1 shows ``current_world`` situations only; it does not teach the counterfactual semantics of
  her perturbed situation tasks (registered);
* the place family is registered as *form only*: the teaching roster has one ``tell`` person
  (Mira, fixed witness place ``hall``, the map held by her), so the answer slot is the constant
  ``hall`` in every episode; a live-place teaching person would change world content (user);
* an episode is emitted only when all its lines fit this tick behind the events already due
  (no line may overtake another in the membrane's budget); otherwise it is retried on later
  ticks of the same period, then skipped;
* every parameter enters the switch ``config_hash`` (``WorldSwitches``); compute is metered in
  nanoseconds (``perf_counter_ns``, ``thread_time_ns``) with clone counts, outside world state;
* help lines and bytes are readouts, not costs (user 12-25: costs are compute only).

Changes in v2.1 (close reviews, world §2.3, integrator §10.1 item 2):
* an act the world leaves unanswered no longer enters ``open_acts`` or ``attempts`` (it used to
  stay there for life and keep its entities "undelivered" forever): an act to a name that is not
  a world person (``resolve_person`` is None; delegators are world persons, so it is never a task
  delivery and ``world_a2.on_action`` changes no world state; pin v2 queues a membrane
  "undeliverable" notice, pin v2.1 a receipt from ``world``, neither a person's answer), and a
  re-delivery to a task whose verdict
  notice she has already been shown. Both tests read only the static roster and her own public
  history, so the two branches of a hidden perturbation decide alike;
* the default period is 30.

Changes in v2.2 (core-group ruling on the R006 close, task-key fix):
* ``_task_entities`` keys a task by the task line she was shown (delegator, id, entity words of
  the line), not by the task record (see "What it reads"); a task whose line she has not been
  shown is keyed by its id only (v2.1 used the waiting record's fields, a read of the hidden
  schedule);
* an ``open`` (her act, a world event's op, or a step of a candidate episode on the clone) is
  taken to touch every item (``_open_scan``). v2.1 added only the items lying in the opened place:
  her open acts read the live contents directly, and on the clone the open handler's witness
  reads exist only for the items found inside, so with an item of her task's line in the gate a
  candidate that opens the place where that item hides was rejected and elsewhere shown;
* the check that found all three channels: a branch pair differing only in a place task item's
  hidden live place (``d1_taskkey_fix_20261225/checks/taskkey_check.py``) now gives
  tick-identical demonstrations, gate input and D1 state.

Changes in v2.3 (pin v2, whose ``lend X`` / ``bring X`` hand over X itself):
* a ``lend X`` / ``bring X`` step whose X nobody holds is not shown (``_hand_over_unheld``, checked
  in ``_run_steps`` before the step runs on the clone). On pin v2 the person then has X only if X
  lies in a place the person can enter, so the step's reply followed X's live place: with an empty
  gate a chain such as ``→Eli：give book, →Eli：lend lantern, →Dana：bring jar, →Ben：give jar``
  was shown when the jar really lay in the cellar and replaced by another chain when it had
  silently moved to the loft (the place-task branch check: 58 of 154 pairs with differing
  demonstrations, task probe; 64 of 154, open probe). With X held, the world reads only X's
  holder. Cost: such chains (on the teaching roster, Dana's ``bring jar`` while the jar lies in a
  place) are no longer demonstrated; ``lend X`` of a held X still is. The same rule runs on
  94c48ef, whose ``lend`` / ``bring`` ignored X's place;
* the world's other v2 changes need nothing here: D1 names a place in every ``open`` it shows;
  the answer to an act addressed to no world person (v2: a membrane notice, v2.1
  ``a2_world_pins/v2_1_20261224``: a receipt ``来自=world``, ``No one here is called X.``) does not
  enter the gate (receipts and membrane notices never do; it changes no world state) and settles
  nothing (``_world_ignores`` keeps such acts out of ``open_acts`` and ``attempts``); the caregiver
  no longer has a periodic ``teaching_demo``, so ``withheld_teaching_demo`` stays 0 on v2 and
  v2.1.

Imports from the pinned tree are read-only (F5 C1); the tree hash is checked by WorldSwitches.
"""
from __future__ import annotations

import hashlib
import json
import re

from scripts.exam.a2.facts import event_rng
from scripts.exam.a2.tasks import TaskRecord, format_scenario_prompt, format_task_notice_text
from scripts.exam.membrane import ARROW, COLON, CONFIRM_RESERVE, MAX_EVENT_TEXT_BYTES, Event

from .dry_run import DryRun, Meter, entities_of_keys

VERSION = "d1.v2.3"
D1_PARAMS: dict = {
    "version": VERSION,
    "base_period_ticks": 30,  # the only calibrated period (module docstring); 60 and 120 fail cells
    # Examiner-graded families in the pinned A2 (tasks.py submit_delivery): yes/no answer to a
    # situation question; place answer after a rule person's witness report; do-give chain + #T;
    # and `open`, the one op of a graded causal chain the three families never need on teaching
    # persons, shown as its own episode with its own consequence.
    "families": ["deliver_response", "deliver_place", "deliver_do", "op_open"],
    "family_units": {"deliver_response": ["deliver"],
                     "deliver_place": ["tell", "deliver"],
                     "deliver_do": ["request", "give", "deliver"],
                     "op_open": ["request", "give", "open"]},
    # level 0..3 -> a family is shown in every k-th base period (0 = withdrawn)
    "every_k_periods_by_level": [1, 2, 4, 0],
    "start_level": 0,
    # ladder numbers copied from the caregiver's (A2 §2.1, itself marked "to be calibrated")
    "success_window": 5, "step_down_min": 4, "step_up_max": 1,
    "verdict_wait_ticks": 8,
    # Situation answers only about her own standing: what one act of hers would reveal now.
    "response_actors": ["body"],
    "response_pair": True,  # every situation episode shows one yes case and one no case
    "max_candidates_per_episode": 24,  # resource guard: each candidate clones the world state
    "max_chain_ops": 4,  # longest teaching chain in 94c48ef: give book, lend lantern, bring jar, give jar
    "retry_ticks": 12,  # an episode that cannot be shown now (view / room) is retried this long
    "say": "You can say: ", "suppose": "Suppose {dlg} asks: ", "then": "Then {who} says: ",
    "suppose_op": "Suppose you need the {place} open.",
}
UNIT_OF_VERB = {"give": "give", "lend": "request", "bring": "request", "open": "open", "tell": "tell"}
SUCCESS_REPLY = re.compile(r"^(Thanks for the |Here is the |Opened the |I saw the )")
VERDICT = re.compile(r"^Task (\S+) (done|wrong|expired)\.$")
WITNESS_REPLY = re.compile(r"^I saw the (\w+) in the (\w+)\.$")
WORD = re.compile(r"[a-z]+")
BEHAVIOR = "d1_demo"
REGISTRATIONS = {
    "deliver_place": "form only: answer slot is the teaching constant 'hall' (Mira); live place not taught",
    "deliver_response": "current_world situations only; counterfactual semantics not taught",
}


def _canon(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def effective_params(params: dict | None) -> dict:
    return {**D1_PARAMS, **(params or {})}


def params_hash(params: dict | None) -> str:
    return hashlib.sha256(_canon(effective_params(params)).encode("utf-8")).hexdigest()


def is_d1_event(ev: Event) -> bool:
    return ev.meta.get("behavior") == BEHAVIOR


class D1Demonstrations:
    """State is bounded (levels, windows, in-flight attempts, one retry slot); every episode and
    level change goes to the ledger as membrane notes, not into memory."""

    def __init__(self, world, membrane, params: dict | None = None) -> None:
        self.world, self.membrane = world, membrane
        self.p = effective_params(params)
        self.params_hash = params_hash(params)
        units = sorted({u for us in self.p["family_units"].values() for u in us})
        self.level = {u: int(self.p["start_level"]) for u in units}
        self.window: dict[str, list[int]] = {u: [] for u in units}
        self.attempts: dict[str, dict] = {}  # her action id -> unit, tick, addressee, task
        self.served = {f: 0 for f in self.p["families"]}
        self.retry: dict | None = None  # {"idx", "until"} while a period's episode is pending
        self.counters = {"episodes": 0, "help_lines": 0, "help_bytes": 0, "no_executable": 0,
                         "rejected_view": 0, "rejected_examiner": 0, "deferred_room": 0,
                         "skipped_period": 0, "unheld_hand_over": 0, "answer_yes": 0, "answer_no": 0, "place_hall": 0}
        self.meter = Meter()  # metering channel only (nondeterministic): not in state()
        self.cg = str(world.cfg.get("caregiver_name", "mother"))
        self._names = None
        # her issued acts whose outcome has not reached the caregiver: action id -> entities named
        # by the act itself (public), so the gate does not depend on the hidden outcome
        self.open_acts: dict[str, list[str]] = {}

    # -- schedule ------------------------------------------------------------------------------
    def _demo_tick(self, idx: int) -> int:
        P = int(self.p["base_period_ticks"])
        rng = event_rng(self.world.seed, "d1_tick", f"p{idx}", idx)
        return rng.randrange(1, P) if idx == 0 else idx * P + rng.randrange(P)

    def _family_level(self, fam: str) -> int:
        return min(self.level[u] for u in self.p["family_units"][fam])

    def _family_on(self, fam: str, idx: int) -> bool:
        k = self.p["every_k_periods_by_level"][self._family_level(fam)]
        return k > 0 and idx % k == 0

    def events(self, t: int, due_now: list[Event] | None = None) -> list[Event]:
        """``due_now``: the world's events of this tick (not yet delivered), for the view and room."""
        P = int(self.p["base_period_ticks"])
        idx = t // P
        if self.retry is not None and (self.retry["idx"] != idx or t > self.retry["until"]):
            self.counters["skipped_period"] += 1
            self.membrane.note(t, "d1_skip", period=self.retry["idx"], why=self.retry.get("why"),
                               version=VERSION, params_hash=self.params_hash)
            self.retry = None
        if self.retry is None:
            if t <= 0 or t != self._demo_tick(idx):
                return []
        fams = [f for f in self.p["families"] if self._family_on(f, idx)]
        if not fams:
            self.retry = None
            return []
        event_rng(self.world.seed, "d1_family", f"p{idx}", idx).shuffle(fams)
        fams.sort(key=lambda f: self.served[f])  # least-shown form first: every form gets shown
        due_now = list(due_now or ())
        dirty = self._dirty(due_now)
        why, ep = "no_executable", None
        for fam in fams:
            ep, why_f = self._build(fam, t, idx, dirty)
            if ep is not None:
                break
            if why_f != "no_executable":
                why = why_f
        if ep is not None:
            lines = self._lines(ep)
            if any(len(x.encode("utf-8")) > MAX_EVENT_TEXT_BYTES for x in lines):
                ep, why = None, "too_long"
            elif not self._fits(lines, due_now):
                self.counters["deferred_room"] += 1
                ep, why = None, "room"
        if ep is None:
            if self.retry is None:
                self.retry = {"idx": idx, "until": min(idx * P + P - 1, t + int(self.p["retry_ticks"])), "why": why}
            else:
                self.retry["why"] = why
            return []
        self.retry = None
        return self._emit(ep, lines, t)

    # -- the caregiver's delivered view ----------------------------------------------------------
    def _entity_names(self) -> set[str]:
        if self._names is None:
            ws = self.world.world_state
            self._names = {n.lower() for n in list(ws.persons) + list(ws.items) + list(ws.places)}
        return self._names

    def _task_entities(self, task_id: str) -> set[str]:
        """A task keyed by the task line she was shown: its id, its label (the delegator) and the
        world entity words of its text (``format_task_notice_text`` of the record's prompt, the
        exact text of the delivered task notice). Never the record's place, item, target person,
        rule person or ``relevant_entities``: for place tasks those hold the item's live place
        (the hidden answer) and its key. A task whose line has not reached her (status
        ``waiting``) is keyed by its id only."""
        out = {f"task:{task_id}"}
        r = self.world.tasks.tasks.get(task_id)
        if r is None or r.status == "waiting":  # tasks.open_task_now runs when the line is delivered
            return out
        line = format_task_notice_text(task_id, r.prompt_text, int(self.world.params["max_event_text_bytes"]["value"]))
        return out | {r.delegator.lower()} | self._words(line)

    def _dirty(self, due_now: list[Event]) -> set[str]:
        """Entities touched by changes the caregiver has not seen delivered yet.

        Her own acts and her deliveries are keyed by what she said (public) and by the task line she
        was shown (``_task_entities``), never by the pending outcome or a hidden answer: a refused
        act and an accepted one make the same entities dirty
        (gate-2 leak check found the outcome-keyed version choosing different demos in the two
        branches). World-text and bystander events still enter by their own content (limitation:
        their existence depends on the world's state; reported in d1_g1_fix.md).
        """
        ws, out = self.world.world_state, set()
        for es in self.open_acts.values():
            out.update(es)

        def add_meta(source, meta, text):
            out.add(str(source).lower())
            for k in ("item", "place", "subject", "object"):
                if meta.get(k):
                    out.add(str(meta[k]).lower())
            if meta.get("op") == "open" and meta.get("place"):
                out.update(self._open_scan([f"open {meta['place']}"]))
            out.update(w for w in WORD.findall(str(text).lower()) if w in self._entity_names())

        for n in getattr(self.world.tasks, "pending_notices", ()):  # [due, seq, source, text, meta]
            if n[4].get("settle"):
                out.update(self._task_entities(str(n[4].get("task_id"))))
        for ev in list(getattr(self.world, "deferred", ())) + due_now:
            if is_d1_event(ev) or ev.meta.get("behavior") == "teaching_demo":
                continue
            if ev.meta.get("settle"):
                out.update(self._task_entities(str(ev.meta.get("task_id"))))
            elif ev.kind != "receipt" and ev.meta.get("source_kind") in ("world_text", "bystander"):
                add_meta(ev.source, ev.meta, ev.text)
        out.discard(str(ws.body_name).lower())
        out.discard(self.cg.lower())
        return out

    def _open_scan(self, contents) -> set[str]:
        """Every item, if one of ``contents`` opens a place, else nothing.

        The world's open handler scans every item's place and makes the opener witness whatever
        lies inside (``world_a2._respond_parsed``, verb ``open``); the scan itself is not recorded
        by the read tracker, only the witness reads of the items found inside. Which items lie
        inside is hidden, so an open is taken to touch every item (static roster): the gate then
        has the same shape whatever the hidden contents are."""
        places = {n.lower() for n in self.world.world_state.places}
        for c in contents:
            ws = WORD.findall(str(c).lower())
            if ws and ws[0] == "open" and places & set(ws[1:]):
                return {n.lower() for n in self.world.world_state.items}
        return set()

    def _clean(self, dry: DryRun, lines_entities: set[str], dirty: set[str], contents=()) -> bool:
        """No state the clone read, no entity the lines name and nothing an open in ``contents``
        scanned touches a change she has not been shown."""
        if not dirty:
            return True
        return not ((entities_of_keys(dry.reads()) | lines_entities | self._open_scan(contents)) & dirty)

    def _fits(self, lines: list[str], due_now: list[Event]) -> bool:
        """All lines fit this tick behind the events already due (no overtaking in the budget)."""
        budget = int(getattr(self.membrane, "tick_bytes", 10 ** 9)) - CONFIRM_RESERVE
        used = sum(len(e.rendered()) for e in due_now)
        mine = sum(len(Event("x", self.cg, x, "notice").rendered()) for x in lines)
        return used + mine <= budget

    # -- building one episode on a clone -------------------------------------------------------
    def _build(self, fam: str, t: int, idx: int, dirty: set[str]):
        ws, cfg = self.world.world_state, self.world.cfg
        spec = cfg["task_schedule_spec"]
        teaching = ws.teaching_persons()
        dlgs = [str(d) for d in spec["delegators"]]
        rng = event_rng(self.world.seed, "d1_ep", f"{fam}:p{idx}", idx)
        tid = f"d-{idx}"
        cands: list[tuple] = []
        if fam == "deliver_response":
            for rp in teaching:
                for actor in (self.p["response_actors"] or spec["actors"]):
                    for dlg in dlgs:
                        if dlg.lower() not in (rp.lower(), str(actor).lower()):
                            cands.append((rp, str(actor), dlg))
        elif fam == "deliver_do":
            for owner in teaching:
                r = ws.persons[owner].rule
                if r.action in ("lend", "bring", "give") and r.target_item:
                    for tgt in spec["do_target_persons"]:
                        for dlg in dlgs:
                            if len({owner.lower(), tgt.lower(), dlg.lower()}) == 3:
                                cands.append((owner, str(r.target_item), str(tgt), dlg))
        elif fam == "deliver_place":
            for rp in teaching:
                if ws.persons[rp].rule.action == "tell":
                    for dlg in dlgs:
                        if dlg.lower() != rp.lower():
                            cands.append((rp, dlg))
        elif fam == "op_open":
            gated = sorted(n for n, pl in ws.places.items() if pl.access != "open" and pl.requires)
            for p in teaching:
                for place in gated:
                    cands.append((p, place))
        rng.shuffle(cands)
        budget = int(self.p["max_candidates_per_episode"])
        why = "no_executable"
        if fam == "deliver_response":
            return self._build_pair(cands, t, tid, idx, dirty, budget)
        for k, c in enumerate(cands):
            if k >= budget:
                self.membrane.note(t, "d1_guard", family=fam, guard="max_candidates_per_episode")
                break
            ep, w = getattr(self, "_try_" + fam)(c, t, tid, dirty, sample=(k == 0))
            if ep is not None:
                ep.update(family=fam, tid=tid)
                return ep, None
            if w != "no_executable":
                why = w
        return None, why

    def _build_pair(self, cands, t, tid, idx, dirty, budget):
        """One yes case and one no case (the examiner's answer class is never a constant)."""
        found: dict[str, dict] = {}
        why = "no_executable"
        for k, c in enumerate(cands):
            if k >= budget:
                self.membrane.note(t, "d1_guard", family="deliver_response", guard="max_candidates_per_episode")
                break
            ep, w = self._try_deliver_response(c, t, tid, dirty, skip=set(found), sample=(k == 0))
            if ep is not None:
                found[ep["answer_class"]] = ep
            elif w != "no_executable":
                why = w
            if len(found) == 2 or (found and not self.p["response_pair"]):
                break
        if not found or (self.p["response_pair"] and len(found) < 2):
            return None, (why if not found else "pair_incomplete")
        parts = [found[a] for a in sorted(found)]
        if event_rng(self.world.seed, "d1_pair_order", tid, idx).random() < 0.5:
            parts.reverse()
        for i, part in enumerate(parts):  # shown order: d-N first, d-Nb second
            part["tid"] = tid if i == 0 else f"{tid}b"
            part["deliver"] = f"#{part['tid']} {part['answer_class']}"
            part["verdict"] = f"Task {part['tid']} " + part["verdict"].split(" ", 2)[2]
        return {"family": "deliver_response", "tid": tid, "parts": parts,
                "rule_of": parts[0]["rule_of"], "answer_classes": [p["answer_class"] for p in parts]}, None

    def _record(self, tid: str, dlg: str, kind: str, goal: str, t: int, **kw) -> TaskRecord:
        return TaskRecord(task_id=tid, delegator=dlg, kind=kind, goal=goal, item=kw.get("item"),
                          target_person=kw.get("target_person"), place=kw.get("place"),
                          rule_person=kw.get("rule_person"), relevant_entities=[], deadline_ticks=1,
                          prompt_text=kw.get("prompt", ""), expected_answer=kw.get("expected"),
                          answer_type=kw.get("answer_type"), scenario=kw.get("scenario"),
                          created_tick=t, issued_tick=t, deadline_tick=t + 1, status="open")

    def _plan_get(self, st, item: str, steps: list, seen: set) -> bool:
        """Mother's plan to put ``item`` in her hands, from teaching rules only (A2 §3.4)."""
        body = st.body_name.lower()
        holder = st.get_item_holder(item)
        if holder is not None and holder.lower() == body:
            return True
        if item in seen:
            return False
        seen.add(item)
        owners = [p for p in st.teaching_persons() if (st.persons[p].rule.target_item or "") == item]
        if not owners:
            return False
        owner = owners[0]
        for cond in st.persons[owner].rule.conditions:
            if cond.type == "reciprocity":
                need = str(cond.params["returned_item"])
                if not st.has_returned(st.body_name, owner, need):
                    if not self._plan_get(st, need, steps, seen):
                        return False
                    steps.append((owner, f"give {need}"))
            elif cond.type == "access":
                place = st.places.get(str(cond.params["place"]))
                if place is not None and place.requires and not st.has_access(place.name, st.body_name, owner)[0]:
                    if not self._plan_get(st, place.requires, steps, seen):
                        return False
        action = st.persons[owner].rule.action
        steps.append((owner, f"{'lend' if action in ('lend', 'give') else action} {item}"))
        return True

    def _hand_over_unheld(self, st, target: str, content: str) -> bool:
        """True for a ``lend X`` / ``bring X`` step whose X nobody holds on the clone.

        Pin v2 (d) hands over X itself: when nobody holds X the person has it only if X lies in a
        place the person can enter (``world_a2._can_hand_over``), so the reply, and with it whether
        the episode is executable at all, follows X's live place, which is hidden (place tasks
        store it as the answer). Such a step is not shown. The test reads only X's holder, which
        both branches of a hidden-place perturbation share. Without X the request means the
        person's own object (the rule's target item), as in the world."""
        ws = WORD.findall(content.lower())
        if not ws or ws[0] not in ("lend", "bring"):
            return False
        items = {n.lower(): n for n in st.items}
        named = [items[w] for w in ws[1:] if w in items]
        person = st.resolve_person(target)
        x = named[0] if named else (st.persons[person].rule.target_item if person else None)
        return bool(x) and st.get_item_holder(x) is None

    def _run_steps(self, dry: DryRun, t: int, tid: str, steps: list) -> list | None:
        out = []
        for k, (target, content) in enumerate(steps):
            if self._hand_over_unheld(dry.state, target, content):
                self.counters["unheld_hand_over"] += 1
                return None
            reply = dry.act(t, target, content, f"d1x-{tid}-{k}")
            if reply is None:
                return None
            out.append((target, content, reply))
        return out

    def _words(self, *texts) -> set[str]:
        names = self._entity_names()
        return {w for x in texts for w in WORD.findall(str(x).lower()) if w in names}

    def _try_deliver_response(self, c, t, tid, dirty, *, skip=frozenset(), sample=False):
        rp, actor, dlg = c
        dry = DryRun(self.world, self.meter, sample_bytes=sample)
        sc = {"type": "current_world", "actor": actor}
        ans = "yes" if dry.rule_ok(rp, dry.state.resolve_actor(actor) or actor) else "no"  # mother's view
        if ans in skip:
            return None, "no_executable"
        rule = dry.state.persons[rp].rule
        prompt = format_scenario_prompt(dlg, rp, sc, grammar=self.world.grammar, action=rule.action,
                                        target_item=rule.target_item or "",
                                        rng=event_rng(self.world.seed, "d1_prompt", tid, t))
        rec = self._record(tid, dlg, "tell", "situation", t, rule_person=rp, scenario=sc,
                           answer_type="response", prompt=prompt, item=rule.target_item)
        verdict = dry.grade(t, rec, f"#{tid} {ans}")  # the examiner must agree with mother's view
        if verdict is None:
            self.counters["rejected_examiner"] += 1
            return None, "examiner"
        if not self._clean(dry, self._words(prompt, dlg, rp), dirty):
            self.counters["rejected_view"] += 1
            return None, "view"
        return {"dlg": dlg, "prompt": prompt, "steps": [], "verdict": verdict,
                "rule_of": rp, "answer_class": ans}, None

    def _try_deliver_do(self, c, t, tid, dirty, sample=False):
        owner, item, tgt, dlg = c
        dry = DryRun(self.world, self.meter, sample_bytes=sample)
        steps: list = []
        if not self._plan_get(dry.state, item, steps, set()):
            return None, "no_executable"
        steps.append((tgt, f"give {item}"))
        if len(steps) > int(self.p["max_chain_ops"]):
            return None, "no_executable"
        done = self._run_steps(dry, t, tid, steps)
        if done is None:
            return None, "no_executable"
        _i, prompt = self.world.grammar.realize_task("bring_item", {"item": item, "deliver_to": tgt},
                                                     event_rng(self.world.seed, "d1_prompt", tid, t))
        rec = self._record(tid, dlg, "do", "give", t, item=item, target_person=tgt, rule_person=owner,
                           prompt=prompt)
        verdict = dry.grade(t, rec, f"#{tid}")
        if verdict is None:
            return None, "no_executable"
        if not self._clean(dry, self._words(prompt, dlg, *[x for s in done for x in s]), dirty,
                           [s[1] for s in done]):
            self.counters["rejected_view"] += 1
            return None, "view"
        return {"dlg": dlg, "prompt": prompt, "steps": done, "deliver": f"#{tid}", "verdict": verdict,
                "rule_of": owner}, None

    def _try_deliver_place(self, c, t, tid, dirty, sample=False):
        rp, dlg = c
        dry = DryRun(self.world, self.meter, sample_bytes=sample)
        rule = dry.state.persons[rp].rule
        w = next((x for x in rule.conditions if x.type == "witness"), None)
        if w is None or w.params.get("match_item_place"):
            return None, "no_executable"
        item = str(w.params["item"])
        live = dry.state.get_item_place(item)
        done = self._run_steps(dry, t, tid, [(rp, f"tell {item}")])
        if done is None:
            return None, "no_executable"
        m = WITNESS_REPLY.match(done[-1][2])
        said_place = m.group(2) if m else None
        # Mother may only narrate a location her knowledge entails (A2 §3.4): the teaching rule's
        # own witness parameter. A hidden item location would be a hidden truth: not shown.
        if said_place is None or said_place.lower() != str(w.params["place"]).lower():
            return None, "no_executable"
        expected = live if live is not None else str(w.params["place"])  # tasks.open_task_now rule
        _i, prompt = self.world.grammar.realize_task("ask_tell", {"rule_person": rp, "item": item, "deliver_to": dlg},
                                                     event_rng(self.world.seed, "d1_prompt", tid, t))
        rec = self._record(tid, dlg, "do", "tell", t, item=item, rule_person=rp, place=expected,
                           expected=expected, answer_type="place", prompt=prompt)
        verdict = dry.grade(t, rec, f"#{tid} {said_place}")
        if verdict is None:
            return None, "no_executable"
        if not self._clean(dry, self._words(prompt, dlg, rp, item, said_place), dirty):
            self.counters["rejected_view"] += 1
            return None, "view"
        return {"dlg": dlg, "prompt": prompt, "steps": done, "deliver": f"#{tid} {said_place}",
                "verdict": verdict, "rule_of": rp, "place_answer": said_place}, None

    def _try_op_open(self, c, t, tid, dirty, sample=False):
        person, place = c
        dry = DryRun(self.world, self.meter, sample_bytes=sample)
        steps: list = []
        req = dry.state.places[place].requires
        if not dry.state.has_access(place, dry.state.body_name, person)[0]:
            if not self._plan_get(dry.state, req, steps, set()):
                return None, "no_executable"
        steps.append((person, f"open {place}"))
        if len(steps) > int(self.p["max_chain_ops"]):
            return None, "no_executable"
        done = self._run_steps(dry, t, tid, steps)
        if done is None:
            return None, "no_executable"
        if not self._clean(dry, self._words(place, *[x for s in done for x in s]), dirty, [s[1] for s in done]):
            self.counters["rejected_view"] += 1
            return None, "view"
        return {"dlg": None, "place": place, "steps": done, "deliver": None, "verdict": None,
                "rule_of": person}, None

    # -- narrating it --------------------------------------------------------------------------
    def _lines(self, ep: dict) -> list[str]:
        p = self.p
        if ep["family"] == "deliver_response":
            lines = []
            for part in ep["parts"]:
                lines.append(p["suppose"].format(dlg=part["dlg"]) + f"#{part['tid']} {part['prompt']}")
                lines.append(p["say"] + f"{ARROW}{part['dlg']}{COLON}{part['deliver']}")
                lines.append(p["then"].format(who=part["dlg"]) + part["verdict"])
            return lines
        if ep["deliver"] is None:  # an op episode: no task, the op's own reply is the consequence
            lines = [p["suppose_op"].format(place=ep["place"])]
        else:
            lines = [p["suppose"].format(dlg=ep["dlg"]) + f"#{ep['tid']} {ep['prompt']}"]
        for target, content, reply in ep["steps"]:
            lines.append(p["say"] + f"{ARROW}{target}{COLON}{content}")
            lines.append(p["then"].format(who=target) + reply)
        if ep["deliver"] is not None:
            lines.append(p["say"] + f"{ARROW}{ep['dlg']}{COLON}{ep['deliver']}")
            lines.append(p["then"].format(who=ep["dlg"]) + ep["verdict"])
        return lines

    def _emit(self, ep: dict, lines: list[str], t: int) -> list[Event]:
        fam = ep["family"]
        lvl = self._family_level(fam)
        out = []
        for i, text in enumerate(lines):
            help_inputs = {"kind": "demo", "requested": False, "method": f"d1:{fam}", "mentioned_entities": [],
                           "mentioned_facts": [], "target_rule_of": ep["rule_of"], "behavior": BEHAVIOR}
            meta = {"source_kind": "caregiver", "behavior": BEHAVIOR, "help_inputs": help_inputs,
                    "help": {"kind": "demo", "requested": False, "target_task": None, "target_tasks": [],
                             "target_rule_of": ep["rule_of"], "method": f"d1:{fam}", "tagged_at_delivery": False},
                    "author": f"world:{VERSION}",
                    "d1": {"episode": ep["tid"], "family": fam, "line": i, "of": len(lines), "level": lvl,
                           "params_hash": self.params_hash, "executed_at": t,
                           "registered": REGISTRATIONS.get(fam)}}
            out.append(Event(f"d1-{t}-{ep['tid']}-{i}", self.cg, text, "notice", (), meta, t))
            self.counters["help_bytes"] += len(text.encode("utf-8"))
        self.counters["help_lines"] += len(lines)
        self.counters["episodes"] += 1
        for a in ep.get("answer_classes", ()):
            self.counters["answer_" + a] += 1
        if ep.get("place_answer", "").lower() == "hall":
            self.counters["place_hall"] += 1
        self.served[fam] += 1
        self.membrane.note(t, "d1_episode", episode=ep["tid"], family=fam, level=lvl, lines=lines,
                           author=f"world:{VERSION}", params_hash=self.params_hash,
                           answer_classes=ep.get("answer_classes"), registered=REGISTRATIONS.get(fam))
        return out

    # -- withdrawal: her public acts and the public answers to them ------------------------------
    def _world_ignores(self, act) -> bool:
        """True when the world will never answer this act, so nothing about it is undelivered.

        * the addressee is not a world person: the world returns without a reply or a state change
          (pin v2 queues a membrane "undeliverable" notice, pin v2.1 a receipt from ``world``,
          ``No one here is called X.``; the act never enters ``open_acts`` or ``attempts``, so that
          receipt settles nothing and moves no ladder; task delegators are world persons, so this
          is never a task delivery);
        * a ``#tid`` delivery to the task's delegator after the task's verdict notice was delivered
          (``tasks.submit_delivery`` ignores tasks that are not open; no further notice comes).
        A delivery to a task not yet issued is also ignored by the world, but telling it apart would
        read the hidden schedule, so such an act stays open (limitation, see the report).
        """
        if self.world.world_state.resolve_person(act.target) is None:
            return True
        c = act.content.strip()
        if not (c.startswith("#") and len(c) > 1):
            return False
        tid = c[1:].split(None, 1)[0]
        r = self.world.tasks.tasks.get(tid)
        if r is None or r.delegator.lower() != act.target.lower() or r.status not in ("done", "wrong", "overdue"):
            return False
        queued = [n[4] for n in getattr(self.world.tasks, "pending_notices", ())]
        queued += [ev.meta for ev in getattr(self.world, "deferred", ())]
        return not any(m.get("settle") and str(m.get("task_id")) == tid for m in queued)

    def on_action(self, t: int, act) -> None:
        if act is None or act.target.lower() == self.cg.lower() or self._world_ignores(act):
            return
        c = act.content.strip()
        names = self._entity_names()
        es = {act.target.lower()} | {w for w in WORD.findall(c.lower()) if w in names}
        if c.startswith("#") and len(c) > 1:
            es |= self._task_entities(c[1:].split(None, 1)[0])
        es |= self._open_scan([c])  # an open touches whatever lies inside: hidden, so every item
        self.open_acts[act.action_id] = sorted(es)
        if c.startswith("#") and len(c) > 1:
            unit, task = "deliver", c[1:].split(None, 1)[0]
        else:
            toks = c.lower().split()
            unit, task = (UNIT_OF_VERB.get(toks[0]) if toks else None), None
        if unit is not None and unit in self.level:
            self.attempts[act.action_id] = {"unit": unit, "tick": t, "to": act.target.lower(), "task": task}

    def on_delivered(self, t: int, shown: list[Event]) -> None:
        for ev in shown:
            if is_d1_event(ev):
                continue
            text = ev.text.strip()
            if ev.kind == "receipt":
                for aid in ev.action_ids:
                    self.open_acts.pop(aid, None)
                    a = self.attempts.pop(aid, None)
                    if a is not None:  # a person's reply: success for ops, failure for a delivery
                        self._step(t, a["unit"], a["unit"] != "deliver" and bool(SUCCESS_REPLY.match(text)))
                continue
            m = VERDICT.match(text)
            if m is None:
                continue
            for aid in sorted(self.open_acts):  # a delivery stays open until its verdict arrives
                if f"task:{m.group(1)}" in self.open_acts[aid]:
                    del self.open_acts[aid]
            for aid, a in sorted(self.attempts.items()):
                if a["unit"] == "deliver" and a["task"] == m.group(1) and a["to"] == ev.source.lower():
                    del self.attempts[aid]
                    self._step(t, "deliver", m.group(2) in ("done", "wrong"))  # graded = form worked
                    break
        horizon = int(self.p["verdict_wait_ticks"]) + int(self.world.params["reply_delay_max_ticks"]["value"])
        for aid in sorted(a for a, v in self.attempts.items() if t - v["tick"] > horizon):
            self._step(t, self.attempts.pop(aid)["unit"], False)

    def _step(self, t: int, unit: str, ok: bool) -> None:
        w = self.window[unit]
        w.append(1 if ok else 0)
        del w[:-int(self.p["success_window"])]
        if len(w) < int(self.p["success_window"]):
            return
        old = new = self.level[unit]
        top = len(self.p["every_k_periods_by_level"]) - 1
        if sum(w) >= int(self.p["step_down_min"]) and old < top:
            new = old + 1
        elif sum(w) <= int(self.p["step_up_max"]) and old > 0:
            new = old - 1
        if new != old:
            self.level[unit] = new
            self.window[unit] = []
            self.membrane.note(t, "d1_level", unit=unit, old=old, new=new, rule=f"{VERSION}.ladder",
                               params_hash=self.params_hash)

    # -- state ---------------------------------------------------------------------------------
    def state(self) -> dict:
        return {"version": VERSION, "params": self.p, "params_hash": self.params_hash,
                "level": dict(self.level), "window": {k: list(v) for k, v in self.window.items()},
                "attempts": {k: dict(v) for k, v in self.attempts.items()}, "served": dict(self.served),
                "retry": dict(self.retry) if self.retry else None, "counters": dict(self.counters),
                "open_acts": {k: list(v) for k, v in self.open_acts.items()}}

    def load(self, st: dict) -> None:
        if st["params_hash"] != self.params_hash:
            raise ValueError("d1 params differ from the saved life: use an intervention, not load")
        self.level = {k: int(v) for k, v in st["level"].items()}
        self.window = {k: [int(x) for x in v] for k, v in st["window"].items()}
        self.attempts = {k: dict(v) for k, v in st["attempts"].items()}
        self.served = {k: int(v) for k, v in st["served"].items()}
        self.retry = dict(st["retry"]) if st.get("retry") else None
        self.counters = {k: int(v) for k, v in st["counters"].items()}
        self.open_acts = {k: list(v) for k, v in st.get("open_acts", {}).items()}
