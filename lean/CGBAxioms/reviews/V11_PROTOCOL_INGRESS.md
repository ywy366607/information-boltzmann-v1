# V11 experiment: learn a protocol, then negotiate a new convention

This is an isolated test on the V10 base, not a live-body deployment.

## Reproduce

From `lean/CGBAxioms` (Python 3.10+ standard library, pinned Lean toolchain):

```sh
python reviews/v11_protocol/run.py ../..
lake build
lake env lean reviews/v11_protocol_audit.lean
lake env lean --run reviews/v11_learned_protocol_replay.lean
```

Python generates its report and Lean table fixture alongside the runner. The
checked-in Lean replay embeds the emitted learned table and independently
labeled, fixed-seed test traces. It does not require calling Python at runtime.

## Learner and measurement

- Receives only opaque permitted symbols and a factory for fresh read-only
  sessions. It builds an observation table, refines distinguishers and proposes
  typed transition data. When a faster witness is available, the ordered tests
  pick a short first mismatch. No transition template, fixture identity,
  hidden state or privileged equivalence oracle enters the learner.
- The meter charges each session and every action replayed; cache hits and
  independent audit runs are separately counted. A budget of one defers without
  guessing. Cost is not wall time or a proven improvement over alternatives.
- 25 generated transition systems, including one delayed distinction at five
  actions: independent product-state traversal found no counterexample after
  training. 6,400 additional exact held-out sequences (11–24 actions) passed.
  The independent audit can inspect fixture machines, the learner cannot.
- Three read-only sandbox wrappers around actual repository files (the root
  README, the Lean README and lake-manifest JSON) passed 9,840 bounded audit
  words plus 384 deeper held-out words. File contents and cursor rules are
  distinct. This is not inference of a real remote service API.
- Two targets with identical allowed observations cannot justify incompatible
  behavior beyond the allowed alphabet; the caller defers. An inconsistent
  observed replay fails the determinism check. Silent or rare drift is not ruled out.
- Lean proves every emitted-table compilation has the declared meaning and
  maps an unlisted action to zero weight. The acquired table was registered via
  the existing V10 typed registry; 64 separately labeled traces passed. Lean
  also checks the same-transcript non-identifiability lemma. It does not certify
  the Python learner or negotiation engine universally.

## Negotiation

Given a known intersection of typed meanings, two sandbox participants
synthesize fresh session-specific names and install the interpreted contract
via offer, accept, commit, acknowledgement. The sender does not use the
contract before receiving matching acknowledgement. A receiver can be installed
while the sender is still waiting if the acknowledgement is dropped. This is
neither simultaneous activation nor guaranteed progress under arbitrary loss.

Across all 16,807 length-five fault schedules from the test alphabet
(delivery, drop, duplicate, delayed reply, late reply, stale tag and corrupted
tag), 8,224 activated and 8,583 waited. The checks found no sender active without
the exact receiver contract, no duplicate installation, and no wrong binding.
A session digest is not peer authentication. Both sides already understand
the bootstrap conversation and advertised typed goals; the result does not
emerge from totally unshared symbols or adversarial channels.

Default build: 7,504 jobs. Audit: four V11 declarations, standard axioms only.
