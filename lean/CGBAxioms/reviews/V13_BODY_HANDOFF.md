# V13 freeze: choice, weights and the body boundary

This closes the reference research sequence; it is not an active-body change.
No checkpoint, parameters, optimizer, memory, RNG or world offset was modified.

## Reproduce

From lean/CGBAxioms:

    python reviews/v13_body/run.py ../..
    lake build
    lake env lean reviews/v13_shadow_audit.lean

The offline choice tests use the repository's two real README payloads and
simulated intent, catalogue availability, and human replies. No human receives
a question. An exact finite decision tree compares read operations, an intent
question, a proven answer, and deferral. Answer requires both one remaining
intended source and an actual payload under that source's receipt. Costs and
world probabilities are explicit experimental inputs, not learned preferences
or measured human effort.

Across 152 world outcomes in 64 scenario-price combinations, hybrid policy
completed 96, tools-only 56, ask-first 104. It asked 60 times vs 152. Its lower
priced loss includes the imposed deferral penalty and is not an equal-coverage
headline. Raising the same deferral penalty in both arms gives an equal-quality
check: both finish the same 52 of 76 worlds; hybrid asks 36 vs 76, weighted
interaction units about 139.36 vs 293.71. The stronger ask-first arm can still
finish more when deferral is cheaper, so outcome quality must remain visible.

A two-layer integer threshold network exactly compiles the program over the
enumerated finite configurations: 1,680 matched states, 64 unknown signatures
deferred, largest tested hidden layer 40 exact-match units. This is not model
training, compression, or proof of extrapolation. A mask/stale/receipt gate
remains after the proposer, regardless of whether the proposer is program or
weights. The proof covers exact matching for a threshold unit and generic
scope/budget/receipt properties of the shadow gate, not universal equivalence
between existing GDN weights and arbitrary programs.

## Future body admission, narrow and reversible

Source anchors verified against the published V10 base 9a95386, not against
an assumed latest local body checkout:

1. **Pre-action, read-only.** The current proposal construction around
   scripts/ib_local/event_world_runtime.py:prepare_proposal_contact and
   scripts/ib_local/navigation_joint_cycle.py:_select_contact_draft already
   has candidate recipients, actions, relation identity/version, forecasts
   and the present selected action. Feed a detached plain-data view to
   body_port.Frame. In shadow mode only append diagnostics to an independent
   log: never alter logits, add candidates, consume RNG, or send questions.
   Do not interpret latent beliefs as approval or attach a live tool handler.
2. **Run-time guard (later opt-in, not implemented).** Have the runtime issue
   versioned capability offers and budget at the current world snapshot.
   Re-read both at dispatch; reject stale choices, duplicates, absent
   capabilities, exhausted budgets, and invalid proposal data. The present
   adapter admits to shadow read, shadow question draft, or shadow answer
   draft only, and rejects live mode. No replacement for existing approvals.
3. **Post-action.** At scripts/ib_local/world_learning_cycle.py:world_cycle_step
   near the existing actual read/response settlement and
   scripts/ib_local/causal_use_value.py:begin/settle, join a genuine existing
   host receipt with the issue's session, version, offer key, scope and unique
   nonce. Simulated branches and stale/mismatched/duplicate receipts cannot
   become causal facts, consume real evidence, or pay policy credit. The
   reference gate remembers accepted nonces but does not train or write facts.
   Reuse the body's settlement rather than duplicating its update path.

### Admission tests before enabling any live dispatch

- Replay from a copied checkpoint with identical source stream/seeds. Shadow
  off vs on must leave emitted bytes, recipient choices, S/P, weights,
  optimizer, RNG, world cursor, experience and pending actual credit identical;
  diagnostics may differ. Include reload and an interrupted/pending receipt.
- Test registered read-only resource on a research fork with external dispatch
  disabled, then permit only that port. Unfamiliar schema or stale budget must
  defer. Questions remain drafts until separately authorized through the
  existing person/communication path. Leave an independent reset/revert.
- Only after these pass, compare an actually deployed program proposer and
  weight-based proposer against the same existing decision baseline, at
  equal success and practical budget. Count discovery, inference/planning,
  tool time, consumed tokens, human interruptions, reopens, and actual
  settlement. Measure on held-out situations before making weights the
  default proposer or feeding the resulting delayed credit into the body.

The project can stop adding abstract layers here. The next gate is the
instrumented shadow replay on a real research checkpoint. The packaged adapter
and formal model have not yet been connected to that process.
