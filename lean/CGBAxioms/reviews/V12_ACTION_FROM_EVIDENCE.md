# V12: action needs only task-relevant protocol evidence

From lean/CGBAxioms:

    python reviews/v12_action/run.py ../..
    lake build
    lake env lean reviews/v12_goal_tool_audit.lean
    lake env lean --run reviews/v12_compiled_policy_replay.lean

Actual payloads are from the root README, Lean README and Lake manifest.
Sessions are local read-only wrappers with private cursors, not remote services.

The planner tracks possible protocol/state pairs, charges for each actual action
or session opening, and selects a bounded contingent policy within a declared
48-variant grammar. No target ID is available. Action rejection, budget and
observed-payload success are enforced at runtime. A contradictory observation
can hand back to V11 inside the same budget. Undetected drift is not ruled out.

Baseline V11 has the same allowed symbols, goals and meter, and may stop at
the first goal hit while discovering the protocol. It does not know the
48-variant grammar. A separate equal-prior fixed-script control checks all
unconditional action words up to length eight; none certifies any whole-family
goal. This is not a claim about longer unconditional scripts.

Across 3 files × 48 variants × 3 goals:
- Compiled goal policy, online goal policy, and early-stop V11: 432/432 each.
- Compiled policy vs V11: 2,436 vs 16,560 paid actions plus session openings.
  Medians 6 vs 33.5. Paired outcomes 396 wins, 36 ties, 0 losses.
- Graph nodes: 19/36/48. Compiled and online traces match in every episode.
  Reported machine-local timing includes separate initial planning; I/O savings
  are not a universal speedup and omit the cost of acquiring the grammar.
- Unmodeled handshake: mismatch at cost 2, V11 completes at total cost 106.
- Lean default build: 7,506 jobs; three audited declarations. There are 144
  typed ABI replays within the per-goal bounds. Generic proofs certify
  executor scope, remaining action budget and actual observed success, not
  the Python optimizer or the validity of the prior on arbitrary services.

The emitter generates the frozen Lean data prefix; the typed replay uses the
existing V11 table compiler and V10 capability registry.
