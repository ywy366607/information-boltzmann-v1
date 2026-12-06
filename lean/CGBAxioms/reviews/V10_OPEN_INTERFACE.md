# Mengli V10: open capability interfaces

V10 adds typed interface synthesis and program migration to the V1E/V8/V9 integration.

- Object identity and capability names are separate. Registration leaves all disjoint calls unchanged; a missing object or a wrong type does not execute its provider.
- A typed grammar combines accessible primitives at a supplied depth. Evidence selects the cheapest compatible field combination in that candidate space. With a cap, enumeration is complete within that cap; no feasible explanation means defer.
- The selected layout generates a legacy projection and a typed predictor. The old result is preserved in all environments. The predictor fits supplied observations and emits zero weight for unknown observation keys.
- Simultaneous capture-avoiding rewrites cover the whole V8 term grammar. Input and result adapters compose across products, arrows and effects while preserving the declared round trip and shared-scenario weights. Synthesized law objects use the existing V5 recursive domain and V4 statistical semantics.

## Reproduce

From `lean/CGBAxioms`:

```sh
lake build
lake env lean reviews/v10_open_interface_audit.lean
lake env lean --run reviews/v10_readonly_file_ingress.lean ../..
```

The reference run used the unchanged files at parent commit
`a14da2875d5fbaa86e633b1ba264cba55f532efc` and the pinned Lean toolchain.
The default build passed 7,502 jobs; 50 audited declarations had no added axioms or
`sorryAx`. The audit also runs the 2,048-object and bounded search checks.

The read-only test reads three real repository files at run time: the main README,
the Lean README and Lake's JSON manifest. A single old client reads newly
registered documents without edits. The old line-length port maps a blank line
and a missing line to the same value. Training uses only those two measured
cases from the root README. V10 needs one new observation to resolve the ambiguity,
then adds a status capability without replacing the old length capability.
It distinguishes blanks and missing lines on the two untouched objects as well.
The run checked 250 present and out-of-range queries, with no change to old
answers; a wholly unregistered object still has no result. If a future edit
removes all blank lines from either README, the fixture explicitly rejects that
input rather than reporting that it verified the ambiguity.

This is an isolated local-file ingress test, not a deployment of the live body.
The trusted host supplies line presence as a primitive; no unrestricted protocol
inference, causal generalization from arbitrary observations, network access,
or file writes are assumed. The simple registry is not a production index.
