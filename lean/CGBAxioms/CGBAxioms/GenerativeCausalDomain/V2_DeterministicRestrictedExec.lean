import CGBAxioms.GenerativeCausalDomain.V1D_ChangeAlgebraAndLearning
import CGBAxioms.GenerativeCausalDomain.V1C_RestrictedExecution

/-! Candidate: make V1D's restricted machine a fixed policy, fuel-bounded
interpreter. The policy cannot inspect the input except via machine state.
Fuel counts steps, not arbitrary real-valued primitive charges. -/
noncomputable section
namespace CGB.GenerativeCausalDomain
namespace InputRestrictedMachine

structure RunRecord {Op Idx Val Y : Type*} [Fintype Y]
    (M : InputRestrictedMachine Op Idx Val Y) where
  terminal : M.State
  halted : Bool
  ops : List Op
  reads : List (Idx × Val)

/-- Only this function reads the current input, at the requested coordinate. -/
def readLog {Idx Val : Type*} (x : Idx → Val) : Option Idx → List (Idx × Val)
  | none => []
  | some i => [(i, x i)]

/-- A single fixed policy chooses an operation or halts using only the current
state. Exhaustion returns an incomplete record; no hidden read is performed. -/
def runFuel {Op Idx Val Y : Type*} [Fintype Y]
    (M : InputRestrictedMachine Op Idx Val Y) (next : M.State → Option Op)
    (x : Idx → Val) : Nat → M.State → RunRecord M
  | 0, s => ⟨s, (next s).isNone, [], []⟩
  | k + 1, s =>
    match next s with
    | none => ⟨s, true, [], []⟩
    | some op =>
      let q := M.queryAt s
      let r := runFuel M next x k (M.step op (Option.map x q) s)
      ⟨r.terminal, r.halted, op :: r.ops, readLog x q ++ r.reads⟩

/-- A bounded execution never exceeds its number of permitted primitive steps. -/
theorem runFuel_steps_le {Op Idx Val Y : Type*} [Fintype Y]
    (M : InputRestrictedMachine Op Idx Val Y) (next : M.State → Option Op)
    (x : Idx → Val) (k : Nat) (s : M.State) : (runFuel M next x k s).ops.length ≤ k := by
  induction k generalizing s with
  | zero => simp [runFuel]
  | succ k ih =>
    cases h : next s with
    | none => simp [runFuel, h]
    | some op =>
      simpa [runFuel, h] using Nat.succ_le_succ (ih (M.step op (Option.map x (M.queryAt s)) s))

/-- The trace of recorded input accesses is no longer than the trace of
primitive operations, since each step queries at most one index. -/
theorem runFuel_reads_le_steps {Op Idx Val Y : Type*} [Fintype Y]
    (M : InputRestrictedMachine Op Idx Val Y) (next : M.State → Option Op)
    (x : Idx → Val) (k : Nat) (s : M.State) :
    (runFuel M next x k s).reads.length ≤ (runFuel M next x k s).ops.length := by
  induction k generalizing s with
  | zero => simp [runFuel]
  | succ k ih =>
    cases hn : next s with
    | none => simp [runFuel, hn]
    | some op =>
      cases hq : M.queryAt s with
      | none =>
        have h := ih (M.step op none s)
        simp [runFuel, hn, hq, readLog] <;> omega
      | some i =>
        have h := ih (M.step op (some (x i)) s)
        simp [runFuel, hn, hq, readLog] <;> omega

/-- Unlike mere existence of a matching RestrictedTrace, the same FIXED policy
and budget actually choose the same steps and state on indistinguishable input.
This rules out an input-dependent external operation sequence in this model. -/
theorem runFuel_noninterference {Op Idx Val Y : Type*} [Fintype Y]
    (M : InputRestrictedMachine Op Idx Val Y) (next : M.State → Option Op)
    (x y : Idx → Val) (k : Nat) (s : M.State)
    (h : ∀ p ∈ (runFuel M next x k s).reads, y p.1 = p.2) :
    runFuel M next y k s = runFuel M next x k s := by
  induction k generalizing s with
  | zero => rfl
  | succ k ih =>
    cases hn : next s with
    | none => simp [runFuel, hn]
    | some op =>
      cases hq : M.queryAt s with
      | none =>
        have hr : runFuel M next y k (M.step op none s) = runFuel M next x k (M.step op none s) := by
          apply ih
          intro p hp
          apply h p
          simpa [runFuel, hn, hq, readLog] using hp
        simp [runFuel, hn, hq, readLog, hr]
      | some i =>
        have hi : y i = x i := h (i, x i) (by simp [runFuel, hn, hq, readLog])
        have hr : runFuel M next y k (M.step op (some (x i)) s) =
            runFuel M next x k (M.step op (some (x i)) s) := by
          apply ih
          intro p hp
          apply h p
          simp [runFuel, hn, hq, readLog, hp]
        simp [runFuel, hn, hq, readLog, hi, hr]

/-- The actual interpreter exposes completed readout only on policy halt. -/
def runOutcome {Op Idx Val Y : Type*} [Fintype Y]
    (M : InputRestrictedMachine Op Idx Val Y) (r : RunRecord M) : ExecOutcome Y :=
  if r.halted then M.readout r.terminal else ExecOutcome.exhausted

def runCost {Op Idx Val Y : Type*} [Fintype Y]
    (M : InputRestrictedMachine Op Idx Val Y) (r : RunRecord M) : ℝ :=
  (r.ops.map M.opCost).sum

/-- With a unit-or-higher charge for every primitive, no recorded read is free.
This still does not bound the complexity of implementing the primitive itself. -/
theorem list_cost_ge_length {Op : Type*} (c : Op → ℝ) (hc : ∀ op, 1 ≤ c op)
    (l : List Op) : (l.length : ℝ) ≤ (l.map c).sum := by
  induction l with
  | nil => simp
  | cons op l ih =>
    simp only [List.length_cons, Nat.cast_add, Nat.cast_one, List.map_cons, List.sum_cons]
    linarith [hc op]

 theorem runFuel_paid_reads {Op Idx Val Y : Type*} [Fintype Y]
    (M : InputRestrictedMachine Op Idx Val Y) (next : M.State → Option Op)
    (x : Idx → Val) (k : Nat) (s : M.State) (hc : ∀ op, 1 ≤ M.opCost op) :
    ((runFuel M next x k s).reads.length : ℝ) ≤ runCost M (runFuel M next x k s) := by
  have h : ((runFuel M next x k s).reads.length : ℝ) ≤
      ((runFuel M next x k s).ops.length : ℝ) := by
    exact_mod_cast runFuel_reads_le_steps M next x k s
  exact le_trans h (list_cost_ge_length M.opCost hc _)

end InputRestrictedMachine
end CGB.GenerativeCausalDomain
