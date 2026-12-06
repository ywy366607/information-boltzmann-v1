import CGBAxioms.GenerativeCausalDomain.V1C_OmegaQBSAndCertifiedExec

/-!
# Restricted execution (T3, T5, B8, B11, B12)

The old `OpStepMachine` certifies costs *relative to supplied primitives*, but
arbitrary init/step/readout can compute for free. This module exhibits the loophole
and gives a genuinely restricted, fixed-syntax query evaluator. Its only access
to an unknown input bit is a charged branch operation. This is a query-complexity
model, not a universal bit-time machine. Candidate source: compile before merge.
-/
noncomputable section
namespace CGB.GenerativeCausalDomain

/-- An empty trace can still return an arbitrary known mathematical function
if initialization is unconstrained. This is a countermodel, not an approved machine. -/
def freeInitCountermodel {X : Type} (f : X → Bool) : OpStepMachine Unit X Bool where
  State := Bool
  initState := f
  step _ s := s
  opCost _ := 1
  opCost_nonneg _ := zero_le_one
  run x := ⟨f x, LegalTrace.halt⟩
  readout s := ExecOutcome.completed (NoiseDist.dirac s)

theorem freeInitCountermodel_zero {X : Type} (f : X → Bool) (x : X) :
    let M := (freeInitCountermodel f).toExecMachine
    M.costOn x = 0 ∧ M.readout (M.run x) = ExecOutcome.completed (NoiseDist.dirac (f x)) := by
  constructor <;> rfl

namespace QueryTree

/-- A recorded execution exposes only queried coordinates and their returned bits.
`none` is budget exhaustion; it is not a Boolean guess. -/
structure BudgetRun (n : Nat) where
  result : Option Bool
  reads : List (Fin n × Bool)

/-- Fixed syntax evaluator. The program is chosen independently of the hidden
input; fuel is charged before every input query. No arbitrary init/readout hook. -/
def runBudget {n : Nat} : Nat → QueryTree n → (Fin n → Bool) → BudgetRun n
  | _, .leaf a, _ => ⟨some a, []⟩
  | 0, .branch _ _ _, _ => ⟨none, []⟩
  | k + 1, .branch i l r, b =>
      let bit := b i
      let out := runBudget k (if bit then r else l) b
      ⟨out.result, (i, bit) :: out.reads⟩

/-- Cost is generated from the actual read trace, not a supplied number. -/
theorem runBudget_cost_le {n : Nat} (fuel : Nat) (t : QueryTree n) (b : Fin n → Bool) :
    (runBudget fuel t b).reads.length ≤ fuel := by
  induction fuel generalizing t with
  | zero => cases t <;> simp [runBudget]
  | succ k ih =>
      cases t with
      | leaf a => simp [runBudget]
      | branch i l r =>
          cases hb : b i
          · simpa [runBudget, hb] using Nat.succ_le_succ (ih l)
          · simpa [runBudget, hb] using Nat.succ_le_succ (ih r)

/-- No zero-fuel branch has permission to read even one hidden input bit. -/
theorem runBudget_zero_branch {n : Nat} (i : Fin n) (l r : QueryTree n)
    (b : Fin n → Bool) :
    runBudget 0 (.branch i l r) b = ⟨none, []⟩ := rfl

/-- If the restricted evaluator completes, its answer is the tree's semantics. -/
theorem runBudget_completed_sound {n : Nat} (fuel : Nat) (t : QueryTree n)
    (b : Fin n → Bool) (a : Bool) (h : (runBudget fuel t b).result = some a) :
    t.eval b = a := by
  induction fuel generalizing t with
  | zero =>
      cases t with
      | leaf v => simpa [runBudget, eval] using h
      | branch i l r => simp [runBudget] at h
  | succ k ih =>
      cases t with
      | leaf v => simpa [runBudget, eval] using h
      | branch i l r =>
          cases hb : b i
          · simp [runBudget, hb] at h
            simpa [eval, hb] using ih l h
          · simp [runBudget, hb] at h
            simpa [eval, hb] using ih r h

/-- When fuel is at least the maximum query depth, no exhaustion is possible. -/
theorem runBudget_sufficient {n : Nat} (t : QueryTree n) (b : Fin n → Bool)
    (fuel : Nat) (h : t.depth ≤ fuel) :
    (runBudget fuel t b).result = some (t.eval b) := by
  induction t generalizing fuel with
  | leaf a => cases fuel <;> rfl
  | branch i l r ihL ihR =>
      cases fuel with
      | zero => simp [depth] at h
      | succ k =>
          have hm : max l.depth r.depth ≤ k := Nat.le_of_succ_le_succ h
          cases hb : b i
          · simpa [runBudget, eval, hb] using ihL k (le_trans (le_max_left _ _) hm)
          · simpa [runBudget, eval, hb] using ihR k (le_trans (le_max_right _ _) hm)

/-- Input access is causal: agreement on the actually read coordinates preserves
both the complete trace and the result, even when execution exhausts fuel. -/
theorem runBudget_agree_reads {n : Nat} (fuel : Nat) (t : QueryTree n)
    (b c : Fin n → Bool)
    (h : ∀ p ∈ (runBudget fuel t b).reads, c p.1 = p.2) :
    runBudget fuel t c = runBudget fuel t b := by
  induction fuel generalizing t with
  | zero => cases t <;> rfl
  | succ k ih =>
      cases t with
      | leaf a => rfl
      | branch i l r =>
          have hi : c i = b i := h (i, b i) (by simp [runBudget])
          cases hb : b i
          · have hc : c i = false := hi.trans hb
            have hr : runBudget k l c = runBudget k l b := by
              apply ih l
              intro p hp
              apply h p
              simp [runBudget, hb, hp]
            simp [runBudget, hb, hc, hr]
          · have hc : c i = true := hi.trans hb
            have hr : runBudget k r c = runBudget k r b := by
              apply ih r
              intro p hp
              apply h p
              simp [runBudget, hb, hp]
            simp [runBudget, hb, hc, hr]

end QueryTree
end CGB.GenerativeCausalDomain
