import CGBAxioms.GenerativeCausalDomain.V1C_OmegaQBSAndCertifiedExec

/-!
# Factual-conditioned counterfactuals (T4, B6)

Independent review contribution based on fabf8fb. All structural mechanisms and
probability distributions are reused from Core and BlockA. This is a source
candidate; run Lean and audit before importing it into the production root.
-/
noncomputable section
open scoped BigOperators
namespace CGB.GenerativeCausalDomain

/-- The actual historical input and observed output, and the alternative input.
The original action and the alternative must refer to the same mechanism/context.
Event identity is metadata, not a proof that two events share exogenous noise. -/
structure FactualAlternative (X Y : Type*) where
  eventId : Nat
  factual : X
  observed : Y
  alternative : X

namespace FactualAlternative

def evidence {X Y Ω : Type*} [DecidableEq Y]
    (q : FactualAlternative X Y) (P : CausalProcess X Y Ω) (w : Ω) : Prop :=
  P.eval q.factual w = q.observed

instance evidenceDecidable {X Y Ω : Type*} [DecidableEq Y]
    (q : FactualAlternative X Y) (P : CausalProcess X Y Ω) :
    DecidablePred (q.evidence P) := fun w => inferInstanceAs
      (Decidable (P.eval q.factual w = q.observed))

end FactualAlternative

/-- Conditioning is performed on the actual evidence, not on the hypothetical
outcome. The positive-mass premise is explicit: impossible evidence is not silently
replaced by a prior or an arbitrary posterior. -/
def abductivePrediction {X Y Ω : Type*} [Fintype Ω] [Fintype Y] [DecidableEq Y]
    (μ : NoiseDist Ω) (P : CausalProcess X Y Ω) (q : FactualAlternative X Y)
    (h : 0 < μ.eventProb (q.evidence P)) : NoiseDist Y where
  prob := marg (μ.abduct (q.evidence P) h) P q.alternative
  nonneg := marg_nonneg _ _ _
  sum_one := marg_sum_one _ _ _

/-- General shared-context conditional prediction formula. The factual event may
be an entire verified history, not just one output. F and G may be different
mechanism versions, provided their input context is explicitly aligned. -/
theorem abducted_marg_eq_joint_ratio {X Y Ω : Type*} [Fintype Ω] [DecidableEq Y]
    (μ : NoiseDist Ω) (E : Ω → Prop) [DecidablePred E]
    (h : 0 < μ.eventProb E) (P : CausalProcess X Y Ω) (x : X) (y : Y) :
    marg (μ.abduct E h) P x y =
      μ.eventProb (fun w => E w ∧ P.eval x w = y) / μ.eventProb E := by
  calc
    marg (μ.abduct E h) P x y =
        ∑ w : Ω, if P.eval x w = y then
          (if E w then μ.prob w / μ.eventProb E else 0) else 0 := by
      simp only [marg, Finset.sum_filter, NoiseDist.abduct]
    _ = ∑ w : Ω, (if E w ∧ P.eval x w = y then μ.prob w else 0) /
        μ.eventProb E := by
      apply Finset.sum_congr rfl
      intro w _
      by_cases he : E w <;> by_cases hy : P.eval x w = y <;> simp [he, hy]
    _ = μ.eventProb (fun w => E w ∧ P.eval x w = y) / μ.eventProb E := by
      simp only [NoiseDist.eventProb, div_eq_mul_inv, ← Finset.sum_mul, Finset.sum_filter]

/-- Posterior support cannot contain an exogenous configuration that contradicts
verified factual evidence. -/
theorem abducted_support {Ω : Type*} [Fintype Ω] (μ : NoiseDist Ω)
    (E : Ω → Prop) [DecidablePred E] (h : 0 < μ.eventProb E)
    (w : Ω) (hw : ¬ E w) : (μ.abduct E h).prob w = 0 := by
  simp [NoiseDist.abduct, hw]

/-- Consistency: if the alternative action is exactly the historical action,
all other outcomes have posterior probability zero. No fresh noise is sampled. -/
theorem abductive_same_action_other_zero {X Y Ω : Type*}
    [Fintype Ω] [Fintype Y] [DecidableEq Y]
    (μ : NoiseDist Ω) (P : CausalProcess X Y Ω) (q : FactualAlternative X Y)
    (h : 0 < μ.eventProb (q.evidence P)) (ha : q.alternative = q.factual)
    (y : Y) (hy : y ≠ q.observed) : (abductivePrediction μ P q h).prob y = 0 := by
  change marg (μ.abduct (q.evidence P) h) P q.alternative y = 0
  rw [ha, marg]
  apply Finset.sum_eq_zero
  intro w hw
  have heval : P.eval q.factual w = y := (Finset.mem_filter.mp hw).2
  apply abducted_support
  intro he
  exact hy (heval.symm.trans he)

/-- A model-relative counterfactual contract. The machine sees the historical
fact as well as the alternative, not an uncharged precomputed posterior.
The contract itself does not assert that arbitrary ExecMachines are effective
or oracle-free: use a restricted operational implementation for that. -/
structure FactualCfRealization {X Y Ω : Type*} [Fintype Ω] [Fintype Y] [DecidableEq Y]
    (μ : NoiseDist Ω) (P : CausalProcess X Y Ω)
    (q : QueryContract (FactualAlternative X Y))
    (h : 0 < μ.eventProb (q.input.evidence P)) where
  machine : ExecMachine (FactualAlternative X Y) Y
  outDist : NoiseDist Y
  completed : machine.readout (machine.run q.input) = ExecOutcome.completed outDist
  fidelity : tvDist (abductivePrediction μ P q.input h).prob outDist.prob ≤ q.eps
  within_budget : machine.costOn q.input ≤ q.budget

/-- The factual level is not inferred from an unconditioned intervention level.
Reuse the actual counterexample of BlockA, which derives both from common
structural mechanisms and an explicit factual event. -/
theorem interventional_marginals_do_not_determine_abductive_prediction :
    let F1 : CausalProcess Bool Bool Bool := ⟨fun _ u => u⟩
    let F2 : CausalProcess Bool Bool Bool := ⟨fun a u => xor a u⟩
    let q : FactualAlternative Bool Bool := ⟨0, false, false, true⟩
    (∀ a y, marg NoiseDist.uniformBool F1 a y = marg NoiseDist.uniformBool F2 a y) ∧
    ∃ (h1 : 0 < NoiseDist.uniformBool.eventProb (q.evidence F1))
      (h2 : 0 < NoiseDist.uniformBool.eventProb (q.evidence F2)),
      (abductivePrediction NoiseDist.uniformBool F1 q h1).prob true ≠
      (abductivePrediction NoiseDist.uniformBool F2 q h2).prob true := by
  dsimp only
  refine ⟨do_eq_not_implies_cf_eq.1, ?_⟩
  exact do_eq_not_implies_cf_eq.2.2

end CGB.GenerativeCausalDomain
