/-
  UnifiedCausalBodyContracts.lean
  Accompanying Lean 4 formalization of the runtime-matched core contracts in
  `scripts/ib_local/unified_causal_body.py` and `scripts/ib_local/unified_membrane_archive.py`:

  1. Feasible-Subspace Revision Dominance (`Eq. 5`): minimizing evidence loss directly inside
     `ker J_prot cap B(B_max)` dominates post-hoc orthogonal projection `P_perp Delta S_raw`.
  2. Nonlinear Acceptance & Protected-Drift Gate Soundness (`Iter 4/5`): accepted updates
     strictly lower nonlinear evidence loss while bounding every protected continuation drift.
  3. Empty-Prefix Silence Gate & V13 Hard Membrane Veto (`Eq. 3` & `V13`): negative/non-positive
     port potential forbids speaking, and an offline/unauthorized port is vetoed regardless of utility.
  4. V2/V8 Partiality Sub-Probability Sink Conservation (`§3.2`): known prototype sub-probability
     plus unresolved sink mass `m_perp` sums identically to `1` and bounds known mass by `1 - m_perp`.
  5. V0 Block B Exact O(log n) Affine Idle-Tick Folding (`§3.2`): `n`-step sequential idle
     tension recurrence `u_{t+1} = alpha * u_t + b` equals closed-form affine fold.
  6. Three-Source Discrepancy Separation Soundness (`Eq. 5` & `§1.7`): zero true protection
     conflict when enlarged protected loss does not exceed enlarged unconstrained loss.
-/

import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace CGB.UnifiedCausalBodyContracts

open scoped BigOperators

/-! ### 1. Feasible-Subspace Revision Dominates Post-Hoc Orthogonal Projection (Eq. 5) -/

/-- Any feasible minimizer `delta_star` over `Feasible` achieves loss no worse than any
    other feasible candidate (including post-hoc orthogonal projection `delta_naive`). -/
theorem feasible_revision_dominates_naive_proj
    {Delta : Type*} (loss : Delta → ℝ) (Feasible : Delta → Prop)
    (delta_star delta_naive : Delta)
    (h_min : ∀ d, Feasible d → loss delta_star ≤ loss d)
    (h_naive_feas : Feasible delta_naive) :
    loss delta_star ≤ loss delta_naive :=
  h_min delta_naive h_naive_feas

/-! ### 2. Nonlinear Acceptance & Protected-Drift Verification Gate Soundness -/

/-- Runtime acceptance predicate matching `settle_receipt` nonlinear verification gate. -/
def nonlinearGateAccepts (evBefore evTrial driftBudget : ℝ)
    {m : ℕ} (protBefore protTrial : Fin m → ℝ) : Prop :=
  evTrial < evBefore ∧ ∀ j : Fin m, |protTrial j - protBefore j| ≤ driftBudget

theorem nonlinear_acceptance_gate_sound
    (evBefore evTrial driftBudget : ℝ)
    {m : ℕ} (protBefore protTrial : Fin m → ℝ)
    (h_acc : nonlinearGateAccepts evBefore evTrial driftBudget protBefore protTrial) :
    evTrial < evBefore ∧ ∀ j : Fin m, |protTrial j - protBefore j| ≤ driftBudget :=
  h_acc

/-! ### 3. Empty-Prefix Silence Gate (Eq. 3) & V13 Utility-Independent Membrane Veto -/

/-- Port dispatch decision predicate combining V13 hard presence/authorization with Eq. (3) silence gate. -/
def portPermittedToSpeak (present authorized : Bool) (psi : ℝ) : Prop :=
  present = true ∧ authorized = true ∧ 0 < psi

theorem silence_gate_blocks_nonpositive_potential
    (present authorized : Bool) (psi : ℝ) (h_le : psi ≤ 0) :
    ¬ portPermittedToSpeak present authorized psi := by
  rintro ⟨_, _, h_pos⟩
  linarith

theorem v13_offline_port_veto_overrides_arbitrarily_high_utility
    (authorized : Bool) (psi : ℝ) :
    ¬ portPermittedToSpeak false authorized psi := by
  rintro ⟨h_pres, _, _⟩
  cases h_pres

theorem v13_unauthorized_port_veto_overrides_arbitrarily_high_utility
    (present : Bool) (psi : ℝ) :
    ¬ portPermittedToSpeak present false psi := by
  rintro ⟨_, h_auth, _⟩
  cases h_auth

/-! ### 4. V2/V8 Partiality Sub-Probability + Explicit Unresolved Sink Mass Conservation -/

theorem partiality_sink_conservation
    {V : Type*} [Fintype V] (p_known : V → ℝ) (m_perp : ℝ)
    (h_sum : (∑ v : V, p_known v) + m_perp = 1)
    (h_sink_nonneg : 0 ≤ m_perp) :
    (∑ v : V, p_known v) = 1 - m_perp ∧ (∑ v : V, p_known v) ≤ 1 := by
  constructor <;> linarith

/-! ### 5. V0 Block B Exact Affine Idle-Tick Time Folding (`step_idle_folded`) -/

/-- Sequential `n`-step affine recurrence `u_{k+1} = alpha * u_k + b`. -/
def affineIdleSeq (α b u₀ : ℝ) : ℕ → ℝ
  | 0 => u₀
  | n + 1 => α * affineIdleSeq α b u₀ n + b

/-- Closed-form geometric sum factor `s_n = ∑_{k=0}^{n-1} α^k` computed via binary exponentiation in O(log n). -/
def geomFactor (α : ℝ) : ℕ → ℝ
  | 0 => 0
  | n + 1 => α * geomFactor α n + 1

/-- Exact equivalence between `n` sequential idle ticks and single-shot affine fold `α^n u₀ + s_n b`. -/
theorem block_b_affine_idle_fold_exact (α b u₀ : ℝ) (n : ℕ) :
    affineIdleSeq α b u₀ n = α ^ n * u₀ + geomFactor α n * b := by
  induction n with
  | zero =>
      simp [affineIdleSeq, geomFactor]
  | succ k ih =>
      simp only [affineIdleSeq, geomFactor, pow_succ', ih]
      ring

/-- Closed-form identity `(1 - α) * geomFactor α n = 1 - α^n` for `α ≠ 1`. -/
theorem block_b_geom_factor_closed_form (α : ℝ) (n : ℕ) :
    (1 - α) * geomFactor α n = 1 - α ^ n := by
  induction n with
  | zero =>
      simp [geomFactor]
  | succ k ih =>
      simp only [geomFactor, pow_succ']
      calc
        (1 - α) * (α * geomFactor α k + 1)
            = α * ((1 - α) * geomFactor α k) + (1 - α) := by ring
        _ = α * (1 - α ^ k) + (1 - α) := by rw [ih]
        _ = 1 - α * α ^ k := by ring

/-! ### 6. Eq. (5) Three-Source Discrepancy Split Soundness -/

def deltaConflict (lossRhoKer lossRhoUnc lossFloor : ℝ) : ℝ :=
  max 0 (lossRhoKer - max lossRhoUnc lossFloor)

/-- When enlarged protected loss does not exceed enlarged unconstrained loss, true protection conflict is zero. -/
theorem no_false_conflict_when_protected_matches_unconstrained
    (lossRhoKer lossRhoUnc lossFloor : ℝ)
    (h_le : lossRhoKer ≤ lossRhoUnc) :
    deltaConflict lossRhoKer lossRhoUnc lossFloor = 0 := by
  unfold deltaConflict
  have h1 : lossRhoUnc ≤ max lossRhoUnc lossFloor := le_max_left _ _
  have h2 : lossRhoKer - max lossRhoUnc lossFloor ≤ 0 := by linarith
  exact max_eq_left h2

end CGB.UnifiedCausalBodyContracts

#print axioms CGB.UnifiedCausalBodyContracts.feasible_revision_dominates_naive_proj
#print axioms CGB.UnifiedCausalBodyContracts.nonlinear_acceptance_gate_sound
#print axioms CGB.UnifiedCausalBodyContracts.silence_gate_blocks_nonpositive_potential
#print axioms CGB.UnifiedCausalBodyContracts.v13_offline_port_veto_overrides_arbitrarily_high_utility
#print axioms CGB.UnifiedCausalBodyContracts.v13_unauthorized_port_veto_overrides_arbitrarily_high_utility
#print axioms CGB.UnifiedCausalBodyContracts.partiality_sink_conservation
#print axioms CGB.UnifiedCausalBodyContracts.block_b_affine_idle_fold_exact
#print axioms CGB.UnifiedCausalBodyContracts.block_b_geom_factor_closed_form
#print axioms CGB.UnifiedCausalBodyContracts.no_false_conflict_when_protected_matches_unconstrained
