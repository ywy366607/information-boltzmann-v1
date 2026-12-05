import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.FDeriv.Prod
import Mathlib.Tactic.Ring

/-! The derivative at an observation-block boundary is evaluated with the
carried state frozen. Addressed reactivation is a new computation of selected
evidence in the current body. These two derivative paths have different domains. -/

namespace CGB.WindowedContactCredit

variable {P S : Type*} [NormedAddCommGroup P] [NormedSpace ℝ P]
  [NormedAddCommGroup S] [NormedSpace ℝ S]

/-- Freeze the carried value at the boundary. Each block still teaches its
shared parameters along the direct directional component. -/
theorem frozen_boundary {f : P × S → ℝ} {d : (P × S) →L[ℝ] ℝ}
    {p : ℝ → P} {s : ℝ → S} {t : ℝ} {dp : P}
    (hf : HasFDerivAt f d (p t, s t)) (hp : HasDerivAt p dp t) :
    HasDerivAt (fun u => f (p u, s t)) (d (dp, 0)) t :=
  hf.comp_hasDerivAt t (HasFDerivAtFilter.prodMk hp (hasDerivAt_const t (s t)))

/-- When a state or recalled record is built in the live graph, the same
direction gains exactly its state-mediated contribution. -/
theorem live_condition {f : P × S → ℝ} {d : (P × S) →L[ℝ] ℝ}
    {p : ℝ → P} {s : ℝ → S} {t : ℝ} {dp : P} {ds : S}
    (hf : HasFDerivAt f d (p t, s t)) (hp : HasDerivAt p dp t)
    (hs : HasDerivAt s ds t) :
    HasDerivAt (fun u => f (p u, s u)) (d (dp, 0) + d (0, ds)) t := by
  have hps : HasDerivAt (fun u => (p u, s u)) (dp, ds) t :=
    HasFDerivAtFilter.prodMk hp hs
  have h := hf.comp_hasDerivAt t hps
  have split : (dp, ds) = (dp, (0 : S)) + ((0 : P), ds) := by simp
  rw [← d.map_add, ← split]
  exact h

theorem missed_credit {d : (P × S) →L[ℝ] ℝ} (dp : P) (ds : S) :
    d (dp, ds) - d (dp, 0) = d (0, ds) := by
  rw [← d.map_sub]
  simp

/-- A retained, selected record has the same current derivative at any
physical age when it re-enters as the same evidence. Report which condition
was selected separately from the width over which the computation runs. -/
theorem reactivated_age_independent {H Q V : Type*} (get : ℕ → H)
    (h₁ h₂ : ℕ) (same : get h₁ = get h₂)
    (encode : ℝ → H → V) (f : Q × V → ℝ) (p : ℝ → Q) (t : ℝ) :
    deriv (fun u => f (p u, encode u (get h₁))) t =
      deriv (fun u => f (p u, encode u (get h₂))) t := by
  rw [same]

/-- For a single uninterrupted derivative path, local contraction factors
bound usable sensitivity even when the graph itself is long. -/
theorem carried_sensitivity_bound (gains : List ℝ) (rho : ℝ) (h0 : 0 ≤ rho)
    (h : ∀ a ∈ gains, |a| ≤ rho) :
    |gains.prod| ≤ rho ^ gains.length := by
  induction gains with
  | nil => simp
  | cons a rest ih =>
    simp only [List.prod_cons, List.length_cons, abs_mul, pow_succ]
    rw [mul_comm |a|]
    exact mul_le_mul (ih fun b hb => h b (List.mem_cons_of_mem a hb))
      (h a (by simp)) (abs_nonneg _) (pow_nonneg h0 _)

/-- Compose the actual recurrent computation across any finite number of
selected chunks. Recompute their activations in backward at the same weights;
the boundary state itself remains a differentiable input. -/
def replayState (block : ℕ → ℝ × S → S) (initial : S) (theta : ℝ) : ℕ → S
  | 0 => initial
  | n+1 => block n (theta, replayState block initial theta n)

def replayTangent (linear : ℕ → (ℝ × S) →L[ℝ] S) : ℕ → S
  | 0 => 0
  | n+1 => linear n (1, replayTangent linear n)

theorem replay_chunks
    (block : ℕ → ℝ × S → S) (linear : ℕ → (ℝ × S) →L[ℝ] S)
    (initial : S) (theta : ℝ)
    (valid : ∀ n, HasFDerivAt (block n) (linear n) (theta, replayState block initial theta n))
    (n : ℕ) :
    HasDerivAt (fun x => replayState block initial x n) (replayTangent linear n) theta := by
  induction n with
  | zero => exact hasDerivAt_const theta initial
  | succ n ih =>
    have hp : HasDerivAt (fun x => (x, replayState block initial x n))
        (1, replayTangent linear n) theta :=
      HasFDerivAtFilter.prodMk (hasDerivAt_id theta) ih
    exact (valid n).comp_hasDerivAt theta hp

theorem two_response_risk (r s : ℝ) :
    (r^2 + s^2) / 2 = ((r+s)/2)^2 + ((r-s)/2)^2 := by
  ring

#print axioms replay_chunks
#print axioms two_response_risk
#print axioms frozen_boundary
#print axioms live_condition
#print axioms missed_credit
#print axioms reactivated_age_independent
#print axioms carried_sensitivity_bound

end CGB.WindowedContactCredit
