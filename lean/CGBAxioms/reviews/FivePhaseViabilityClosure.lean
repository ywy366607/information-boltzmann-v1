import reviews.DecisionEvidenceCover
import reviews.ClosedLoopViability

noncomputable section
open scoped BigOperators
namespace CGB.FivePhaseViabilityClosure

open CGB.DecisionEvidenceCover
open MengLi.ClosedLoopViability

/-- 1. Empty-queue starvation (`r = 0`) eliminates all Hellinger ambiguity
removal, regardless of how informative the underlying response laws `P, Q` are. -/
theorem starvation_zero_separation {Y : Type*} [Fintype Y] (P Q : Y → ℝ) :
    separation (readLaw 0 P) (readLaw 0 Q) = 0 := by
  have h0 : (0 : ℝ) ∈ Set.Icc 0 1 := ⟨le_rfl, zero_le_one⟩
  rw [common_read_rate P Q 0 h0, zero_mul]

/-- 2. Replenished reading (`r ∈ [r_min, 1]`) lowers-bounds observed Hellinger
separation by `r_min * separation P Q`. -/
theorem replenished_read_separation_lower {Y : Type*} [Fintype Y]
    (P Q : Y → ℝ) (r r_min : ℝ)
    (hr_min : 0 ≤ r_min) (hr_lo : r_min ≤ r) (hr_hi : r ≤ 1)
    (hsep : 0 ≤ separation P Q) :
    r_min * separation P Q ≤ separation (readLaw r P) (readLaw r Q) := by
  have hr : r ∈ Set.Icc 0 1 := ⟨hr_min.trans hr_lo, hr_hi⟩
  rw [common_read_rate P Q r hr]
  exact mul_le_mul_of_nonneg_right hr_lo hsep

/-- 3. Retaining calm-read conditions (`menuBefore ⊆ menuAfter`) monotonically
enlarges the best one-step ambiguity removal on the same score function without
adding extra caregiver API calls. -/
theorem calm_condition_enlarges_covered_removal {A : Type*} [DecidableEq A]
    (menuBefore menuAfter : Finset A) (score : A → ℝ)
    (hsub : menuBefore ⊆ menuAfter) (hne : menuBefore.Nonempty) :
    (menuBefore.image score).max' (hne.image score) ≤
      (menuAfter.image score).max' ((hne.mono hsub).image score) := by
  apply Finset.max'_le
  intro s hs
  rcases Finset.mem_image.mp hs with ⟨a, ha, rfl⟩
  exact Finset.le_max' (menuAfter.image score) (score a) (Finset.mem_image_of_mem score (hsub ha))

/-- 4. Two-sided viability inside a niche band: whenever `lo + err ≤ hi - err`
and disturbance `|w| ≤ err`, there always exists an inward corrective write `d`
maintaining `Band lo hi (y + d + w)`, whereas holding `d = 0` fails at either
overheated (`y > hi - err`) or starved (`y < lo + err`) boundaries. -/
theorem niche_band_two_sided_viability (lo hi y err : Int)
    (he : 0 ≤ err) (hband : lo + err ≤ hi - err) :
    (∃ d : Int, ∀ w : Int, -err ≤ w → w ≤ err → Band lo hi (y + d + w)) ∧
    ((hi - err < y → ¬ ∀ w : Int, -err ≤ w → w ≤ err → Band lo hi (y + 0 + w)) ∧
     (y < lo + err → ¬ ∀ w : Int, -err ≤ w → w ≤ err → Band lo hi (y + 0 + w))) := by
  constructor
  · refine ⟨lo + err - y, ?_⟩
    exact (robust_write_iff lo hi y (lo + err - y) err he).mpr ⟨le_rfl, by omega⟩
  · constructor
    · intro hhi hhold
      have hcond := (robust_write_iff lo hi y 0 err he).mp hhold
      omega
    · intro hlo hhold
      have hcond := (robust_write_iff lo hi y 0 err he).mp hhold
      omega

/-- Five-phase whole-loop summary state carrying read rate, retained condition
count, disturbance drift bound, and accumulated cost. -/
structure FivePhaseState where
  readRate : ℝ
  retainedCount : ℕ
  driftBound : ℝ
  cost : ℝ

/-- 5. Operational closure preserves any niche viability invariant over arbitrary
horizons `n` via `MengLi.ClosedLoopViability.closed_loop_persists`. -/
theorem five_phase_niche_persists {Act Env : Type}
    (Niche : FivePhaseState → Prop)
    (act : FivePhaseState → Act)
    (world : FivePhaseState → Act → Env → Prop)
    (step : FivePhaseState → Act → Env → FivePhaseState)
    (closed : ∀ x, Niche x → ∀ e, world x (act x) e → Niche (step x (act x) e))
    (traj : ℕ → FivePhaseState) (env : ℕ → Env)
    (start : Niche (traj 0))
    (arrives : ∀ n, world (traj n) (act (traj n)) (env n))
    (runs : ∀ n, traj (n + 1) = step (traj n) (act (traj n)) (env n)) :
    ∀ n, Niche (traj n) :=
  closed_loop_persists Niche act world step closed traj env start arrives runs

/-- 6. Sustained viability guarantees sub-power-law escape: if each step keeps
read rate `r j ≥ r_min ≥ 0` and post-read gap `g j ≥ 0` with cumulative gap
`κ * (C / A)^exponent ≤ ∑ j < n, g j`, the effective risk contracts at rate
`κ * r_min`. -/
theorem viability_sustains_read_covered_escape
    (risk residual initial κ r_min C A exponent : ℝ)
    (r g : ℕ → ℝ) (n : ℕ)
    (hi : 0 ≤ initial) (hrm : 0 ≤ r_min)
    (hr : ∀ j < n, r_min ≤ r j)
    (hg : ∀ j < n, 0 ≤ g j)
    (hupper : ∀ j < n, r j * g j ≤ 1)
    (hread : risk - residual ≤ initial * (∏ j ∈ Finset.range n, (1 - r j * g j)))
    (hclock : κ * (C / A) ^ exponent ≤ ∑ j ∈ Finset.range n, g j) :
    risk ≤ initial * Real.exp (-(κ * r_min) * (C / A) ^ exponent) + residual := by
  have hsum : (κ * r_min) * (C / A) ^ exponent ≤ ∑ j ∈ Finset.range n, r j * g j := by
    calc
      (κ * r_min) * (C / A) ^ exponent
          = r_min * (κ * (C / A) ^ exponent) := by ring
      _ ≤ r_min * (∑ j ∈ Finset.range n, g j) := mul_le_mul_of_nonneg_left hclock hrm
      _ = ∑ j ∈ Finset.range n, r_min * g j := Finset.mul_sum _ _ _
      _ ≤ ∑ j ∈ Finset.range n, r j * g j := by
        apply Finset.sum_le_sum
        intro j hj
        have hjn : j < n := Finset.mem_range.mp hj
        exact mul_le_mul_of_nonneg_right (hr j hjn) (hg j hjn)
  have h := covered_clock_with_residual risk residual initial (κ * r_min) C A exponent
    (fun j => r j * g j) n hi hupper hread hsum
  simpa using h

/-- 7. Under input starvation (`∀ j < n, r j = 0`), the read-covered contraction
product remains `1`, demonstrating zero ambiguity reduction. -/
theorem starvation_collapses_effective_clock
    (r g : ℕ → ℝ) (n : ℕ) (hstarv : ∀ j < n, r j = 0) :
    (∏ j ∈ Finset.range n, (1 - r j * g j)) = 1 := by
  apply Finset.prod_eq_one
  intro j hj
  rw [hstarv j (Finset.mem_range.mp hj), zero_mul, sub_zero]

#print axioms starvation_zero_separation
#print axioms replenished_read_separation_lower
#print axioms calm_condition_enlarges_covered_removal
#print axioms niche_band_two_sided_viability
#print axioms five_phase_niche_persists
#print axioms viability_sustains_read_covered_escape
#print axioms starvation_collapses_effective_clock

end CGB.FivePhaseViabilityClosure
