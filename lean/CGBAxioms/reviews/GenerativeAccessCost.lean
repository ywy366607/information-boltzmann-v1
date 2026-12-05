import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics

/-!
# Access construction: paid reuse versus recursive unfolding

Research contracts for the 2026-11-29 power-law mechanism search.
`work` includes construction, failed attempts, world-side execution, validation,
repair and maintenance. A short expression is not a bound on this quantity.

These statements do not assert that MengLi has constructed such an access point.
The physical premises and the missing runtime binding are in
`CGB_GENERATIVE_ACCESS_DYNAMICS_20261129.md`. No fixed finite bit world is used.
-/

noncomputable section
open Finset Real
open scoped BigOperators

namespace CGB.GenerativeAccessCost

def paid (work : ℕ → ℝ) (n : ℕ) : ℝ := ∑ j ∈ Finset.range n, work j

/-- A recursively unfolded access path pays for every real child invocation. -/
def unfolded (branch primitive : ℝ) : ℕ → ℝ
  | 0 => primitive
  | n + 1 => branch * unfolded branch primitive n + primitive

theorem unfolded_exponential_lower (branch primitive : ℝ)
    (hb : 0 ≤ branch) (hp : 0 ≤ primitive) (n : ℕ) :
    primitive * branch ^ n ≤ unfolded branch primitive n := by
  induction n with
  | zero => simp [unfolded]
  | succ n ih =>
    simp only [unfolded, pow_succ]
    nlinarith [mul_le_mul_of_nonneg_left ih hb]

/-- Summing genuinely incremental physical work yields a polynomial total.
The local bound must come from an executed dependency/cost graph. -/
theorem incremental_paid_polynomial (work : ℕ → ℝ) (A : ℝ) (p n : ℕ)
    (hA : 0 ≤ A)
    (hwork : ∀ j < n, work j ≤ A * ((j : ℝ) + 1) ^ p) :
    paid work n ≤ A * ((n : ℝ) + 1) ^ (p + 1) := by
  have hsum : paid work n ≤ (n : ℝ) * (A * ((n : ℝ) + 1) ^ p) := by
    unfold paid
    calc
      _ ≤ ∑ _j ∈ Finset.range n, A * ((n : ℝ) + 1) ^ p := by
        apply Finset.sum_le_sum
        intro j hj
        have hjn : j < n := Finset.mem_range.mp hj
        apply (hwork j hjn).trans
        apply mul_le_mul_of_nonneg_left _ hA
        gcongr
      _ = _ := by simp
  have hpower : 0 ≤ ((n : ℝ) + 1) ^ p := by positivity
  rw [pow_succ]
  nlinarith

/-- Converts a proved all-cost polynomial bound and a separately justified
fixed-target risk bound into an explicit stretched-exponential resource bound.
Neither bound is supplied by a prior, a latent norm, or a selected ridge. -/
theorem resource_envelope (E C A D kappa : ℝ) (p n : ℕ)
    (hC : 0 ≤ C) (hA : 0 < A) (hD : 0 ≤ D) (hk : 0 ≤ kappa)
    (hp : p ≠ 0)
    (hcost : C ≤ A * ((n : ℝ) + 1) ^ p)
    (hrisk : E ≤ D * Real.exp (-kappa * (n : ℝ))) :
    E ≤ D * Real.exp kappa *
      Real.exp (-kappa * (C / A) ^ ((p : ℝ)⁻¹)) := by
  have hroot : (C / A) ^ ((p : ℝ)⁻¹) ≤ (n : ℝ) + 1 := by
    have hh := Real.rpow_le_rpow (div_nonneg hC hA.le)
      ((div_le_iff₀ hA).mpr (by simpa [mul_comm] using hcost))
      (by positivity : 0 ≤ (p : ℝ)⁻¹)
    rwa [Real.pow_rpow_inv_natCast (by positivity) hp] at hh
  have he : -kappa * (n : ℝ) ≤
      kappa + -kappa * (C / A) ^ ((p : ℝ)⁻¹) := by
    nlinarith [mul_le_mul_of_nonneg_left hroot hk]
  calc
    E ≤ D * Real.exp (-kappa * (n : ℝ)) := hrisk
    _ ≤ D * Real.exp (kappa + -kappa * (C / A) ^ ((p : ℝ)⁻¹)) :=
      mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr he) hD
    _ = _ := by rw [Real.exp_add]; ring

#print axioms unfolded_exponential_lower
#print axioms incremental_paid_polynomial
#print axioms resource_envelope


/-! Local continuation must retain both a paid access bound and response
separation. These contracts apply to external response laws in a declared
metric (e.g. total variation), not distances between learned latent vectors. -/

/-- Merging histories which a future real operation separates cannot admit
an exact continuation decoder. A short answer without its condition can do this. -/
theorem merged_boundary_has_no_decoder {H B U Y : Type*}
    (cut : H → B) (response : H → U → Y) (h₁ h₂ : H) (u : U)
    (hmerge : cut h₁ = cut h₂) (hdiff : response h₁ u ≠ response h₂ u) :
    ¬ ∃ decode : B → U → Y, ∀ h v, decode (cut h) v = response h v := by
  rintro ⟨decode, hexact⟩
  apply hdiff
  rw [← hexact h₁ u, ← hexact h₂ u, hmerge]

/-- Loss in external response separation is charged explicitly at both ends. -/
theorem continuation_separation {Y : Type*} [PseudoMetricSpace Y]
    (a b a' b' : Y) (e₁ e₂ d : ℝ)
    (h₁ : dist a a' ≤ e₁) (h₂ : dist b b' ≤ e₂)
    (hsep : d ≤ dist a b) : d - e₁ - e₂ ≤ dist a' b' := by
  have hchain : dist a b ≤ dist a a' + (dist a' b' + dist b' b) := by
    linarith [dist_triangle a a' b, dist_triangle a' b' b]
  rw [dist_comm b' b] at hchain
  linarith

/-- Reconstruction errors below a quarter of the real gap preserve half of
that gap. Compression is not treated as a free new source of information. -/
theorem continuation_half_gap {Y : Type*} [PseudoMetricSpace Y]
    (a b a' b' : Y) (d : ℝ)
    (h₁ : dist a a' ≤ d / 4) (h₂ : dist b b' ≤ d / 4)
    (hsep : d ≤ dist a b) : d / 2 ≤ dist a' b' := by
  have hh := continuation_separation a b a' b' (d/4) (d/4) d h₁ h₂ hsep
  linarith

/-- With a contracting retained condition and paid, increasingly accurate
renewal, error inherited from early stages decays geometrically. The local
error and contraction assumptions must be justified for the actual world. -/
theorem renewing_boundary_error (err : ℕ → ℝ) (q rho A K : ℝ)
    (hq : 0 ≤ q) (hqr : q < rho)
    (hinit : err 0 ≤ K)
    (hbudget : A * rho / (rho - q) ≤ K)
    (hstep : ∀ j, err (j+1) ≤ q * err j + A * rho ^ (j+1)) :
    ∀ n, err n ≤ K * rho ^ n := by
  have hr : 0 ≤ rho := (hq.trans hqr.le)
  have hcoeff : q * K + A * rho ≤ K * rho := by
    have hh := (div_le_iff₀ (sub_pos.mpr hqr)).mp hbudget
    nlinarith
  intro n
  induction n with
  | zero => simpa using hinit
  | succ n ih =>
    calc
      err (n+1) ≤ q * err n + A * rho ^ (n+1) := hstep n
      _ ≤ q * (K * rho ^ n) + A * rho ^ (n+1) :=
        by linarith [mul_le_mul_of_nonneg_left ih hq]
      _ = (q * K + A * rho) * rho ^ n := by rw [pow_succ]; ring
      _ ≤ (K * rho) * rho ^ n :=
        mul_le_mul_of_nonneg_right hcoeff (pow_nonneg hr n)
      _ = K * rho ^ (n+1) := by rw [pow_succ]; ring

/-- The resource envelope must include continuation error as well as the
unlearned tail; a fast structural subcurve alone does not bound total risk. -/
theorem resource_envelope_with_boundary_error
    (E tail boundary C A D K kappa : ℝ) (p n : ℕ)
    (hC : 0 ≤ C) (hA : 0 < A) (hD : 0 ≤ D) (hK : 0 ≤ K)
    (hk : 0 ≤ kappa) (hp : p ≠ 0)
    (hcost : C ≤ A * ((n : ℝ)+1)^p)
    (hwhole : E ≤ tail + boundary)
    (htail : tail ≤ D * Real.exp (-kappa * (n : ℝ)))
    (hboundary : boundary ≤ K * Real.exp (-kappa * (n : ℝ))) :
    E ≤ (D+K) * Real.exp kappa *
      Real.exp (-kappa * (C/A)^((p : ℝ)⁻¹)) := by
  apply resource_envelope E C A (D+K) kappa p n hC hA (add_nonneg hD hK) hk hp hcost
  nlinarith

#print axioms merged_boundary_has_no_decoder
#print axioms continuation_separation
#print axioms continuation_half_gap
#print axioms renewing_boundary_error
#print axioms resource_envelope_with_boundary_error


/-- Finite measured returns can be paid as one reward times all still-eligible
scores, or as one future return per decision. The equality includes arbitrary
causal/window/discount weights; it makes no claim about unobserved outcomes. -/
theorem finite_return_reordering (I T : Finset ℕ)
    (reward score : ℕ → ℝ) (weight : ℕ → ℕ → ℝ) :
    (∑ t ∈ T, reward t * ∑ i ∈ I, weight i t * score i) =
      ∑ i ∈ I, score i * ∑ t ∈ T, weight i t * reward t := by
  simp_rw [Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro i hi
  apply Finset.sum_congr rfl
  intro t ht
  ring

/-- A frozen decision-time baseline cancels under the zero-mean score law.
This is a conditional identity, not an assertion about finite realized samples. -/
theorem frozen_baseline_cancellation (I : Finset ℕ)
    (prob score reward : ℕ → ℝ) (baseline : ℝ)
    (hscore : ∑ i ∈ I, prob i * score i = 0) :
    (∑ i ∈ I, prob i * score i * (reward i - baseline)) =
      ∑ i ∈ I, prob i * score i * reward i := by
  simp_rw [mul_sub]
  rw [Finset.sum_sub_distrib, ← Finset.sum_mul, hscore, zero_mul, sub_zero]

/-- Incremental corrections telescope even when `paid` is a clipped cumulative
return. An initial zero payment therefore subtracts the frozen baseline once.
Optimizer clipping, online parameter changes and stale-trace truncation remain
separate implementation approximations, not consequences of this identity. -/
theorem incremental_return_payment (paid : ℕ → ℝ) (n : ℕ) :
    (∑ t ∈ Finset.range n, (paid (t+1) - paid t)) = paid n - paid 0 := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Finset.sum_range_succ, ih]
    ring

#print axioms finite_return_reordering
#print axioms frozen_baseline_cancellation
#print axioms incremental_return_payment

end CGB.GenerativeAccessCost
