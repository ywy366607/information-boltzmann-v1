import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Data.Finset.Max
import reviews.JointLearningDynamics

noncomputable section
open scoped BigOperators Matrix

namespace CGB.LawConsolidation

section PrimalDual

variable {n f q d : ℕ}

/-- Algebraic bridge between primal (`f × f`) and dual (`n × n`) ridge operators. -/
theorem primal_dual_bridge (X : Matrix (Fin n) (Fin f) ℝ) (r : ℝ) :
    (Xᵀ * X + r • (1 : Matrix (Fin f) (Fin f) ℝ)) * Xᵀ =
      Xᵀ * (X * Xᵀ + r • (1 : Matrix (Fin n) (Fin n) ℝ)) := by
  rw [Matrix.add_mul, Matrix.mul_add, Matrix.mul_assoc,
      Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul, Matrix.mul_one]

/-- Primal and dual ridge solves induce the exact same regression operator `A⁻¹ Xᵀ = Xᵀ K⁻¹`. -/
theorem primal_dual_operator_eq (X : Matrix (Fin n) (Fin f) ℝ) (r : ℝ)
    (Ainv : Matrix (Fin f) (Fin f) ℝ) (Kinv : Matrix (Fin n) (Fin n) ℝ)
    (hA : Ainv * (Xᵀ * X + r • (1 : Matrix (Fin f) (Fin f) ℝ)) = 1)
    (hK : (X * Xᵀ + r • (1 : Matrix (Fin n) (Fin n) ℝ)) * Kinv = 1) :
    Ainv * Xᵀ = Xᵀ * Kinv := by
  calc
    Ainv * Xᵀ = Ainv * (Xᵀ * (1 : Matrix (Fin n) (Fin n) ℝ)) := by rw [Matrix.mul_one]
    _ = Ainv * (Xᵀ * ((X * Xᵀ + r • (1 : Matrix (Fin n) (Fin n) ℝ)) * Kinv)) := by rw [hK]
    _ = Ainv * ((Xᵀ * (X * Xᵀ + r • (1 : Matrix (Fin n) (Fin n) ℝ))) * Kinv) := by
        simp only [Matrix.mul_assoc]
    _ = Ainv * (((Xᵀ * X + r • (1 : Matrix (Fin f) (Fin f) ℝ)) * Xᵀ) * Kinv) := by
        rw [← primal_dual_bridge X r]
    _ = (Ainv * (Xᵀ * X + r • (1 : Matrix (Fin f) (Fin f) ℝ))) * (Xᵀ * Kinv) := by
        simp only [Matrix.mul_assoc]
    _ = Xᵀ * Kinv := by rw [hA, Matrix.one_mul]

/-- Primal predictive mean `Q (A⁻¹ Xᵀ Y)` equals dual predictive mean `(Q Xᵀ) (K⁻¹ Y)`. -/
theorem primal_dual_mean_eq (X : Matrix (Fin n) (Fin f) ℝ) (r : ℝ)
    (Ainv : Matrix (Fin f) (Fin f) ℝ) (Kinv : Matrix (Fin n) (Fin n) ℝ)
    (Q : Matrix (Fin q) (Fin f) ℝ) (Y : Matrix (Fin n) (Fin d) ℝ)
    (hA : Ainv * (Xᵀ * X + r • (1 : Matrix (Fin f) (Fin f) ℝ)) = 1)
    (hK : (X * Xᵀ + r • (1 : Matrix (Fin n) (Fin n) ℝ)) * Kinv = 1) :
    Q * (Ainv * (Xᵀ * Y)) = (Q * Xᵀ) * (Kinv * Y) := by
  have hop := primal_dual_operator_eq X r Ainv Kinv hA hK
  calc
    Q * (Ainv * (Xᵀ * Y)) = Q * ((Ainv * Xᵀ) * Y) := by rw [Matrix.mul_assoc]
    _ = Q * ((Xᵀ * Kinv) * Y) := by rw [hop]
    _ = (Q * Xᵀ) * (Kinv * Y) := by simp only [Matrix.mul_assoc]

/-- Dual leverage numerator `Q Qᵀ - (Q Xᵀ) K⁻¹ (X Qᵀ)` equals scaled primal `r • (Q A⁻¹ Qᵀ)`. -/
theorem primal_dual_leverage_eq (X : Matrix (Fin n) (Fin f) ℝ) (r : ℝ)
    (Ainv : Matrix (Fin f) (Fin f) ℝ) (Kinv : Matrix (Fin n) (Fin n) ℝ)
    (Q : Matrix (Fin q) (Fin f) ℝ)
    (hA : Ainv * (Xᵀ * X + r • (1 : Matrix (Fin f) (Fin f) ℝ)) = 1)
    (hK : (X * Xᵀ + r • (1 : Matrix (Fin n) (Fin n) ℝ)) * Kinv = 1) :
    Q * Qᵀ - (Q * Xᵀ) * Kinv * (X * Qᵀ) = r • (Q * Ainv * Qᵀ) := by
  have hop := primal_dual_operator_eq X r Ainv Kinv hA hK
  have hid : (1 : Matrix (Fin f) (Fin f) ℝ) - Xᵀ * Kinv * X = r • Ainv := by
    have hsum : Xᵀ * Kinv * X + r • Ainv = 1 := by
      calc
        Xᵀ * Kinv * X + r • Ainv = (Ainv * Xᵀ) * X + r • Ainv := by rw [hop]
        _ = Ainv * (Xᵀ * X) + Ainv * (r • (1 : Matrix (Fin f) (Fin f) ℝ)) := by
            rw [Matrix.mul_assoc, Matrix.mul_smul, Matrix.mul_one]
        _ = Ainv * (Xᵀ * X + r • (1 : Matrix (Fin f) (Fin f) ℝ)) := by rw [← Matrix.mul_add]
        _ = 1 := hA
    exact sub_eq_of_eq_add' hsum.symm
  calc
    Q * Qᵀ - (Q * Xᵀ) * Kinv * (X * Qᵀ)
        = Q * (1 : Matrix (Fin f) (Fin f) ℝ) * Qᵀ - Q * (Xᵀ * Kinv * X) * Qᵀ := by
          simp only [Matrix.mul_one, Matrix.mul_assoc]
    _ = Q * ((1 : Matrix (Fin f) (Fin f) ℝ) - Xᵀ * Kinv * X) * Qᵀ := by
          rw [Matrix.mul_sub, Matrix.sub_mul]
    _ = Q * (r • Ainv) * Qᵀ := by rw [hid]
    _ = r • (Q * Ainv * Qᵀ) := by rw [Matrix.mul_smul, Matrix.smul_mul]

/-- Dual residual scatter `r • (Yᵀ K⁻¹ Y)` equals primal `Yᵀ Y - (Xᵀ Y)ᵀ A⁻¹ (Xᵀ Y)`. -/
theorem primal_dual_scatter_eq (X : Matrix (Fin n) (Fin f) ℝ) (r : ℝ)
    (Ainv : Matrix (Fin f) (Fin f) ℝ) (Kinv : Matrix (Fin n) (Fin n) ℝ)
    (Y : Matrix (Fin n) (Fin d) ℝ)
    (hA : Ainv * (Xᵀ * X + r • (1 : Matrix (Fin f) (Fin f) ℝ)) = 1)
    (hK : (X * Xᵀ + r • (1 : Matrix (Fin n) (Fin n) ℝ)) * Kinv = 1) :
    r • (Yᵀ * Kinv * Y) = Yᵀ * Y - (Xᵀ * Y)ᵀ * Ainv * (Xᵀ * Y) := by
  have hop := primal_dual_operator_eq X r Ainv Kinv hA hK
  have hdual : r • Kinv = (1 : Matrix (Fin n) (Fin n) ℝ) - X * Ainv * Xᵀ := by
    have hsum : X * Ainv * Xᵀ + r • Kinv = 1 := by
      calc
        X * Ainv * Xᵀ + r • Kinv = X * (Ainv * Xᵀ) + r • Kinv := by rw [Matrix.mul_assoc]
        _ = X * (Xᵀ * Kinv) + r • Kinv := by rw [hop]
        _ = (X * Xᵀ) * Kinv + (r • (1 : Matrix (Fin n) (Fin n) ℝ)) * Kinv := by
            rw [Matrix.mul_assoc, Matrix.smul_mul, Matrix.one_mul]
        _ = (X * Xᵀ + r • (1 : Matrix (Fin n) (Fin n) ℝ)) * Kinv := by rw [← Matrix.add_mul]
        _ = 1 := hK
    exact (sub_eq_of_eq_add' hsum.symm).symm
  have hxy : (Xᵀ * Y)ᵀ = Yᵀ * X := by rw [Matrix.transpose_mul, Matrix.transpose_transpose]
  calc
    r • (Yᵀ * Kinv * Y) = Yᵀ * (r • Kinv) * Y := by rw [Matrix.mul_smul, Matrix.smul_mul]
    _ = Yᵀ * ((1 : Matrix (Fin n) (Fin n) ℝ) - X * Ainv * Xᵀ) * Y := by rw [hdual]
    _ = Yᵀ * (1 : Matrix (Fin n) (Fin n) ℝ) * Y - Yᵀ * (X * Ainv * Xᵀ) * Y := by
        rw [Matrix.mul_sub, Matrix.sub_mul]
    _ = Yᵀ * Y - (Xᵀ * Y)ᵀ * Ainv * (Xᵀ * Y) := by
        rw [Matrix.mul_one, hxy]
        simp only [Matrix.mul_assoc]

/-- Dual posterior mechanism quadrature draw equals primal `A⁻¹ (r • W₀ - Xᵀ E)`. -/
theorem primal_dual_quadrature_eq (X : Matrix (Fin n) (Fin f) ℝ) (r : ℝ)
    (Ainv : Matrix (Fin f) (Fin f) ℝ) (Kinv : Matrix (Fin n) (Fin n) ℝ)
    (W0 : Matrix (Fin f) (Fin d) ℝ) (E : Matrix (Fin n) (Fin d) ℝ)
    (hA : Ainv * (Xᵀ * X + r • (1 : Matrix (Fin f) (Fin f) ℝ)) = 1)
    (hK : (X * Xᵀ + r • (1 : Matrix (Fin n) (Fin n) ℝ)) * Kinv = 1) :
    W0 - Xᵀ * Kinv * (X * W0 + E) = Ainv * (r • W0 - Xᵀ * E) := by
  have hop := primal_dual_operator_eq X r Ainv Kinv hA hK
  have hsplit : W0 = Ainv * ((Xᵀ * X) * W0) + Ainv * (r • W0) := by
    calc
      W0 = (1 : Matrix (Fin f) (Fin f) ℝ) * W0 := by rw [Matrix.one_mul]
      _ = (Ainv * (Xᵀ * X + r • (1 : Matrix (Fin f) (Fin f) ℝ))) * W0 := by rw [hA]
      _ = Ainv * ((Xᵀ * X) * W0 + (r • (1 : Matrix (Fin f) (Fin f) ℝ)) * W0) := by
          rw [Matrix.mul_assoc, Matrix.add_mul]
      _ = Ainv * ((Xᵀ * X) * W0) + Ainv * (r • W0) := by
          rw [Matrix.mul_add, Matrix.smul_mul, Matrix.one_mul]
  calc
    W0 - Xᵀ * Kinv * (X * W0 + E)
        = W0 - (Xᵀ * Kinv) * (X * W0 + E) := rfl
    _ = W0 - (Ainv * Xᵀ) * (X * W0 + E) := by rw [hop]
    _ = (Ainv * ((Xᵀ * X) * W0) + Ainv * (r • W0)) -
          (Ainv * ((Xᵀ * X) * W0) + Ainv * (Xᵀ * E)) := by
        nth_rw 1 [hsplit]
        simp only [Matrix.mul_add, Matrix.mul_assoc]
    _ = Ainv * (r • W0) - Ainv * (Xᵀ * E) := by abel
    _ = Ainv * (r • W0 - Xᵀ * E) := by rw [← Matrix.mul_sub]

end PrimalDual

section FamilyConsolidation

/-- Non-destructive family consolidation strictly exceeds a fixed per-slot cap whenever total facts > B. -/
theorem non_destructive_share_preserves_evidence {K : Type*} (F : Finset K) (count : K → ℕ)
    (B : ℕ) (hcap : B < ∑ k ∈ F, count k) :
    min B (∑ k ∈ F, count k) < ∑ k ∈ F, count k ∧
      (∑ k ∈ F, count k) - min B (∑ k ∈ F, count k) = (∑ k ∈ F, count k) - B := by
  have hmin : min B (∑ k ∈ F, count k) = B := min_eq_left (le_of_lt hcap)
  rw [hmin]
  exact ⟨hcap, rfl⟩

/-- Sharing a consolidated law across a family with local exception vetoes strictly lowers total cost iff
    overhead + exception audit cost on `E` stays below independent per-task cost on `tasks \ E`. -/
theorem consolidated_family_with_local_veto_saves_cost {K : Type*} [DecidableEq K]
    (tasks E : Finset K) (hE : E ⊆ tasks)
    (c_law c_merge c_exc c_indep : ℝ) :
    c_law + c_merge + (E.card : ℝ) * c_exc < (tasks.card : ℝ) * c_indep ↔
      c_law + c_merge + (E.card : ℝ) * (c_exc - c_indep) < ((tasks \ E).card : ℝ) * c_indep := by
  have hcard : (tasks \ E).card + E.card = tasks.card := Finset.card_sdiff_add_card_eq_card hE
  have hcard_r : ((tasks \ E).card : ℝ) + (E.card : ℝ) = (tasks.card : ℝ) := by exact_mod_cast hcard
  have hdist : (tasks.card : ℝ) * c_indep = ((tasks \ E).card : ℝ) * c_indep + (E.card : ℝ) * c_indep := by
    rw [← hcard_r]; ring
  have hexc : (E.card : ℝ) * (c_exc - c_indep) = (E.card : ℝ) * c_exc - (E.card : ℝ) * c_indep := by ring
  constructor <;> intro h <;> linarith

end FamilyConsolidation

section FamilyActiveProbe

/-- Unnormalized expected value of sample information for two legal follow-on actions. -/
def valueOfProbe {Y : Type*} [Fintype Y] (a b : Y → ℝ) : ℝ :=
  (∑ y, max (a y) (b y)) - max (∑ y, a y) (∑ y, b y)

theorem probe_nonnegative {Y : Type*} [Fintype Y] (a b : Y → ℝ) :
    0 ≤ valueOfProbe a b := by
  have ha := Finset.sum_le_sum (s := Finset.univ) (fun y _ => le_max_left (a y) (b y))
  have hb := Finset.sum_le_sum (s := Finset.univ) (fun y _ => le_max_right (a y) (b y))
  exact sub_nonneg.mpr (max_le ha hb)

/-- Consolidated family probing is monotone non-decreasing in the candidate sibling set. -/
theorem family_probe_monotone_in_consolidated_scope {K R : Type*} [DecidableEq K] [Fintype R]
    (S_origin S_family : Finset K) (hsub : S_origin ⊆ S_family) (a b : K → R → ℝ) :
    ∑ k ∈ S_origin, valueOfProbe (a k) (b k) ≤
      ∑ k ∈ S_family, valueOfProbe (a k) (b k) :=
  Finset.sum_le_sum_of_subset_of_nonneg hsub fun k _ _ => probe_nonnegative (a k) (b k)

/-- Adding at least one cross-condition sibling whose decision flips strictly increases total EVSI. -/
theorem family_probe_strict_when_cross_condition_flips {K R : Type*} [DecidableEq K] [Fintype R]
    (S_origin S_family : Finset K) (hsub : S_origin ⊆ S_family) (a b : K → R → ℝ)
    (hflip : ∃ k ∈ S_family \ S_origin, 0 < valueOfProbe (a k) (b k)) :
    ∑ k ∈ S_origin, valueOfProbe (a k) (b k) <
      ∑ k ∈ S_family, valueOfProbe (a k) (b k) := by
  rcases hflip with ⟨k₀, hk₀, hpos⟩
  have hsum_diff :
      ∑ k ∈ S_family, valueOfProbe (a k) (b k) =
        (∑ k ∈ S_family \ S_origin, valueOfProbe (a k) (b k)) +
          ∑ k ∈ S_origin, valueOfProbe (a k) (b k) :=
    (Finset.sum_sdiff hsub (f := fun k => valueOfProbe (a k) (b k))).symm
  have hk_le_sdiff :
      valueOfProbe (a k₀) (b k₀) ≤
        ∑ k ∈ S_family \ S_origin, valueOfProbe (a k) (b k) :=
    Finset.single_le_sum (fun k _ => probe_nonnegative (a k) (b k)) hk₀
  linarith

/-- Validated family publication gated by issued scope, validation predicate, and per-sibling local veto. -/
def familyRead {K P : Type*} [DecidableEq K]
    (issued : Finset K) (validated : K → Prop) [DecidablePred validated]
    (veto : K → Bool) (base enriched : P) (k : K) : P :=
  if k ∈ issued.filter validated ∧ veto k = false then enriched else base

theorem family_validated_publish_and_local_veto {K P : Type*} [DecidableEq K]
    (issued : Finset K) (validated : K → Prop) [DecidablePred validated]
    (veto : K → Bool) (base enriched : P) (hne : base ≠ enriched) (k₀ : K) :
    (∀ k, familyRead issued validated veto base enriched k = enriched ↔
        k ∈ issued ∧ validated k ∧ veto k = false) ∧
      familyRead issued validated (Function.update veto k₀ true) base enriched k₀ = base ∧
      (∀ k ≠ k₀, familyRead issued validated (Function.update veto k₀ true) base enriched k =
        familyRead issued validated veto base enriched k) := by
  refine ⟨?_, ?_, ?_⟩
  · intro k
    unfold familyRead
    by_cases h : k ∈ issued.filter validated ∧ veto k = false
    · simp_all [Finset.mem_filter]
    · simp_all [Finset.mem_filter]
  · unfold familyRead
    simp [Function.update_self]
  · intro k hk
    unfold familyRead
    simp [Function.update_of_ne hk]

end FamilyActiveProbe

section SymmetricModulatedLaw

open scoped BigOperators
open Finset

/-- First-order additive readout on separated condition and action coordinates. -/
def additiveReadout {I : Type*} [Fintype I] (u_s u_a w_s w_a : I → ℝ) : ℝ :=
  (∑ i, u_s i * w_s i) + (∑ i, u_a i * w_a i)

/-- Symmetric second-order context-modulated readout matching `phi_mod(s, a)`. -/
def modulatedReadout {I : Type*} [Fintype I] (u_s u_a g w_s w_a w_sa : I → ℝ) : ℝ :=
  (∑ i, u_s i * w_s i) + (∑ i, u_a i * w_a i) + (∑ i, (g i * u_a i) * w_sa i)

/-- Exact zero null-action block and invariant feature norm when `u_a = 0`. -/
theorem modulated_null_action_exact {I : Type*} [Fintype I]
    (u_s g w_s w_a w_sa : I → ℝ) :
    modulatedReadout u_s (fun _ => 0) g w_s w_a w_sa = (∑ i, u_s i * w_s i) ∧
      (∑ i : I, ((u_s i) ^ 2 + (0 : ℝ) ^ 2 + (g i * 0) ^ 2)) = ∑ i : I, (u_s i) ^ 2 := by
  constructor
  · unfold modulatedReadout
    simp
  · refine Finset.sum_congr rfl ?_
    intro i _
    ring

/-- Any bounded gate `|g i| ≤ 1` (such as `tanh`) keeps the 3-block squared feature norm
bounded by `‖u_s‖² + 2‖u_a‖²`, preserving ridge leverage stability. -/
theorem modulated_norm_bounded_leverage {I : Type*} [Fintype I]
    (u_s u_a g : I → ℝ) (hg : ∀ i, |g i| ≤ 1) :
    (∑ i : I, ((u_s i) ^ 2 + (u_a i) ^ 2 + (g i * u_a i) ^ 2)) ≤
      (∑ i : I, (u_s i) ^ 2) + 2 * (∑ i : I, (u_a i) ^ 2) := by
  have hterm : ∀ i : I, (u_s i) ^ 2 + (u_a i) ^ 2 + (g i * u_a i) ^ 2 ≤
      (u_s i) ^ 2 + 2 * (u_a i) ^ 2 := by
    intro i
    have hgi : (g i) ^ 2 ≤ 1 := by
      have hsq : |g i| ^ 2 ≤ (1 : ℝ) ^ 2 :=
        sq_le_sq' (by linarith [abs_nonneg (g i), hg i]) (hg i)
      simpa [sq_abs] using hsq
    have hua : 0 ≤ (u_a i) ^ 2 := sq_nonneg (u_a i)
    have hmul : (g i * u_a i) ^ 2 ≤ 1 * (u_a i) ^ 2 := by
      rw [mul_pow]
      exact mul_le_mul_of_nonneg_right hgi hua
    linarith
  have hsum := Finset.sum_le_sum (s := Finset.univ) (fun i _ => hterm i)
  calc
    (∑ i : I, ((u_s i) ^ 2 + (u_a i) ^ 2 + (g i * u_a i) ^ 2))
        ≤ ∑ i : I, ((u_s i) ^ 2 + 2 * (u_a i) ^ 2) := hsum
    _ = (∑ i : I, (u_s i) ^ 2) + ∑ i : I, (2 * (u_a i) ^ 2) := Finset.sum_add_distrib
    _ = (∑ i : I, (u_s i) ^ 2) + 2 * (∑ i : I, (u_a i) ^ 2) := by
        rw [Finset.mul_sum]

/-- Additive operators have context-invariant action slope; one symmetric modulated operator
both gates an action off/on (`0` vs `2 * ∑ u_a w_a`) and reverses action slope sign across states. -/
theorem modulated_single_operator_gates_and_reverses_slope {I : Type*} [Fintype I]
    (u_s1 u_s2 u_a w_s w_a : I → ℝ) :
    (additiveReadout u_s1 u_a w_s w_a - additiveReadout u_s1 (fun _ => 0) w_s w_a =
      additiveReadout u_s2 u_a w_s w_a - additiveReadout u_s2 (fun _ => 0) w_s w_a) ∧
    (modulatedReadout u_s1 u_a (fun _ => (-1 : ℝ)) w_s w_a w_a -
      modulatedReadout u_s1 (fun _ => 0) (fun _ => (-1 : ℝ)) w_s w_a w_a = 0) ∧
    (modulatedReadout u_s2 u_a (fun _ => (1 : ℝ)) w_s w_a w_a -
      modulatedReadout u_s2 (fun _ => 0) (fun _ => (1 : ℝ)) w_s w_a w_a =
      2 * (∑ i, u_a i * w_a i)) ∧
    ∀ w_sa : I → ℝ,
      (modulatedReadout u_s2 u_a (fun _ => (1 : ℝ)) w_s (fun _ => 0) w_sa -
        modulatedReadout u_s2 (fun _ => 0) (fun _ => (1 : ℝ)) w_s (fun _ => 0) w_sa) =
      -(modulatedReadout u_s1 u_a (fun _ => (-1 : ℝ)) w_s (fun _ => 0) w_sa -
        modulatedReadout u_s1 (fun _ => 0) (fun _ => (-1 : ℝ)) w_s (fun _ => 0) w_sa) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold additiveReadout
    simp
  · unfold modulatedReadout
    simp only [mul_zero, zero_mul, sum_const_zero, add_zero]
    have hneg : (∑ i : I, (-1 * u_a i) * w_a i) = -(∑ i : I, u_a i * w_a i) := by
      rw [← Finset.sum_neg_distrib]
      refine Finset.sum_congr rfl ?_
      intro i _
      ring
    linarith
  · unfold modulatedReadout
    simp only [mul_zero, zero_mul, sum_const_zero, add_zero, one_mul]
    ring
  · intro w_sa
    unfold modulatedReadout
    simp only [mul_zero, zero_mul, sum_const_zero, add_zero, one_mul]
    have hneg : (∑ i : I, (-1 * u_a i) * w_sa i) = -(∑ i : I, u_a i * w_sa i) := by
      rw [← Finset.sum_neg_distrib]
      refine Finset.sum_congr rfl ?_
      intro i _
      ring
    linarith

/-- Surface-distant perturbations orthogonal to `(w_s, w_sa)` preserve both the modulated
readout and the operator-sensitivity subspace inner product identically. -/
theorem operator_nullspace_invariance {I : Type*} [Fintype I]
    (u_s u_a g1 g2 w_s w_a w_sa delta c : I → ℝ)
    (hnull : ∀ i, (w_s i ≠ 0 ∨ w_sa i ≠ 0) → delta i = 0)
    (hgate : ∀ i, w_sa i ≠ 0 → g2 i = g1 i) :
    modulatedReadout (fun i => u_s i + delta i) u_a g2 w_s w_a w_sa =
      modulatedReadout u_s u_a g1 w_s w_a w_sa ∧
    (∑ i : I, ((w_s i) ^ 2 + (w_sa i) ^ 2) * (u_s i + delta i) * c i) =
      ∑ i : I, ((w_s i) ^ 2 + (w_sa i) ^ 2) * u_s i * c i := by
  constructor
  · unfold modulatedReadout
    have hs : (∑ i : I, (u_s i + delta i) * w_s i) = ∑ i : I, u_s i * w_s i := by
      refine Finset.sum_congr rfl ?_
      intro i _
      by_cases hw : w_s i = 0
      · simp [hw]
      · have hd : delta i = 0 := hnull i (Or.inl hw)
        simp [hd]
    have hsa : (∑ i : I, (g2 i * u_a i) * w_sa i) = ∑ i : I, (g1 i * u_a i) * w_sa i := by
      refine Finset.sum_congr rfl ?_
      intro i _
      by_cases hw : w_sa i = 0
      · simp [hw]
      · have hg : g2 i = g1 i := hgate i hw
        simp [hg]
    linarith
  · refine Finset.sum_congr rfl ?_
    intro i _
    by_cases hw : w_s i = 0 ∧ w_sa i = 0
    · simp [hw.1, hw.2]
    · have hne : w_s i ≠ 0 ∨ w_sa i ≠ 0 := not_and_or.mp hw
      have hd : delta i = 0 := hnull i hne
      simp [hd]

end SymmetricModulatedLaw

section ThreeTierDistillation

/-- Expected net loss of skipping recall under an upper bound `vor` on decision flip value,
versus paying `c_mem` to recall memory (both incur cheap gate fee `c_gate`). -/
def directSlowCost (c_gate vor : ℝ) : ℝ := c_gate + vor
def recallCost (c_gate c_mem : ℝ) : ℝ := c_gate + c_mem

/-- Theorem 1 (Confounded Constant Bias vs. Conditional Contrast):
There exist two distinct contexts `(s1, s2)` where a constant marginal shift `b > 0`
strictly improves held-out squared error over a zero baseline on BOTH contexts
(fooling naive cross-context marginal validation), yet conditional contrast
`(diag - offdiag)` is identically `0`; whereas a condition-modulated operator
reversing sign across contexts achieves strictly positive conditional contrast. -/
theorem confounded_bias_blocked_by_contrast_gate (b : ℝ) (hb : 0 < b) :
    -- Marginal cross-context gain is strictly positive for constant bias `b` on `(y1=b, y2=b)`
    ((0 - b) ^ 2 - (b - b) ^ 2 > 0 ∧ (0 - b) ^ 2 - (b - b) ^ 2 > 0) ∧
    -- Yet conditional contrast (diagonal vs off-diagonal negative squared error) is 0
    (((-(b - b) ^ 2) + (-(b - b) ^ 2)) - ((-(b - b) ^ 2) + (-(b - b) ^ 2)) = 0) ∧
    -- While true conditional contrast (`y1 = b, y2 = -b`, predictions `p1 = b, p2 = -b`) is strictly positive
    (((-(b - b) ^ 2) + (-((-b) - (-b)) ^ 2)) - ((-((-b) - b) ^ 2) + (-(b - (-b)) ^ 2)) = 8 * b ^ 2 ∧
      8 * b ^ 2 > 0) := by
  refine ⟨⟨by nlinarith, by nlinarith⟩, by ring, ⟨by ring, by nlinarith⟩⟩

/-- Simple exact piecewise-linear / sub-Gaussian surrogate for Value of Recall
`vor(sigma, margin) = max 0 (sigma - margin)` (strict upper bound on `sigma * L(margin / sigma)`
since `L(z) <= max(0, 1 - z)` for all `z >= 0` as `L(0) = 1/sqrt(2pi) < 1` and `L'(z) = -Phi(-z) >= -1`). -/
def vorBound (sigma margin : ℝ) : ℝ := max 0 (sigma - margin)

/-- Theorem 2 (Three-Tier Epistemic Gate Monotonicity & Cost Domination):
`vorBound` is antitone in slow margin `margin`, monotone in uncertainty `sigma`,
and whenever `vorBound sigma margin <= c_mem`, choosing Tier 0 (`direct_slow`)
achieves total expected cost `<=` Tier 1 (`memory_recall`). Similarly, when residual
value of external probe `vop <= c_ask`, Tier 1 (`memory_recall`) dominates Tier 2 (`external_probe`). -/
theorem three_tier_gate_monotone_and_cost_dominant
    (sigma1 sigma2 margin1 margin2 c_gate c_mem c_ask vop : ℝ)
    (hs : sigma1 ≤ sigma2) (hm : margin1 ≤ margin2)
    (h_direct : vorBound sigma1 margin2 ≤ c_mem)
    (h_mem : vop ≤ c_ask) :
    vorBound sigma1 margin2 ≤ vorBound sigma2 margin1 ∧
    directSlowCost c_gate (vorBound sigma1 margin2) ≤ recallCost c_gate c_mem ∧
    c_gate + c_mem + vop ≤ c_gate + c_mem + c_ask := by
  refine ⟨?_, ?_, ?_⟩
  · unfold vorBound
    exact max_le_max le_rfl (by linarith)
  · unfold directSlowCost recallCost
    linarith
  · linarith

/-- Theorem 3 (Localized Counterexample Veto Re-opens Closed Gate):
If a closed Tier-0 gate (`vorBound sigma_slow margin <= c_mem`) receives a local
counterexample veto that sets `sigma_eff = max sigma_slow sigma_veto` with
`sigma_veto > margin + c_mem`, the gate strictly re-opens (`vorBound sigma_eff margin > c_mem`),
while an unaffected sibling subspace with unchanged `sigma_other` stays closed. -/
theorem counterexample_veto_reopens_locally
    (sigma_slow sigma_veto sigma_other margin margin_other c_mem : ℝ)
    (_h_closed : vorBound sigma_slow margin ≤ c_mem)
    (h_other_closed : vorBound sigma_other margin_other ≤ c_mem)
    (h_veto : margin + c_mem < sigma_veto) :
    c_mem < vorBound (max sigma_slow sigma_veto) margin ∧
    vorBound sigma_other margin_other ≤ c_mem := by
  constructor
  · unfold vorBound
    have h1 : c_mem < sigma_veto - margin := by linarith
    have h2 : sigma_veto - margin ≤ max sigma_slow sigma_veto - margin := by
      have := le_max_right sigma_slow sigma_veto
      linarith
    exact lt_of_lt_of_le (lt_of_lt_of_le h1 h2) (le_max_right 0 _)
  · exact h_other_closed

/-- Theorem 4 (Cumulative Three-Tier Cost Savings Across a Recurring Law Family):
On `K = k_ask + k_mem + k_direct` problems in a family with `0 <= c_gate < c_mem < c_ask`,
once slow-weight distillation transitions `k_direct > 0` problems to Tier 0 and
cognitive offloading handles `k_mem > 0` problems at Tier 1, cumulative cost
strictly beats both always-probing and always-recalling-after-initial-probe. -/
theorem three_tier_cumulative_cost_savings
    (k_ask k_mem k_direct : ℕ) (c_gate c_mem c_ask : ℝ)
    (h_nonneg : 0 ≤ c_gate) (h_ord1 : c_gate < c_mem) (h_ord2 : c_mem < c_ask)
    (hk_mem : 0 < k_mem) (hk_dir : 0 < k_direct) :
    let K : ℝ := (k_ask : ℝ) + (k_mem : ℝ) + (k_direct : ℝ)
    let cost_three_tier := (k_ask : ℝ) * (c_gate + c_mem + c_ask) +
                           (k_mem : ℝ) * (c_gate + c_mem) +
                           (k_direct : ℝ) * c_gate
    let cost_always_recall := (k_ask : ℝ) * (c_gate + c_mem + c_ask) +
                              ((k_mem : ℝ) + (k_direct : ℝ)) * (c_gate + c_mem)
    let cost_always_ask := K * (c_gate + c_mem + c_ask)
    cost_three_tier < cost_always_recall ∧ cost_always_recall < cost_always_ask := by
  dsimp only
  have hmem_pos : (0 : ℝ) < (k_mem : ℝ) := Nat.cast_pos.mpr hk_mem
  have hdir_pos : (0 : ℝ) < (k_direct : ℝ) := Nat.cast_pos.mpr hk_dir
  have hcmem_pos : 0 < c_mem := by linarith
  have hcask_pos : 0 < c_ask := by linarith
  constructor
  · have hdiff : (k_ask : ℝ) * (c_gate + c_mem + c_ask) +
        ((k_mem : ℝ) + (k_direct : ℝ)) * (c_gate + c_mem) -
        ((k_ask : ℝ) * (c_gate + c_mem + c_ask) +
          (k_mem : ℝ) * (c_gate + c_mem) + (k_direct : ℝ) * c_gate) =
        (k_direct : ℝ) * c_mem := by ring
    have hpos : 0 < (k_direct : ℝ) * c_mem := mul_pos hdir_pos hcmem_pos
    linarith
  · have hdiff : ((k_ask : ℝ) + (k_mem : ℝ) + (k_direct : ℝ)) * (c_gate + c_mem + c_ask) -
        ((k_ask : ℝ) * (c_gate + c_mem + c_ask) +
          ((k_mem : ℝ) + (k_direct : ℝ)) * (c_gate + c_mem)) =
        ((k_mem : ℝ) + (k_direct : ℝ)) * c_ask := by ring
    have hsum_pos : 0 < (k_mem : ℝ) + (k_direct : ℝ) := by linarith
    have hpos : 0 < ((k_mem : ℝ) + (k_direct : ℝ)) * c_ask := mul_pos hsum_pos hcask_pos
    linarith

end ThreeTierDistillation

section ProtectedResponseWrite

/-- The dual solve combines rows of a projected design. Its weight correction
leaves all protected inputs unchanged when that design annihilates them. -/
theorem response_write_preserves_held {q f p d : ℕ}
    (X : Matrix (Fin q) (Fin f) ℝ) (held : Matrix (Fin f) (Fin p) ℝ)
    (coeff : Matrix (Fin d) (Fin q) ℝ) (h : X * held = 0) :
    (coeff * X) * held = 0 := by
  rw [Matrix.mul_assoc, h, Matrix.mul_zero]

/-- Capping the step at or below the precision-weighted ray minimizer
retains a strict reduction in the admitted quadratic. -/
theorem response_write_precision_decreases (step alignment curvature : ℝ)
    (hs : 0 < step) (hc : 0 < curvature) (hcap : step * curvature ≤ alignment) :
    0 < step * alignment - step ^ 2 * curvature / 2 := by
  have ha : 0 < alignment := lt_of_lt_of_le (mul_pos hs hc) hcap
  have h := mul_le_mul_of_nonneg_left hcap hs.le
  nlinarith [mul_pos hs ha]

end ProtectedResponseWrite

section ChoiceSensitiveProtectedWrite

/-- Combining an admitted dual response direction `C * X` with a choice-sensitivity
rank-1 correction `v * u` preserves all held contexts `Z` whenever both projected
designs annihilate `Z`. -/
theorem choice_sensitive_write_preserves_held {q f p d : ℕ}
    (X : Matrix (Fin q) (Fin f) ℝ) (u : Matrix (Fin 1) (Fin f) ℝ)
    (Z : Matrix (Fin f) (Fin p) ℝ)
    (C : Matrix (Fin d) (Fin q) ℝ) (v : Matrix (Fin d) (Fin 1) ℝ)
    (hX : X * Z = 0) (hu : u * Z = 0) :
    (C * X + v * u) * Z = 0 := by
  rw [Matrix.add_mul, Matrix.mul_assoc, hX, Matrix.mul_zero,
      Matrix.mul_assoc, hu, Matrix.mul_zero, add_zero]

/-- Along the local value sensitivity `g` and projected input contrast `u`, a rank-1
step `ΔW_{ij} = η * g_i * u_j` produces an exact positive linearized margin gain
`η * ‖g‖² * ‖u‖² > 0` whenever both sensitivity and contrast are nonzero. -/
theorem choice_sensitive_write_increases_verified_margin {d f : ℕ}
    (g : Fin d → ℝ) (u : Fin f → ℝ) (η : ℝ)
    (hg : 0 < ∑ i, (g i) ^ 2) (hu : 0 < ∑ j, (u j) ^ 2) (hη : 0 < η) :
    (∑ i, g i * (∑ j, (η * g i * u j) * u j)) = η * (∑ i, (g i) ^ 2) * (∑ j, (u j) ^ 2) ∧
    0 < η * (∑ i, (g i) ^ 2) * (∑ j, (u j) ^ 2) := by
  have hsum :
      (∑ i, g i * (∑ j, (η * g i * u j) * u j)) =
        η * (∑ i, (g i) ^ 2) * (∑ j, (u j) ^ 2) := by
    have hinner : ∀ i : Fin d,
        g i * (∑ j, (η * g i * u j) * u j) = η * (g i) ^ 2 * (∑ j, (u j) ^ 2) := by
      intro i
      have hj : (∑ j : Fin f, (η * g i * u j) * u j) =
          (η * g i) * (∑ j : Fin f, (u j) ^ 2) := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl ?_
        intro j _
        ring
      rw [hj]
      ring
    calc
      (∑ i, g i * (∑ j, (η * g i * u j) * u j))
          = ∑ i, (η * (g i) ^ 2 * (∑ j, (u j) ^ 2)) := by
              refine Finset.sum_congr rfl ?_
              intro i _
              exact hinner i
      _ = (∑ i, (g i) ^ 2) * (η * (∑ j, (u j) ^ 2)) := by
            rw [Finset.sum_mul]
            refine Finset.sum_congr rfl ?_
            intro i _
            ring
      _ = η * (∑ i, (g i) ^ 2) * (∑ j, (u j) ^ 2) := by ring
  exact ⟨hsum, mul_pos (mul_pos hη hg) hu⟩

/-- Discrete decision re-check gate with safe fallback: committing only when held drift
is zero, response quadratic strictly decreases, and verified winner margin is kept or
improved guarantees invariant safety whether the gate accepts or falls back. -/
theorem choice_sensitive_discrete_recheck_safe
    (accept : Bool) (held_drift q_before q_after m_before m_after : ℝ)
    (h_accept : accept = true →
      held_drift = 0 ∧ q_after < q_before ∧
      (0 < m_before → 0 < m_after) ∧ (m_before ≤ 0 → m_before ≤ m_after)) :
    let commit_drift := if accept then held_drift else 0
    let commit_loss := if accept then q_after else q_before
    let commit_margin := if accept then m_after else m_before
    commit_drift = 0 ∧ commit_loss ≤ q_before ∧
    (0 < m_before → 0 < commit_margin) ∧ (m_before ≤ 0 → m_before ≤ commit_margin) ∧
    (accept = true → commit_loss < q_before) := by
  dsimp only
  cases accept with
  | false =>
    exact ⟨rfl, le_rfl, fun h => h, fun _ => le_rfl, fun h => Bool.noConfusion h⟩
  | true =>
    rcases h_accept rfl with ⟨hd, hq, hpos, hnonpos⟩
    exact ⟨hd, hq.le, hpos, hnonpos, fun _ => hq⟩

end ChoiceSensitiveProtectedWrite

/-- A late outcome discriminates the earlier and later response predictions
only through a conditional interaction. Marginal offsets for each outcome
or each query cancel from the difference used in the write gate. -/
theorem across_receipts_conditional_contrast
    (earlyEarly earlyLate lateEarly lateLate rowEarly rowLate colEarly colLate : ℝ) :
    (earlyEarly + rowEarly + colEarly - (lateEarly + rowLate + colEarly)) -
      (earlyLate + rowEarly + colLate - (lateLate + rowLate + colLate)) =
      (earlyEarly + lateLate) - (earlyLate + lateEarly) := by ring

/-- Material from an earlier receipt can qualify a delayed write only if the
new label clears both frozen comparisons. The costed access to the earlier
receipt and the provenance of the predictions are premises of its use. -/
theorem across_receipts_strict_paired_use
    (full cut earlyEarly earlyLate lateEarly lateLate : ℝ)
    (useful : 0 < full - cut)
    (distinguishes : lateEarly + earlyLate < earlyEarly + lateLate) :
    cut < full ∧ earlyLate - lateLate < earlyEarly - lateEarly := by
  constructor <;> linarith

/-- A proven or calibrated simultaneous score envelope is sufficient to keep a
strictly separated winner. Establishing coverage of the envelope is a
separate obligation on the actual decision scope. -/
theorem slow_response_preserves_choice {ι : Type*} (slow full : ι → ℝ)
    (winner : ι) (error : ℝ)
    (henvelope : ∀ a, |full a - slow a| ≤ error)
    (hmargin : ∀ a, a ≠ winner → 2 * error < slow winner - slow a) :
    ∀ a, a ≠ winner → full a < full winner := by
  intro a ha
  have hw := (abs_le.mp (henvelope winner)).1
  have hlo := (abs_le.mp (henvelope a)).2
  linarith [hmargin a ha]

section SlowReadoutWholeLoopClosure

/-- Scaling a combined direction `Δ` orthogonal to both held contexts `Z` and memory anchors `M`
by a curvature- and norm-bounded trust factor `α ∈ (0, min(imp / curv, trust_cap / norm_δ)]`
keeps both zero-drift invariants exact, stays within the trust cap, and strictly reduces the
precision-weighted quadratic residual. -/
theorem curvature_bounded_trust_write_preserves_anchors_and_decreases_loss
    {p m f d : ℕ}
    (Z : Matrix (Fin p) (Fin f) ℝ) (M : Matrix (Fin m) (Fin f) ℝ)
    (Δ : Matrix (Fin f) (Fin d) ℝ)
    (α imp curv trust_cap norm_δ : ℝ)
    (hZ : Z * Δ = 0) (hM : M * Δ = 0)
    (hα : 0 < α) (hc : 0 < curv)
    (hcurv : α * curv ≤ imp) (hcap : α * norm_δ ≤ trust_cap) :
    Z * (α • Δ) = 0 ∧ M * (α • Δ) = 0 ∧
    0 < α * imp - α ^ 2 * curv / 2 ∧ α * norm_δ ≤ trust_cap := by
  refine ⟨?_, ?_, ?_, hcap⟩
  · rw [Matrix.mul_smul, hZ, smul_zero]
  · rw [Matrix.mul_smul, hM, smul_zero]
  · exact response_write_precision_decreases α imp curv hα hc hcurv

/-- Under a witnessed value envelope `|full a - slow a| ≤ ε` and strict margin `2ε < slow w - slow a`,
taking `direct_slow` selects the identical discrete winner as `full` while strictly saving the
response-fit computation cost `c_fit > 0`. -/
theorem value_envelope_witness_preserves_winner_and_saves_fit
    {ι : Type*} (slow full : ι → ℝ) (winner : ι)
    (ε c_slow c_fit : ℝ)
    (hfit : 0 < c_fit)
    (henvelope : ∀ a, |full a - slow a| ≤ ε)
    (hmargin : ∀ a, a ≠ winner → 2 * ε < slow winner - slow a) :
    (∀ a, a ≠ winner → full a < full winner) ∧ c_slow < c_slow + c_fit := by
  exact ⟨slow_response_preserves_choice slow full winner ε henvelope hmargin, by linarith⟩

/-- An operator-subspace projection `P` annihilating orthogonal nuisance `u` preserves projected
coordinates `P *ᵥ (x + u) = P *ᵥ x` for unseen family members, while activating a local counterexample
veto forces full inquiry on the exception member without blocking fast-path savings on an un-vetoed
sibling. -/
theorem subspace_coverage_with_local_veto_separates_exception
    {k f : ℕ} (P : Matrix (Fin k) (Fin f) ℝ) (x u : Fin f → ℝ)
    (veto_m veto_s : Bool) (c_slow c_full : ℝ)
    (hPu : P.mulVec u = 0)
    (hm : veto_m = true) (hs : veto_s = false) (hcost : c_slow < c_full) :
    let cost_m := if veto_m then c_full else c_slow
    let cost_s := if veto_s then c_full else c_slow
    P.mulVec (x + u) = P.mulVec x ∧
    cost_m = c_full ∧ cost_s = c_slow ∧ cost_s < cost_m := by
  subst hm hs
  refine ⟨?_, rfl, rfl, hcost⟩
  rw [Matrix.mulVec_add, hPu, add_zero]

end SlowReadoutWholeLoopClosure

section FamilyScopeAndLocalReopen

/-- Pooling witnesses at consolidated law-family scope while keeping veto keys strictly local to each
member forces an exception member `m` (`veto_m = true`) to reopen and pay `c_full`, while an
un-vetoed family sibling `s` (`veto_s = false`) retains the fast-path cost `c_slow < c_full`. -/
theorem family_pooled_witness_with_local_veto_preserves_sibling_skip
    (veto_m veto_s : Bool) (c_slow c_full : ℝ)
    (hm : veto_m = true) (hs : veto_s = false) (hcost : c_slow < c_full) :
    let cost_m := if veto_m then c_full else c_slow
    let cost_s := if veto_s then c_full else c_slow
    cost_m = c_full ∧ cost_s = c_slow ∧ cost_s < cost_m := by
  subst hm hs
  exact ⟨rfl, rfl, hcost⟩

/-- A local anchor error bound `ε_local ≤ ε_max` detects an exception error `err` whenever
`ε_local < err ≤ ε_max`, whereas the global maximum bound misses the counterexample. -/
theorem local_anchor_bound_strictly_tighter_than_global_max
    (ε_local ε_max err : ℝ)
    (_hbound : ε_local ≤ ε_max)
    (hlocal : ε_local < err)
    (hmax : err ≤ ε_max) :
    ε_local < err ∧ ¬ (ε_max < err) := by
  exact ⟨hlocal, not_lt.mpr hmax⟩

/-- When the learned slow correction `δ = slow - prior_base` degrades accuracy relative to
`prior_base` (`2 * ∑ i, (actual i - base i) * δ i < ∑ i, (δ i) ^ 2`), squared error increases
strictly (`error > base_error`), triggering immediate local reopening. -/
theorem correction_reversal_triggers_local_reopen
    {d : ℕ} (actual base δ : Fin d → ℝ)
    (hrev : 2 * ∑ i, (actual i - base i) * δ i < ∑ i, (δ i) ^ 2) :
    ∑ i, (actual i - base i) ^ 2 < ∑ i, (actual i - (base i + δ i)) ^ 2 := by
  have hpoint : ∀ i : Fin d,
      (actual i - (base i + δ i)) ^ 2 =
        (actual i - base i) ^ 2 - 2 * ((actual i - base i) * δ i) + (δ i) ^ 2 := by
    intro i
    ring
  simp_rw [hpoint, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
  linarith

/-- If `slow` and `actual` sit on opposite sides of the contrast hyperplane splitting two
observed branch outcomes `y_pos` and `y_neg`, then `slow` is strictly closer to `y_pos` while
`actual` is strictly closer to `y_neg`, establishing branch reversal even when scalar MSE drift
stays below isotropic noise. -/
theorem contrast_hyperplane_flip_separates_branches
    {d : ℕ} (y_pos y_neg slow actual : Fin d → ℝ)
    (hslow : 0 < ∑ i, (slow i - (y_pos i + y_neg i) / 2) * (y_pos i - y_neg i))
    (hact : ∑ i, (actual i - (y_pos i + y_neg i) / 2) * (y_pos i - y_neg i) < 0) :
    ∑ i, (slow i - y_pos i) ^ 2 < ∑ i, (slow i - y_neg i) ^ 2 ∧
    ∑ i, (actual i - y_neg i) ^ 2 < ∑ i, (actual i - y_pos i) ^ 2 := by
  have hid : ∀ z : Fin d → ℝ,
      ∑ i, (z i - y_neg i) ^ 2 - ∑ i, (z i - y_pos i) ^ 2 =
        2 * ∑ i, (z i - (y_pos i + y_neg i) / 2) * (y_pos i - y_neg i) := by
    intro z
    rw [← Finset.sum_sub_distrib, Finset.mul_sum]
    refine Finset.sum_congr rfl ?_
    intro i _
    ring
  constructor <;> linarith [hid slow, hid actual]

end FamilyScopeAndLocalReopen

section ActiveSecondContactAndBalancedWrite

/-- When every prior hypothesis agrees on the same best action (`v01 ≤ v00` and `v11 ≤ v10`),
both posterior branches keep action `0` optimal, so single-witness EVSI vanishes identically
and any inquiry cost `c_ask > 0` yields strictly negative net inquiry value. -/
theorem single_witness_evsi_zero_when_winner_invariant
    (π₀ π₁ p₀ p₁ v00 v01 v10 v11 c_ask : ℝ)
    (hπ₀ : 0 ≤ π₀) (hπ₁ : 0 ≤ π₁)
    (hp₀ : 0 ≤ p₀) (hp₀' : p₀ ≤ 1)
    (hp₁ : 0 ≤ p₁) (hp₁' : p₁ ≤ 1)
    (hv0 : v01 ≤ v00) (hv1 : v11 ≤ v10)
    (hc : 0 < c_ask) :
    let evsi :=
      max (π₀ * p₀ * v00 + π₁ * p₁ * v10) (π₀ * p₀ * v01 + π₁ * p₁ * v11) +
      max (π₀ * (1 - p₀) * v00 + π₁ * (1 - p₁) * v10) (π₀ * (1 - p₀) * v01 + π₁ * (1 - p₁) * v11) -
      max (π₀ * v00 + π₁ * v10) (π₀ * v01 + π₁ * v11)
    evsi = 0 ∧ evsi - c_ask < 0 := by
  have h1 : π₀ * p₀ * v01 + π₁ * p₁ * v11 ≤ π₀ * p₀ * v00 + π₁ * p₁ * v10 := by
    have ha : 0 ≤ π₀ * p₀ := mul_nonneg hπ₀ hp₀
    have hb : 0 ≤ π₁ * p₁ := mul_nonneg hπ₁ hp₁
    nlinarith
  have h2 :
      π₀ * (1 - p₀) * v01 + π₁ * (1 - p₁) * v11 ≤
        π₀ * (1 - p₀) * v00 + π₁ * (1 - p₁) * v10 := by
    have ha : 0 ≤ π₀ * (1 - p₀) := mul_nonneg hπ₀ (sub_nonneg.mpr hp₀')
    have hb : 0 ≤ π₁ * (1 - p₁) := mul_nonneg hπ₁ (sub_nonneg.mpr hp₁')
    nlinarith
  have h3 : π₀ * v01 + π₁ * v11 ≤ π₀ * v00 + π₁ * v10 := by nlinarith
  have hevsi :
      max (π₀ * p₀ * v00 + π₁ * p₁ * v10) (π₀ * p₀ * v01 + π₁ * p₁ * v11) +
        max (π₀ * (1 - p₀) * v00 + π₁ * (1 - p₁) * v10) (π₀ * (1 - p₀) * v01 + π₁ * (1 - p₁) * v11) -
        max (π₀ * v00 + π₁ * v10) (π₀ * v01 + π₁ * v11) = 0 := by
    rw [max_eq_left h1, max_eq_left h2, max_eq_left h3]
    ring
  exact ⟨hevsi, by linarith⟩

/-- When opposing modes reverse the optimal action (`v01 < v00`, `v10 < v11`) and an inquiry or
reference separates posterior outcomes (`h0`, `h1`), EVSI is strictly positive even from a single
verified first witness. -/
theorem single_witness_evsi_strict_when_posterior_flips_winner
    (π₀ π₁ p₀ p₁ v00 v01 v10 v11 : ℝ)
    (_hv0 : v01 < v00) (_hv1 : v10 < v11)
    (h0 : π₁ * p₁ * (v11 - v10) < π₀ * p₀ * (v00 - v01))
    (h1 : π₀ * (1 - p₀) * (v00 - v01) < π₁ * (1 - p₁) * (v11 - v10)) :
    0 <
      max (π₀ * p₀ * v00 + π₁ * p₁ * v10) (π₀ * p₀ * v01 + π₁ * p₁ * v11) +
      max (π₀ * (1 - p₀) * v00 + π₁ * (1 - p₁) * v10) (π₀ * (1 - p₀) * v01 + π₁ * (1 - p₁) * v11) -
      max (π₀ * v00 + π₁ * v10) (π₀ * v01 + π₁ * v11) := by
  have ha : π₀ * p₀ * v01 + π₁ * p₁ * v11 < π₀ * p₀ * v00 + π₁ * p₁ * v10 := by linarith
  have hb :
      π₀ * (1 - p₀) * v00 + π₁ * (1 - p₁) * v10 <
        π₀ * (1 - p₀) * v01 + π₁ * (1 - p₁) * v11 := by linarith
  rw [max_eq_left (le_of_lt ha), max_eq_right (le_of_lt hb)]
  rcases le_or_gt (π₀ * v00 + π₁ * v10) (π₀ * v01 + π₁ * v11) with hprior | hprior
  · rw [max_eq_right hprior]
    linarith
  · rw [max_eq_left (le_of_lt hprior)]
    linarith

/-- With an imbalanced `n_maj : 1` branch ratio (`n_maj > 1`), unweighted MSE pulls the shared
readout toward the majority outcome `y_maj`, whereas inverse-cluster balancing yields exact
midpoint equilibrium `(y_maj + y_min) / 2` with equal squared residual on both causal branches. -/
theorem inverse_cluster_balanced_loss_equalizes_minority_branch
    (n_maj y_maj y_min : ℝ)
    (hn : 1 < n_maj) (hy : y_maj ≠ y_min) :
    let μ_unw := (n_maj * y_maj + y_min) / (n_maj + 1)
    let μ_bal := ((1 / (2 * n_maj)) * n_maj * y_maj + (1 / 2) * y_min) /
      ((1 / (2 * n_maj)) * n_maj + (1 / 2))
    (μ_unw - y_maj) ^ 2 < (μ_unw - y_min) ^ 2 ∧
    μ_bal = (y_maj + y_min) / 2 ∧
    (μ_bal - y_maj) ^ 2 = (μ_bal - y_min) ^ 2 := by
  have hn_pos : 0 < n_maj := by linarith
  have hn1_pos : 0 < n_maj + 1 := by linarith
  have hn_ne : n_maj ≠ 0 := ne_of_gt hn_pos
  have hn1_ne : n_maj + 1 ≠ 0 := ne_of_gt hn1_pos
  have hdiff2 : 0 < (y_maj - y_min) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr hy)
  have hunw :
      ((n_maj * y_maj + y_min) / (n_maj + 1) - y_maj) ^ 2 <
        ((n_maj * y_maj + y_min) / (n_maj + 1) - y_min) ^ 2 := by
    have hdiff :
        ((n_maj * y_maj + y_min) / (n_maj + 1) - y_min) ^ 2 -
          ((n_maj * y_maj + y_min) / (n_maj + 1) - y_maj) ^ 2 =
          (n_maj - 1) * (y_maj - y_min) ^ 2 / (n_maj + 1) := by
      field_simp [hn1_ne]
      ring
    have hpos : 0 < (n_maj - 1) * (y_maj - y_min) ^ 2 / (n_maj + 1) := by
      exact div_pos (mul_pos (by linarith) hdiff2) hn1_pos
    linarith
  have hbal :
      ((1 / (2 * n_maj)) * n_maj * y_maj + (1 / 2) * y_min) /
          ((1 / (2 * n_maj)) * n_maj + (1 / 2)) = (y_maj + y_min) / 2 := by
    field_simp [hn_ne]
    ring
  refine ⟨hunw, hbal, ?_⟩
  rw [hbal]
  ring

/-- Once covered follow-up siblings `k_cov` satisfy `2 * c_probe < k_cov * (c_full - c_direct)`,
amortized cumulative total cost across initial contacts, covered fast-path hits, and full
exception verification is strictly below always paying `c_full`. -/
theorem amortized_second_contact_cumulative_cost_advantage
    (c_probe c_direct c_full k_cov k_exc : ℝ)
    (_hprobe : 0 < c_probe) (_hdirect0 : 0 ≤ c_direct) (_hdirect : c_direct < c_full)
    (hbe : 2 * c_probe < k_cov * (c_full - c_direct)) :
    let K := 2 + k_cov + k_exc
    2 * (c_full + c_probe) + k_cov * c_direct + k_exc * c_full < K * c_full := by
  dsimp only
  linarith

end ActiveSecondContactAndBalancedWrite

#print axioms primal_dual_bridge
#print axioms primal_dual_operator_eq
#print axioms primal_dual_mean_eq
#print axioms primal_dual_leverage_eq
#print axioms primal_dual_scatter_eq
#print axioms primal_dual_quadrature_eq
#print axioms non_destructive_share_preserves_evidence
#print axioms consolidated_family_with_local_veto_saves_cost
#print axioms family_probe_monotone_in_consolidated_scope
#print axioms family_probe_strict_when_cross_condition_flips
#print axioms family_validated_publish_and_local_veto
#print axioms modulated_null_action_exact
#print axioms modulated_norm_bounded_leverage
#print axioms modulated_single_operator_gates_and_reverses_slope
#print axioms operator_nullspace_invariance
#print axioms confounded_bias_blocked_by_contrast_gate
#print axioms three_tier_gate_monotone_and_cost_dominant
#print axioms counterexample_veto_reopens_locally
#print axioms three_tier_cumulative_cost_savings
#print axioms response_write_preserves_held
#print axioms response_write_precision_decreases
#print axioms slow_response_preserves_choice
#print axioms choice_sensitive_write_preserves_held
#print axioms choice_sensitive_write_increases_verified_margin
#print axioms choice_sensitive_discrete_recheck_safe
#print axioms across_receipts_conditional_contrast
#print axioms across_receipts_strict_paired_use
#print axioms curvature_bounded_trust_write_preserves_anchors_and_decreases_loss
#print axioms value_envelope_witness_preserves_winner_and_saves_fit
#print axioms subspace_coverage_with_local_veto_separates_exception
#print axioms family_pooled_witness_with_local_veto_preserves_sibling_skip
#print axioms local_anchor_bound_strictly_tighter_than_global_max
#print axioms correction_reversal_triggers_local_reopen
#print axioms contrast_hyperplane_flip_separates_branches
#print axioms single_witness_evsi_zero_when_winner_invariant
#print axioms single_witness_evsi_strict_when_posterior_flips_winner
#print axioms inverse_cluster_balanced_loss_equalizes_minority_branch
#print axioms amortized_second_contact_cumulative_cost_advantage

end CGB.LawConsolidation
