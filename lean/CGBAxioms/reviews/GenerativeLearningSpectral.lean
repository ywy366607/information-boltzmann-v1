import Mathlib.Analysis.ODE.Gronwall
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Topology.Algebra.InfiniteSum.ENNReal
import Mathlib.Algebra.Order.Star.Real

/-!
# Target-relevant spectral contracts for MengLi's generative learning

Real matrices of arbitrary finite size, summable countably many error modes, and
resource-time trajectories replace the earlier Nat-only trace abstraction.

Runtime binding:
* `gram`: `PrimalSufficientStats.s_xx = Xᵀ W X`, BEFORE a ridge is added.
* `pullback`: shared generator / target Jacobian in one locked coordinate frame.
* `CoerciveOn`: a specified target subspace, including all of its null directions.
* the step size and operator are the executed update (including CPD/projection),
  not a convenient gradient-only substitute.

The modal gap iff theorem concerns a FIXED nonnegative sum of exponential modes.
The full matrix step theorem allows noncommuting and time-varying operators.
Neither theorem declares that an arbitrary low-dimensional program has a gap.
-/

noncomputable section
open Finset Matrix Real Set
open scoped BigOperators

namespace CGB.GenerativeLearningSpectral

section MatrixContracts
variable {I J K : Type*} [Fintype I] [Fintype J] [Fintype K]

def normSq (x : I → ℝ) : ℝ := x ⬝ᵥ x
def quadratic (A : Matrix I I ℝ) (x : I → ℝ) : ℝ := x ⬝ᵥ (A *ᵥ x)

/-- A target is specified by the image of B, not by throwing away small eigenvalues. -/
def CoerciveOn (A : Matrix I I ℝ) (B : Matrix I J ℝ) (g : ℝ) : Prop :=
  ∀ z, g * normSq (B *ᵥ z) ≤ quadratic A (B *ᵥ z)

def Coercive (A : Matrix I I ℝ) (g : ℝ) : Prop :=
  ∀ x, g * normSq x ≤ quadratic A x

theorem normSq_nonneg (x : I → ℝ) : 0 ≤ normSq x := by
  exact Finset.sum_nonneg (fun i _ => mul_self_nonneg (x i))

theorem normSq_pos {x : I → ℝ} (hx : x ≠ 0) : 0 < normSq x := by
  have hsome : ∃ i, x i ≠ 0 := by
    by_contra h
    push Not at h
    exact hx (funext h)
  obtain ⟨i, hi⟩ := hsome
  have hterm : 0 < x i * x i := mul_self_pos.mpr hi
  exact lt_of_lt_of_le hterm
    (Finset.single_le_sum (fun j _ => mul_self_nonneg (x j)) (Finset.mem_univ i))

/-- Exact pullback of target error: this binds sharing to the actual target map. -/
theorem quadratic_pullback (W : Matrix I I ℝ) (G : Matrix I J ℝ) (z : J → ℝ) :
    quadratic (Gᵀ * W * G) z = quadratic W (G *ᵥ z) := by
  unfold quadratic
  rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec,
    Matrix.dotProduct_mulVec, Matrix.vecMul_transpose]

def gram [DecidableEq K] (X : Matrix K I ℝ) (w : K → ℝ) : Matrix I I ℝ :=
  Xᵀ * Matrix.diagonal w * X

/-- The exact S_xx quadratic form; no data-dependent approximation is used. -/
theorem gram_quadratic [DecidableEq K] (X : Matrix K I ℝ) (w : K → ℝ) (x : I → ℝ) :
    quadratic (gram X w) x = ∑ k, w k * (X *ᵥ x) k ^ 2 := by
  classical
  rw [gram, quadratic_pullback]
  simp only [quadratic, dotProduct, Matrix.mulVec_diagonal]
  apply Finset.sum_congr rfl
  intro k _
  ring

theorem gram_posSemidef [DecidableEq K] (X : Matrix K I ℝ) (w : K → ℝ) (hw : ∀ k, 0 ≤ w k) :
    (gram X w).PosSemidef := by
  classical
  simpa only [gram, Matrix.conjTranspose_eq_transpose_of_trivial] using
    (Matrix.PosSemidef.diagonal hw).conjTranspose_mul_mul_same X

/-- Repetition increases evidence only in directions actually reached by the design. -/
theorem unseen_target_direction_blocks_gap [DecidableEq K] (X : Matrix K I ℝ) (w : K → ℝ)
    (B : Matrix I J ℝ) (z : J → ℝ) (hz : B *ᵥ z ≠ 0)
    (hunseen : X *ᵥ (B *ᵥ z) = 0) {g : ℝ} (hg : 0 < g) :
    ¬ CoerciveOn (gram X w) B g := by
  intro h
  have hq := h z
  rw [gram_quadratic, hunseen] at hq
  simp only [Pi.zero_apply, zero_pow (by decide : 2 ≠ 0), mul_zero, sum_const_zero] at hq
  exact (not_le_of_gt (mul_pos hg (normSq_pos hz))) hq

/-- Full real-matrix trace obstruction, valid on any finite target coordinate system. -/
theorem coercivity_trace_budget [DecidableEq I] (A : Matrix I I ℝ) (g budget : ℝ)
    (hg : Coercive A g) (hbudget : Matrix.trace A ≤ budget) :
    (Fintype.card I : ℝ) * g ≤ budget := by
  have hd : ∀ i, g ≤ A i i := by
    intro i
    have h := hg (Pi.single i 1)
    simpa [normSq, quadratic, single_dotProduct, Matrix.mulVec_single] using h
  calc
    (Fintype.card I : ℝ) * g = ∑ _ : I, g := by simp
    _ ≤ ∑ i, A i i := Finset.sum_le_sum (fun i _ => hd i)
    _ ≤ budget := hbudget

/-- Fixed trace budget forbids one positive uniform rate on unbounded independent dimensions. -/
theorem no_uniform_gap_for_unbounded_independent_directions (g budget : ℝ)
    (A : ∀ n : ℕ, Matrix (Fin n) (Fin n) ℝ)
    (hgap : ∀ n, Coercive (A n) g)
    (hbudget : ∀ n, Matrix.trace (A n) ≤ budget) : g ≤ 0 := by
  by_contra h
  have hg : 0 < g := lt_of_not_ge h
  obtain ⟨n, hn⟩ := exists_nat_gt (budget / g)
  have hb := coercivity_trace_budget (A n) g budget (hgap n) (hbudget n)
  simp only [Fintype.card_fin] at hb
  have : budget < (n : ℝ) * g := (div_lt_iff₀ hg).mp hn
  linarith

/-- Adding a positive-semidefinite batch of shared evidence preserves every certified direction. -/
theorem shared_evidence_preserves_coercivity (A H : Matrix I I ℝ) (g : ℝ)
    (hA : Coercive A g) (hH : H.PosSemidef) : Coercive (A + H) g := by
  intro x
  have hh : 0 ≤ quadratic H x := by
    simpa [quadratic] using hH.dotProduct_mulVec_nonneg x
  simpa only [quadratic, Matrix.add_mulVec, dotProduct_add, add_zero] using add_le_add (hA x) hh

/-- Evidence opens a larger gap exactly when it constrains the registered target directions. -/
theorem shared_evidence_adds_target_gap (A H : Matrix I I ℝ) (B : Matrix I J ℝ)
    (g h : ℝ) (hA : CoerciveOn A B g) (hH : CoerciveOn H B h) :
    CoerciveOn (A + H) B (g + h) := by
  intro z
  have ha := hA z
  have hh := hH z
  simp only [quadratic] at ha hh
  simp only [quadratic, Matrix.add_mulVec, dotProduct_add]
  nlinarith

/-- A ridge can certify the regularized solver while the data still contain no information.
Do not report the precision-matrix ridge as an evidence-created learning gap. -/
theorem ridge_gap_without_evidence [DecidableEq I] (ridge : ℝ) :
    Coercive (ridge • (1 : Matrix I I ℝ)) ridge ∧
      ∀ x : I → ℝ, quadratic (0 : Matrix I I ℝ) x = 0 := by
  constructor
  · intro x
    simp [quadratic, normSq, Matrix.smul_mulVec, dotProduct_smul]
  · intro x
    simp [quadratic]

/-- Exact finite update, including the term that a continuous-time argument omits. -/
theorem exact_update_energy (A : Matrix I I ℝ) (x : I → ℝ) (eta : ℝ) :
    normSq (x - eta • (A *ᵥ x)) =
      normSq x - 2 * eta * quadratic A x + eta ^ 2 * normSq (A *ᵥ x) := by
  simp only [normSq, quadratic, dotProduct, Pi.sub_apply, Pi.smul_apply, smul_eq_mul,
    Finset.mul_sum]
  symm
  calc
    _ = ∑ i, (x i * x i - 2 * eta * (x i * (A *ᵥ x) i) +
      eta ^ 2 * ((A *ᵥ x) i * (A *ᵥ x) i)) := by
        simp [Finset.sum_add_distrib, Finset.sum_sub_distrib]
    _ = _ := by apply Finset.sum_congr rfl; intro i _; ring

theorem executed_step_contraction (A : Matrix I I ℝ) (g L2 eta : ℝ)
    (heta : 0 ≤ eta) (hgap : Coercive A g)
    (hop : ∀ x, normSq (A *ᵥ x) ≤ L2 * normSq x) (x : I → ℝ) :
    normSq (x - eta • (A *ᵥ x)) ≤
      (1 - 2 * eta * g + eta ^ 2 * L2) * normSq x := by
  rw [exact_update_energy]
  have h1 := mul_le_mul_of_nonneg_left (hgap x) (by positivity : 0 ≤ 2 * eta)
  have h2 := mul_le_mul_of_nonneg_left (hop x) (sq_nonneg eta)
  nlinarith

/-- A registered effective gap is useful only together with an admissible executed step size. -/
theorem step_factor_lt_one {g L2 eta : ℝ}
    (heta : 0 < eta) (hstep : eta * L2 < 2 * g) :
    1 - 2 * eta * g + eta ^ 2 * L2 < 1 := by
  nlinarith [mul_pos heta (sub_pos.mpr hstep)]

/-- Sharing can be certified in target coordinates without assuming an orthogonal parameter basis. -/
theorem target_coercivity_from_pullback [DecidableEq I] (A : Matrix I I ℝ) (B : Matrix I J ℝ)
    (g : ℝ)
    (h : ∀ z, g * quadratic (Bᵀ * B) z ≤ quadratic (Bᵀ * A * B) z) :
    CoerciveOn A B g := by
  intro z
  have hp := quadratic_pullback A B z
  have hn : quadratic (Bᵀ * B) z = normSq (B *ᵥ z) := by
    simpa [quadratic, normSq] using quadratic_pullback (1 : Matrix I I ℝ) B z
  simpa only [hp, hn] using h z
end MatrixContracts

section Trajectories
variable {I : Type*} [Fintype I]

/-- Chain rule for the complete real target vector, not a postulated scalar energy law. -/
theorem normSq_hasDerivAt (x : ℝ → I → ℝ) (v : I → ℝ) (t : ℝ)
    (hx : ∀ i, HasDerivAt (fun s => x s i) (v i) t) :
    HasDerivAt (fun s => normSq (x s)) (2 * (x t ⬝ᵥ v)) t := by
  have h := HasDerivAt.fun_sum (u := (Finset.univ : Finset I))
    (fun i _ => (hx i).mul (hx i))
  convert h using 1
  · rfl
  · simp only [dotProduct, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    ring

/-- Real finite-step resource-time law; q and operator may vary after every receipt. -/
theorem varying_step_product_bound (energy q : ℕ → ℝ)
    (hq : ∀ n, 0 ≤ q n)
    (hstep : ∀ n, energy (n + 1) ≤ q n * energy n) (n : ℕ) :
    energy n ≤ (∏ k ∈ Finset.range n, q k) * energy 0 := by
  induction n with
  | zero => simp
  | succ n ih =>
      calc
        energy (n + 1) ≤ q n * energy n := hstep n
        _ ≤ q n * ((∏ k ∈ Finset.range n, q k) * energy 0) :=
          mul_le_mul_of_nonneg_left ih (hq n)
        _ = (∏ k ∈ Finset.range (n + 1), q k) * energy 0 := by
          rw [Finset.prod_range_succ]; ring

/-- A drift/noise floor stays in the bound; a positive gap does not erase it. -/
theorem continuous_dissipation_bound (energy slope : ℝ → ℝ) (g noise C : ℝ)
    (hC : 0 ≤ C) (hc : ContinuousOn energy (Icc 0 C))
    (hd : ∀ t ∈ Ico 0 C, HasDerivAt energy (slope t) t)
    (hbound : ∀ t ∈ Ico 0 C, slope t ≤ (-2 * g) * energy t + noise) :
    energy C ≤ gronwallBound (energy 0) (-2 * g) noise C := by
  have h := le_gronwallBound_of_liminf_deriv_right_le hc
    (fun t ht _r hr => (hd t ht).hasDerivWithinAt.liminf_right_slope_le hr)
    (le_refl (energy 0)) hbound
  simpa using h C ⟨hC, le_refl C⟩

/-- Coercivity of the ACTUAL resource-time operator yields the energy inequality by the
chain rule, then a global envelope. A(t) may change and need not commute across time. -/
theorem matrix_flow_exponential_bound (x : ℝ → I → ℝ)
    (A : ℝ → Matrix I I ℝ) (g C : ℝ) (hC : 0 ≤ C)
    (hx : ∀ t : ℝ, 0 ≤ t → ∀ i,
      HasDerivAt (fun s => x s i) (-(A t *ᵥ x t) i) t)
    (hgap : ∀ t : ℝ, 0 ≤ t → Coercive (A t) g) :
    normSq (x C) ≤ normSq (x 0) * Real.exp (-2 * g * C) := by
  have hd : ∀ t : ℝ, 0 ≤ t →
      HasDerivAt (fun s => normSq (x s)) (-2 * quadratic (A t) (x t)) t := by
    intro t ht
    convert normSq_hasDerivAt x (-(A t *ᵥ x t)) t (hx t ht) using 1
    simp [quadratic, dotProduct_neg]
  have hc : ContinuousOn (fun s => normSq (x s)) (Icc 0 C) := by
    intro t ht
    exact (hd t ht.1).continuousAt.continuousWithinAt
  have hb : ∀ t ∈ Ico 0 C,
      -2 * quadratic (A t) (x t) ≤ (-2 * g) * normSq (x t) + 0 := by
    intro t ht
    have h := hgap t ht.1 (x t)
    linarith
  have h := continuous_dissipation_bound (fun s => normSq (x s))
    (fun t => -2 * quadratic (A t) (x t)) g 0 C hC hc
    (fun t ht => hd t ht.1) hb
  simpa [gronwallBound_ε0] using h
end Trajectories

section CountableModes
def modalEnergy (w rate : ℕ → ℝ) (C : ℝ) : ℝ :=
  ∑' i, w i * Real.exp (-(rate i) * C)

theorem modal_summable (w rate : ℕ → ℝ) (hw : Summable w)
    (hw0 : ∀ i, 0 ≤ w i) (hr : ∀ i, 0 ≤ rate i) {C : ℝ} (hC : 0 ≤ C) :
    Summable (fun i => w i * Real.exp (-(rate i) * C)) := by
  apply Summable.of_nonneg_of_le (fun i => mul_nonneg (hw0 i) (Real.exp_pos _).le) _ hw
  intro i
  have he : Real.exp (-(rate i) * C) ≤ 1 := Real.exp_le_one_iff.mpr (by nlinarith [hr i])
  simpa using mul_le_mul_of_nonneg_left he (hw0 i)

theorem gap_gives_exponential_envelope (w rate : ℕ → ℝ) (hw : Summable w)
    (hw0 : ∀ i, 0 ≤ w i) (hr : ∀ i, 0 ≤ rate i) (g : ℝ)
    (hgap : ∀ i, 0 < w i → g ≤ rate i) {C : ℝ} (hC : 0 ≤ C) :
    modalEnergy w rate C ≤ (∑' i, w i) * Real.exp (-g * C) := by
  have hs := modal_summable w rate hw hw0 hr hC
  calc
    modalEnergy w rate C ≤ ∑' i, w i * Real.exp (-g * C) := by
      apply Summable.tsum_le_tsum _ hs (hw.mul_right _)
      intro i
      by_cases hi : w i = 0
      · simp [hi]
      · apply mul_le_mul_of_nonneg_left _ (hw0 i)
        apply Real.exp_le_exp.mpr
        have hgi := hgap i (lt_of_le_of_ne (hw0 i) (Ne.symm hi))
        nlinarith
    _ = (∑' i, w i) * Real.exp (-g * C) := tsum_mul_right

/-- General lower-atom argument: an arbitrarily small positive weight still rules out a faster
uniform exponential envelope. This is the missing necessity direction. -/
theorem atom_rate_ge_envelope_rate (w rate A g : ℝ) (hw : 0 < w) (hA : 0 ≤ A)
    (h : ∀ C : ℝ, 0 ≤ C → w * Real.exp (-rate * C) ≤ A * Real.exp (-g * C)) :
    g ≤ rate := by
  by_contra hn
  have hdiff : 0 < g - rate := sub_pos.mpr (lt_of_not_ge hn)
  let C := (A / w + 1) / (g - rate)
  have hC : 0 ≤ C := by dsimp [C]; positivity
  have hmul := mul_le_mul_of_nonneg_right (h C hC) (Real.exp_pos (g * C)).le
  have heq : Real.exp (-rate * C) * Real.exp (g * C) = Real.exp ((g - rate) * C) := by
    rw [← Real.exp_add]; congr 1; ring
  have heq0 : Real.exp (-g * C) * Real.exp (g * C) = 1 := by
    rw [← Real.exp_add]
    have hz : -g * C + g * C = 0 := by ring
    rw [hz, Real.exp_zero]
  have hupper : w * Real.exp ((g - rate) * C) ≤ A := by
    simpa only [mul_assoc, ← mul_assoc w, heq, ← mul_assoc A, heq0, mul_one] using hmul
  have hlinear := mul_le_mul_of_nonneg_left (Real.add_one_le_exp ((g - rate) * C)) hw.le
  have hcancel : w * ((g - rate) * C) = A + w := by
    dsimp [C]
    field_simp
  nlinarith

theorem exponential_envelope_requires_gap (w rate : ℕ → ℝ) (hw : Summable w)
    (hw0 : ∀ i, 0 ≤ w i) (hr : ∀ i, 0 ≤ rate i) (A g : ℝ) (hA : 0 ≤ A)
    (henv : ∀ C : ℝ, 0 ≤ C → modalEnergy w rate C ≤ A * Real.exp (-g * C)) :
    ∀ i, 0 < w i → g ≤ rate i := by
  intro i hi
  apply atom_rate_ge_envelope_rate (w i) (rate i) A g hi hA
  intro C hC
  exact (Summable.le_tsum (modal_summable w rate hw hw0 hr hC) i
    (fun j _ => mul_nonneg (hw0 j) (Real.exp_pos _).le)).trans (henv C hC)

/-- Sharp fixed-spectrum iff, restricted to target modes with positive weight. -/
theorem target_gap_iff_exponential_envelope (w rate : ℕ → ℝ) (hw : Summable w)
    (hw0 : ∀ i, 0 ≤ w i) (hr : ∀ i, 0 ≤ rate i) (g : ℝ) :
    (∀ i, 0 < w i → g ≤ rate i) ↔
      ∃ A : ℝ, 0 ≤ A ∧ ∀ C : ℝ, 0 ≤ C → modalEnergy w rate C ≤ A * Real.exp (-g * C) := by
  constructor
  · intro hgap
    exact ⟨∑' i, w i, tsum_nonneg hw0, fun _ hC =>
      gap_gives_exponential_envelope w rate hw hw0 hr g hgap hC⟩
  · rintro ⟨A, hA, henv⟩
    exact exponential_envelope_requires_gap w rate hw hw0 hr A g hA henv

theorem gapless_target_has_no_positive_exponential_envelope (w rate : ℕ → ℝ)
    (hw : Summable w) (hw0 : ∀ i, 0 ≤ w i) (hr : ∀ i, 0 ≤ rate i)
    (hslow : ∀ g : ℝ, 0 < g → ∃ i, 0 < w i ∧ rate i < g) :
    ¬ ∃ A g : ℝ, 0 ≤ A ∧ 0 < g ∧
      ∀ C : ℝ, 0 ≤ C → modalEnergy w rate C ≤ A * Real.exp (-g * C) := by
  rintro ⟨A, g, hA, hg, he⟩
  obtain ⟨i, hi, hri⟩ := hslow g hg
  exact (not_le_of_gt hri) (exponential_envelope_requires_gap w rate hw hw0 hr A g hA he i hi)
end CountableModes

end CGB.GenerativeLearningSpectral
