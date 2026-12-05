import reviews.JointLearningEscape
import Mathlib.LinearAlgebra.Matrix.SchurComplement
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset

/-! Algebraic bridges for adaptive whole-body evidence. No probability
concentration theorem is silently imported as an axiom. Conditional finite
channels below represent arbitrary history-dependent decisions; their
uniform inequalities must be established on the ACTUAL evidence process.
-/
noncomputable section
open scoped BigOperators
open Finset Real Matrix
namespace CGB.AdaptiveEvidenceGeometry
attribute [local instance] Classical.propDecidable
variable {I : Type*} [Fintype I] [DecidableEq I]

theorem rank_one_det (u x : I → ℝ) :
    (1 + Matrix.vecMulVec u x).det = 1 + ∑ i, x i*u i := by
  let U : Matrix I Unit ℝ := fun i _ => u i
  let X : Matrix Unit I ℝ := fun _ i => x i
  have hx : U*X = Matrix.vecMulVec u x := by
    ext i j
    change (∑ k : Unit, U i k*X k j) = u i*x j
    simp [U, X]
  rw [← hx, Matrix.det_one_add_mul_comm, Matrix.det_unique]
  change 1+(∑ i, x i*u i) = 1+(∑ i, x i*u i)
  rfl

/-- A solve certificate links the actual innovation denominator to the
determinant ratio, without inserting an unchecked matrix inverse. -/
theorem innovation_det (A : Matrix I I ℝ) (x u : I → ℝ)
    (hu : A.mulVec u = x) :
    (A + Matrix.vecMulVec x x).det = A.det*(1+∑ i, x i*u i) := by
  have hf : A + Matrix.vecMulVec x x = A*(1+Matrix.vecMulVec u x) := by
    rw [Matrix.mul_add, Matrix.mul_one]
    congr 1
    ext i j
    change x i*x j = ∑ k, A i k*(u k*x j)
    have hs : (∑ k, A i k*u k) = x i := congrFun hu i
    calc
      _ = (∑ k, A i k*u k)*x j := by rw [hs]
      _ = _ := by simp_rw [Finset.sum_mul]; apply Finset.sum_congr rfl; intro k hk; ring
  rw [hf, Matrix.det_mul, rank_one_det]

theorem innovation_logdet (A : Matrix I I ℝ) (x u : I → ℝ)
    (hu : A.mulVec u = x) (hA : 0 < A.det) (hl : 0 ≤ ∑ i, x i*u i) :
    Real.log (A+Matrix.vecMulVec x x).det - Real.log A.det =
      Real.log (1+∑ i, x i*u i) := by
  rw [innovation_det A x u hu, Real.log_mul (ne_of_gt hA) (by positivity)]
  ring

/-- Low-rank dual computation is an exact determinant identity, not a
dimension choice for the actual unknowns. -/
theorem primal_dual_det {J : Type*} [Fintype J] [DecidableEq J]
    (X : Matrix I J ℝ) :
    (1+X*X.transpose).det = (1+X.transpose*X).det :=
  Matrix.det_one_add_mul_comm X X.transpose

theorem logdet_telescope (determinant leverage : ℕ → ℝ) (n : ℕ)
    (hd : ∀ j, 0 < determinant j)
    (hl : ∀ j, 0 ≤ leverage j)
    (hupdate : ∀ j, determinant (j+1) = determinant j*(1+leverage j)) :
    (∑ j ∈ Finset.range n, Real.log (1+leverage j)) =
      Real.log (determinant n)-Real.log (determinant 0) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Finset.sum_range_succ, ih, hupdate,
      Real.log_mul (ne_of_gt (hd n)) (ne_of_gt (by linarith [hl n] : 0 < 1+leverage n))]
    ring

/-- Repeating exactly one direction increases determinant arbitrarily,
while leaving a second DATA direction completely unexcited. Ridge is not
evidence. This identity prevents using log-det alone as coverage gamma. -/
theorem repeated_direction (lambda observations : ℝ) :
    (Matrix.diagonal ![lambda+observations,lambda]).det = lambda*(lambda+observations) ∧
    (Matrix.diagonal ![observations,0] : Matrix (Fin 2) (Fin 2) ℝ).mulVec ![0,1] = 0 := by
  constructor
  · simp [Matrix.det_fin_two, Matrix.diagonal]; ring
  · ext i; fin_cases i <;> simp [Matrix.mulVec, dotProduct, Fin.sum_univ_two]

/-- Lower volume PLUS upper size on ALL other eigenvalues bounds each
direction. The product must be that of the actual task-relevant matrix. -/
theorem determinant_and_size_cover (eigen : I → ℝ) (D U : ℝ)
    (hp : ∀ i, 0 ≤ eigen i) (hU : 0 < U) (hu : ∀ i, eigen i ≤ U)
    (hd : D ≤ ∏ i, eigen i) (i : I) :
    D / U^(Fintype.card I-1) ≤ eigen i := by
  have hprod : (∏ j ∈ (Finset.univ.erase i), eigen j) ≤
      U^(Fintype.card I-1) := by
    calc
      _ ≤ ∏ _j ∈ (Finset.univ.erase i), U := by
        apply Finset.prod_le_prod₀
        · intro j hj; exact hp j
        · intro j hj; exact hu j
      _ = _ := by simp
  have heq : (∏ j, eigen j) = eigen i*(∏ j ∈ (Finset.univ.erase i), eigen j) := by
    rw [Finset.mul_prod_erase _ _ (Finset.mem_univ i)]
  apply (div_le_iff₀ (by positivity : 0 < U^(Fintype.card I-1))).mpr
  rw [heq] at hd
  nlinarith [mul_le_mul_of_nonneg_left hprod (hp i)]

theorem data_coverage_excludes_ridge (dataEigen : I → ℝ) (D U ridge : ℝ)
    (hp : ∀ i, 0 ≤ ridge+dataEigen i) (hU : 0 < U)
    (hu : ∀ i, ridge+dataEigen i ≤ U) (hd : D ≤ ∏ i, (ridge+dataEigen i)) (i : I) :
    D/U^(Fintype.card I-1)-ridge ≤ dataEigen i := by
  have hh := determinant_and_size_cover (fun i => ridge+dataEigen i) D U hp hU hu hd i
  linarith

omit [DecidableEq I] in
/-- The noise-normalized square must be accumulated in a predictable fixed
or causally transported chart. Re-encoding past data with future parameters
requires its own transport/drift term, not this equality. -/
theorem expected_direction_energy {A : Type*} [Fintype A]
    (prob : A → ℝ) (x : A → I → ℝ) (v : I → ℝ) :
    (∑ a, prob a*(∑ i, x a i*v i)^2) =
      ∑ i, ∑ j, v i*v j*(∑ a, prob a*x a i*x a j) := by
  simp_rw [pow_two, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro i hi
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro j hj
  apply Finset.sum_congr rfl
  intro a ha
  ring

/-- Conditional Cauchy-Schwarz: used at one actual history; no independence
between histories, observations, or actions is involved. -/
theorem weighted_cauchy {O : Type*} [Fintype O]
    (p z : O → ℝ) (hp : ∀ o, 0 ≤ p o) :
    (∑ o, p o*z o)^2 ≤ (∑ o, p o)*(∑ o, p o*(z o)^2) := by
  have hh := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
    (fun o => Real.sqrt (p o)) (fun o => Real.sqrt (p o)*z o)
  have h1 : (∑ o, Real.sqrt (p o)*(Real.sqrt (p o)*z o)) = ∑ o, p o*z o := by
    apply Finset.sum_congr rfl
    intro o ho
    rw [← mul_assoc, ← pow_two, Real.sq_sqrt (hp o)]
  have h2 : (∑ o, Real.sqrt (p o)^2) = ∑ o, p o := by
    simp_rw [Real.sq_sqrt (hp _)]
  have h3 : (∑ o, (Real.sqrt (p o)*z o)^2) = ∑ o, p o*z o^2 := by
    simp_rw [mul_pow, Real.sq_sqrt (hp _)]
  simpa only [h1, h2, h3] using hh

/-- Paley-Zygmund at threshold half of the conditional second moment of
a projected feature. z is the SQUARED projection, so its second moment is
the fourth moment of that projection. This premise cannot be omitted. -/
theorem conditional_small_ball {O : Type*} [Fintype O]
    (p z : O → ℝ) (mu K : ℝ)
    (hp : ∀ o, 0 ≤ p o) (hs : ∑ o, p o = 1) (_hz : ∀ o, 0 ≤ z o)
    (hm : ∑ o, p o*z o = mu) (hmu : 0 < mu) (hK : 0 < K)
    (hfourth : (∑ o, p o*(z o)^2) ≤ K*mu^2) :
    1/(4*K) ≤ ∑ o, if mu/2 ≤ z o then p o else 0 := by
  let tail := fun o => if mu/2 ≤ z o then p o else 0
  have htail : ∀ o, 0 ≤ tail o := by
    intro o
    dsimp [tail]
    split
    · exact hp o
    · exact le_refl 0
  have hmoment : mu/2 ≤ ∑ o, tail o*z o := by
    have hb : ∑ o, p o*z o ≤ ∑ o, (p o*(mu/2)+tail o*z o) := by
      apply Finset.sum_le_sum
      intro o ho
      dsimp [tail]
      split
      · next h => simp; exact mul_nonneg (hp o) (by linarith)
      · next h => simp; nlinarith [mul_le_mul_of_nonneg_left (le_of_lt (lt_of_not_ge h)) (hp o)]
    rw [hm, Finset.sum_add_distrib, ← Finset.sum_mul, hs, one_mul] at hb
    linarith
  have ht2 : (∑ o, tail o*(z o)^2) ≤ K*mu^2 := by
    apply le_trans _ hfourth
    apply Finset.sum_le_sum
    intro o ho
    dsimp [tail]
    split
    · simp
    · simp; exact mul_nonneg (hp o) (sq_nonneg _)
  have hc := weighted_cauchy tail z htail
  have hp0 : 0 ≤ ∑ o, tail o := Finset.sum_nonneg (fun o _ => htail o)
  have hsq : mu^2/4 ≤ (∑ o, tail o*z o)^2 := by nlinarith
  have hm2 := mul_le_mul_of_nonneg_left ht2 hp0
  have hprod : 1 ≤ 4*K*(∑ o, tail o) := by
    nlinarith [sq_pos_of_pos hmu]
  exact (div_le_iff₀ (by positivity : 0 < 4*K)).mpr (by nlinarith)

theorem quadratic_depth_balance (benefit drift depth : ℝ) (hd : 0 < drift) :
    benefit*depth-drift*depth^2 = benefit^2/(4*drift)-
      drift*(depth-benefit/(2*drift))^2 := by field_simp; ring

theorem best_quadratic_depth (benefit drift depth : ℝ) (hd : 0 < drift) :
    benefit*depth-drift*depth^2 ≤ benefit^2/(4*drift) := by
  rw [quadratic_depth_balance benefit drift depth hd]
  nlinarith [mul_nonneg hd.le (sq_nonneg (depth-benefit/(2*drift)))]

/-- Linear benefit versus quadratic distortion AND a fixed setup cost.
This is a gain per paid work rate. It is different from maximizing raw gain.
Actual discrete choices must compare the allowed neighboring depths. -/
theorem paid_depth_stationarity (a b setup perStep m : ℝ)
    (h : a*setup = 2*b*setup*m+b*perStep*m^2) :
    (a-2*b*m)*(setup+perStep*m)-perStep*(a*m-b*m^2) = 0 := by nlinarith

open CGB.JointLearningEscape

/-- Adaptive evidence path: probabilities, successors and scores depend on
the FULL past encoded by S. No independent or stationary samples premise. -/
def expEvidence {S A : Type*} [Fintype A]
    (next : S → A → S) (prob : S → A → ℝ)
    (score : S → A → ℝ) : ℕ → S → ℝ
  | 0, _ => 1
  | n+1, state => ∑ a, prob state a * Real.exp (-score state a) *
      expEvidence next prob score n (next state a)

theorem adaptive_exponential_bound {S A : Type*} [Fintype A]
    (next : S → A → S) (prob : S → A → ℝ) (score : S → A → ℝ) (q : ℝ)
    (hp : ∀ state a, 0 ≤ prob state a) (hq : 0 ≤ q)
    (hc : ∀ state, (∑ a, prob state a*Real.exp (-score state a)) ≤ q) :
    ∀ n state, expEvidence next prob score n state ≤ q^n := by
  intro n
  induction n with
  | zero => intro state; simp [expEvidence]
  | succ n ih =>
    intro state
    calc
      _ ≤ ∑ a, prob state a*Real.exp (-score state a)*q^n := by
        apply Finset.sum_le_sum
        intro a ha
        exact mul_le_mul_of_nonneg_left (ih _) (mul_nonneg (hp state a) (Real.exp_pos _).le)
      _ = (∑ a, prob state a*Real.exp (-score state a))*q^n := by rw [Finset.sum_mul]
      _ ≤ q*q^n := mul_le_mul_of_nonneg_right (hc state) (pow_nonneg hq n)
      _ = _ := by rw [pow_succ]; ring

/-- A wrong decision requires nonpositive accumulated separating evidence.
This is the scalar nonnegative-exponential/Markov step. The path weights may
come from arbitrary adaptive branching; every realised path is paid. -/
theorem adaptive_error_from_exp {Paths : Type*} [Fintype Paths]
    (prob evidence : Paths → ℝ) (bad : Paths → Prop) [DecidablePred bad]
    (hp : ∀ path, 0 ≤ prob path) (hbad : ∀ path, bad path → evidence path ≤ 0) :
    (∑ path, prob path*(if bad path then 1 else 0)) ≤
      ∑ path, prob path*Real.exp (-evidence path) := by
  apply Finset.sum_le_sum
  intro path hpath
  apply mul_le_mul_of_nonneg_left _ (hp path)
  split
  · next h => exact Real.one_le_exp_iff.mpr (by linarith [hbad path h])
  · exact (Real.exp_pos _).le

/-- Exact conditional likelihood-ratio bridge for genuinely specified
response laws at ONE history. A learned latent Gaussian is not substituted
for these external laws. Positivity here gives finite real logarithms. -/
theorem half_logratio_overlap {O : Type*} [Fintype O]
    (p q : O → ℝ) (hp : ∀ o, 0 < p o) (hq : ∀ o, 0 < q o) :
    (∑ o, p o*Real.exp (-(Real.log (p o)-Real.log (q o))/2)) =
      ∑ o, Real.sqrt (p o*q o) := by
  apply Finset.sum_congr rfl
  intro o ho
  rw [show -(Real.log (p o)-Real.log (q o))/2 =
    (Real.log (q o)-Real.log (p o))/2 by ring,
    Real.exp_half, Real.exp_sub, Real.exp_log (hp o), Real.exp_log (hq o)]
  rw [Real.sqrt_div (hq o).le, Real.sqrt_mul (hp o).le]
  have hs : (Real.sqrt (p o))^2 = p o := Real.sq_sqrt (hp o).le
  have hn : Real.sqrt (p o) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr (hp o))
  field_simp
  rw [hs]
  ring

/-- Real conditional response separation controls the exponential evidence
increment. This can be checked/assumed per history without iid sampling. -/
theorem overlap_from_real_separation {O : Type*} [Fintype O]
    (p q : O → ℝ) (hp : ∀ o, 0 ≤ p o) (hq : ∀ o, 0 ≤ q o)
    (hps : ∑ o, p o = 1) (hqs : ∑ o, q o = 1) (information : ℝ)
    (hsep : 2*information ≤ ∑ o, (Real.sqrt (p o)-Real.sqrt (q o))^2) :
    (∑ o, Real.sqrt (p o*q o)) ≤ Real.exp (-information) := by
  have hid : (∑ o, (Real.sqrt (p o)-Real.sqrt (q o))^2) =
      2-2*(∑ o, Real.sqrt (p o*q o)) := by
    have hv : ∀ o, (Real.sqrt (p o)-Real.sqrt (q o))^2 =
        p o+q o-2*Real.sqrt (p o*q o) := by
      intro o
      rw [Real.sqrt_mul (hp o)]
      nlinarith [Real.sq_sqrt (hp o), Real.sq_sqrt (hq o)]
    simp_rw [hv, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]
    rw [hps, hqs]
    ring
  have hexp := Real.add_one_le_exp (-information)
  rw [hid] at hsep
  linarith

/-- An issued learned score pays its discrepancy from the true conditional
evidence law. Shared-coordinate/teacher/model drift consumes separation;
adaptivity alone never makes that discrepancy disappear. -/
theorem misspecified_adaptive_increment {O : Type*} [Fintype O]
    (prob trueScore issuedScore : O → ℝ) (information mismatch : ℝ)
    (hp : ∀ o, 0 ≤ prob o)
    (herr : ∀ o, trueScore o-issuedScore o ≤ mismatch)
    (htrue : (∑ o, prob o*Real.exp (-trueScore o)) ≤ Real.exp (-information)) :
    (∑ o, prob o*Real.exp (-issuedScore o)) ≤ Real.exp (-(information-mismatch)) := by
  calc
    _ ≤ ∑ o, prob o*(Real.exp mismatch*Real.exp (-trueScore o)) := by
      apply Finset.sum_le_sum
      intro o ho
      apply mul_le_mul_of_nonneg_left _ (hp o)
      rw [← Real.exp_add]
      exact Real.exp_le_exp.mpr (by linarith [herr o])
    _ = Real.exp mismatch*(∑ o, prob o*Real.exp (-trueScore o)) := by
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro o ho
      ring
    _ ≤ Real.exp mismatch*Real.exp (-information) :=
      mul_le_mul_of_nonneg_left htrue (Real.exp_pos _).le
    _ = _ := by rw [← Real.exp_add]; congr 1; ring

/-- Turn actual history-dependent evidence concentration into a sample
invoice; this supplies the non-iid input needed by the growing-law theorem. -/
theorem adaptive_sample_invoice {S A : Type*} [Fintype A]
    (next : S → A → S) (prob : S → A → ℝ) (score : S → A → ℝ)
    (state : S) (failure prefactor information confidence : ℝ) (samples : ℕ)
    (hp : ∀ state a, 0 ≤ prob state a) (hpre : 0 < prefactor)
    (hconf : 0 < confidence)
    (hc : ∀ state, (∑ a, prob state a*Real.exp (-score state a)) ≤ Real.exp (-information))
    (hfail : failure ≤ prefactor*expEvidence next prob score samples state)
    (hpay : Real.log (prefactor/confidence) ≤ information*samples) :
    failure ≤ confidence := by
  have hh := adaptive_exponential_bound next prob score (Real.exp (-information))
    hp (Real.exp_pos _).le hc samples state
  have he : (Real.exp (-information))^samples = Real.exp (-information*samples) := by
    rw [← Real.exp_nat_mul]
    congr 1
    ring
  rw [he] at hh
  calc
    _ ≤ prefactor*Real.exp (-information*samples) :=
      hfail.trans (mul_le_mul_of_nonneg_left hh hpre.le)
    _ ≤ prefactor*Real.exp (-Real.log (prefactor/confidence)) := by
      apply mul_le_mul_of_nonneg_left _ hpre.le
      exact Real.exp_le_exp.mpr (by linarith)
    _ = confidence := by
      rw [Real.exp_neg, Real.exp_log (div_pos hpre hconf)]
      field_simp

#print axioms innovation_det
#print axioms innovation_logdet
#print axioms primal_dual_det
#print axioms logdet_telescope
#print axioms repeated_direction
#print axioms determinant_and_size_cover
#print axioms data_coverage_excludes_ridge
#print axioms expected_direction_energy
#print axioms best_quadratic_depth
#print axioms paid_depth_stationarity
#print axioms adaptive_exponential_bound
#print axioms adaptive_error_from_exp
#print axioms weighted_cauchy
#print axioms conditional_small_ball
#print axioms half_logratio_overlap
#print axioms overlap_from_real_separation
#print axioms adaptive_sample_invoice
#print axioms rank_one_det
#print axioms quadratic_depth_balance
#print axioms misspecified_adaptive_increment

/-- Response distinctions are task directions, not event identifiers. This
identity exposes exactly what a common collapsed prediction cannot fit. -/
theorem paired_task_energy (p q y z : I → ℝ) :
    2 * (∑ i, ((p i-y i)^2 + (q i-z i)^2)) - (∑ i, (y i-z i)^2) =
      (∑ i, (p i-q i)^2) + (∑ i, (p i+q i-y i-z i)^2) -
        2 * (∑ i, (p i-q i)*(y i-z i)) := by
  calc
    _ = ∑ i, (2*((p i-y i)^2+(q i-z i)^2)-(y i-z i)^2) := by
      rw [Finset.sum_sub_distrib, Finset.mul_sum]
    _ = ∑ i, ((p i-q i)^2+(p i+q i-y i-z i)^2-
        2*((p i-q i)*(y i-z i))) := by
      apply Finset.sum_congr rfl
      intro i _
      ring
    _ = _ := by
      rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, Finset.mul_sum]

/-- If the predicted distinction points against the true distinction, its
real paired error must pay at least half the true squared separation. No
latent dimensionality, determinant growth or classifier confidence supplies
this observed-label error bound for free. -/
theorem reversed_task_requires_error (p q y z : I → ℝ)
    (h : (∑ i, (p i-q i)*(y i-z i)) ≤ 0) :
    (∑ i, (y i-z i)^2) ≤ 2 * (∑ i, ((p i-y i)^2 + (q i-z i)^2)) := by
  have hp : 0 ≤ ∑ i, (p i-q i)^2 := Finset.sum_nonneg (fun _ _ => sq_nonneg _)
  have he : 0 ≤ ∑ i, (p i+q i-y i-z i)^2 :=
    Finset.sum_nonneg (fun _ _ => sq_nonneg _)
  have hh := paired_task_energy p q y z
  linarith

/-- Common-mode drift cannot stand in for a conditional distinction. -/
theorem paired_common_mode (p q y z b : I → ℝ) :
    (∑ i, ((p i+b i)-(q i+b i))*(y i-z i)) =
      ∑ i, (p i-q i)*(y i-z i) := by
  apply Finset.sum_congr rfl
  intro i _
  ring

/-- A conditional score uses only differences, so a per-condition density
normalizer does not manufacture discrimination. -/
theorem conditional_score_shift (score : I → ℝ) (i j : I) (b : ℝ) :
    (score i+b)-(score j+b) = score i-score j := by ring

/-- Every component of a complete paid invoice can participate without
inventing a money-to-seconds or teacher-token-to-gradient conversion. -/
theorem paid_depth_dominance {J : Type*} (costA costB : J → ℝ)
    (estimateA estimateB errorA errorB actualA actualB : ℝ)
    (hcost : ∀ j, costA j ≤ costB j)
    (ha : estimateA-errorA ≤ actualA) (hb : actualB ≤ estimateB+errorB)
    (hgap : estimateB+errorB ≤ estimateA-errorA) :
    actualB ≤ actualA ∧ ∀ j, costA j ≤ costB j := by
  exact ⟨hb.trans (hgap.trans ha), hcost⟩

/-- For a genuinely priced scalar resource, robust rate comparison charges
calibration error on BOTH branches. The invoice includes setup, learner,
world/teacher and unfinished work; an EMA is not assumed to be this bound. -/
theorem paid_depth_rate (a b ea eb actualA actualB costA costB : ℝ)
    (hca : 0 ≤ costA) (hcb : 0 ≤ costB)
    (ha : a-ea ≤ actualA) (hb : actualB ≤ b+eb)
    (hchoose : (b+eb)*costA ≤ (a-ea)*costB) :
    actualB*costA ≤ actualA*costB := by
  exact (mul_le_mul_of_nonneg_right hb hca).trans
    (hchoose.trans (mul_le_mul_of_nonneg_right ha hcb))

/-- The implemented empirical qualification only removes the original extra
horizon; its own calibration computation is explicitly paid, even when the
future horizon is skipped. This is a work bound, not a risk certificate. -/
theorem qualified_horizon_work (base calibration extra : ℝ) (canContinue : Bool)
    (hextra : 0 ≤ extra) :
    base+calibration+(if canContinue then extra else 0) ≤ base+calibration+extra := by
  cases canContinue <;> simp <;> linarith

#print axioms paired_task_energy
#print axioms reversed_task_requires_error
#print axioms paired_common_mode
#print axioms conditional_score_shift
#print axioms paid_depth_dominance
#print axioms paid_depth_rate
#print axioms qualified_horizon_work

/-- Calibration qualifies an extra continuation correction, not the existing
opportunity value. A new concern with no local contrast can still be valuable. -/
theorem unqualified_keeps_opportunity (current native expanded alpha gamma : ℝ) :
    10*alpha*current+gamma*(native+0*(expanded-native)) =
      10*alpha*current+gamma*native := by ring

theorem qualified_recovers_expansion (current native expanded alpha gamma : ℝ) :
    10*alpha*current+gamma*(native+1*(expanded-native)) =
      10*alpha*current+gamma*expanded := by ring

theorem no_extra_change_keeps_value (current native alpha gamma weight : ℝ) :
    10*alpha*current+gamma*(native+weight*(native-native)) =
      10*alpha*current+gamma*native := by ring

#print axioms unqualified_keeps_opportunity
#print axioms qualified_recovers_expansion
#print axioms no_extra_change_keeps_value

end CGB.AdaptiveEvidenceGeometry
