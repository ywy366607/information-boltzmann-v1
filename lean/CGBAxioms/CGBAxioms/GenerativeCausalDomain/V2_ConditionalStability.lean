import CGBAxioms.GenerativeCausalDomain.V1C_AbductiveCounterfactual
import CGBAxioms.GenerativeCausalDomain.V1C_OrderedPartiality

/-! Candidate: finite conditioning stability, including the event-mass
amplification factor. All distribution and TV definitions are inherited. -/
noncomputable section
open scoped BigOperators
namespace CGB.GenerativeCausalDomain

namespace NoiseDist

/-- An elementary normalization inequality, with no probability semantics assumed
beyond the two positive masses and their normalized nonnegative weights. -/
private theorem normalize_l1 {I : Type*} [Fintype I]
    (p q : I → ℝ) (a b : ℝ) (ha : 0 < a) (hb : 0 < b)
    (hq : ∀ i, 0 ≤ q i) (hsq : ∑ i, q i = b) :
    a * (∑ i, |p i / a - q i / b|) ≤
      (∑ i, |p i - q i|) + |a - b| := by
  have hb0 : b ≠ 0 := ne_of_gt hb
  have ha0 : a ≠ 0 := ne_of_gt ha
  have hterm (i : I) : a * |p i / a - q i / b| ≤
      |p i - q i| + |a - b| * (q i / b) := by
    have h : a * (p i / a - q i / b) =
        (p i - q i) + (b - a) * (q i / b) := by
      field_simp [ha0, hb0]
      <;> ring
    have hleft : a * |p i / a - q i / b| = |a * (p i / a - q i / b)| := by
      rw [abs_mul, abs_of_pos ha]
    rw [hleft, h]
    have ht := abs_add_le (p i - q i) ((b - a) * (q i / b))
    rw [abs_mul, abs_sub_comm b a, abs_of_nonneg (div_nonneg (hq i) hb.le)] at ht
    exact ht
  calc
    a * (∑ i, |p i / a - q i / b|) =
        ∑ i, a * |p i / a - q i / b| := by rw [Finset.mul_sum]
    _ ≤ ∑ i, (|p i - q i| + |a - b| * (q i / b)) :=
        Finset.sum_le_sum (fun i _ => hterm i)
    _ = (∑ i, |p i - q i|) + |a - b| := by
        rw [Finset.sum_add_distrib, ← Finset.mul_sum]
        have hsum : (∑ i, q i / b) = 1 := by
          simp_rw [div_eq_mul_inv, ← Finset.sum_mul, hsq]
          exact mul_inv_cancel₀ hb0
        rw [hsum, mul_one]

/-- Exact finite conditioning cannot amplify TV by more than 1/P(E).
Swapping the distributions gives the stronger denominator max(P(E),Q(E)).
The complement term pays for the difference in normalizing constants. -/
theorem abduct_tv_scaled {Ω : Type*} [Fintype Ω]
    (μ ν : NoiseDist Ω) (E : Ω → Prop) [DecidablePred E]
    (hμ : 0 < μ.eventProb E) (hν : 0 < ν.eventProb E) :
    μ.eventProb E * tvDist (μ.abduct E hμ).prob (ν.abduct E hν).prob ≤
      tvDist μ.prob ν.prob := by
  let p : Ω → ℝ := fun w => if E w then μ.prob w else 0
  let q : Ω → ℝ := fun w => if E w then ν.prob w else 0
  let pc : Ω → ℝ := fun w => if E w then 0 else μ.prob w
  let qc : Ω → ℝ := fun w => if E w then 0 else ν.prob w
  have hp : ∑ w, p w = μ.eventProb E := by simp [p, NoiseDist.eventProb, Finset.sum_filter]
  have hq : ∑ w, q w = ν.eventProb E := by simp [q, NoiseDist.eventProb, Finset.sum_filter]
  have hpc : (∑ w, p w) + ∑ w, pc w = 1 := by
    rw [← Finset.sum_add_distrib, ← μ.sum_one]
    apply Finset.sum_congr rfl
    intro w _
    by_cases h : E w <;> simp [p, pc, h]
  have hqc : (∑ w, q w) + ∑ w, qc w = 1 := by
    rw [← Finset.sum_add_distrib, ← ν.sum_one]
    apply Finset.sum_congr rfl
    intro w _
    by_cases h : E w <;> simp [q, qc, h]
  have hd : μ.eventProb E - ν.eventProb E = -(∑ w, (pc w - qc w)) := by
    rw [Finset.sum_sub_distrib]
    linarith
  have hmass : |μ.eventProb E - ν.eventProb E| ≤ ∑ w, |pc w - qc w| := by
    rw [hd, abs_neg]
    exact Finset.abs_sum_le_sum_abs _ _
  have hsplit : (∑ w, |p w - q w|) + (∑ w, |pc w - qc w|) =
      ∑ w, |μ.prob w - ν.prob w| := by
    rw [← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro w _
    by_cases h : E w <;> simp [p, q, pc, qc, h]
  have hn := normalize_l1 p q (μ.eventProb E) (ν.eventProb E) hμ hν
    (fun w => by by_cases h : E w <;> simp [q, h, ν.nonneg w]) hq
  have hμp : ∀ w, (μ.abduct E hμ).prob w = p w / μ.eventProb E := by
    intro w
    by_cases h : E w <;> simp [NoiseDist.abduct, p, h]
  have hνq : ∀ w, (ν.abduct E hν).prob w = q w / ν.eventProb E := by
    intro w
    by_cases h : E w <;> simp [NoiseDist.abduct, q, h]
  have hbound := le_trans hn (add_le_add_right hmass (∑ w, |p w - q w|))
  rw [hsplit] at hbound
  unfold tvDist
  simp_rw [hμp, hνq]
  calc
    μ.eventProb E * ((1 / 2 : ℝ) * ∑ w, |p w / μ.eventProb E - q w / ν.eventProb E|) =
        (1 / 2 : ℝ) * (μ.eventProb E * ∑ w, |p w / μ.eventProb E - q w / ν.eventProb E|) := by ring
    _ ≤ (1 / 2 : ℝ) * ∑ w, |μ.prob w - ν.prob w| :=
        mul_le_mul_of_nonneg_left hbound (by norm_num)

/-- Symmetry is used to select the larger event mass in the bound. -/
theorem conditional_tv_symm {X : Type*} [Fintype X] (p q : X → ℝ) :
    tvDist p q = tvDist q p := by
  unfold tvDist
  congr 1
  apply Finset.sum_congr rfl
  intro x _
  exact abs_sub_comm _ _

 theorem abduct_tv_scaled_max {Ω : Type*} [Fintype Ω]
    (μ ν : NoiseDist Ω) (E : Ω → Prop) [DecidablePred E]
    (hμ : 0 < μ.eventProb E) (hν : 0 < ν.eventProb E) :
    max (μ.eventProb E) (ν.eventProb E) *
      tvDist (μ.abduct E hμ).prob (ν.abduct E hν).prob ≤ tvDist μ.prob ν.prob := by
  rcases le_total (μ.eventProb E) (ν.eventProb E) with h | h
  · rw [max_eq_right h]
    have hs := abduct_tv_scaled ν μ E hν hμ
    rw [conditional_tv_symm (ν.abduct E hν).prob (μ.abduct E hμ).prob,
      conditional_tv_symm ν.prob μ.prob] at hs
    exact hs
  · rw [max_eq_left h]
    exact abduct_tv_scaled μ ν E hμ hν

/-- A positive lower bound on the event mass converts an unconditional TV
certificate into a conditional certificate. The 1/α constant is sharp. -/
theorem abduct_tv_of_lower_mass {Ω : Type*} [Fintype Ω]
    (μ ν : NoiseDist Ω) (E : Ω → Prop) [DecidablePred E]
    (hμ : 0 < μ.eventProb E) (hν : 0 < ν.eventProb E)
    {α ε : ℝ} (hα : 0 < α) (hmass : α ≤ μ.eventProb E)
    (hε : tvDist μ.prob ν.prob ≤ ε) :
    tvDist (μ.abduct E hμ).prob (ν.abduct E hν).prob ≤ ε / α := by
  have hn := tvDist_nonneg (μ.abduct E hμ).prob (ν.abduct E hν).prob
  apply (le_div_iff₀ hα).2
  rw [mul_comm]
  exact le_trans (mul_le_mul_of_nonneg_right hmass hn)
    (le_trans (abduct_tv_scaled μ ν E hμ hν) hε)

/-- Finite stochastic evaluation is contractive in the *distribution of the
shared context*. This does not authorize independent resampling of it. -/
theorem finiteBind_tv_contract {X Y : Type*} [Fintype X] [Fintype Y]
    (p q : NoiseDist X) (k : X → NoiseDist Y) :
    tvDist (p.finiteBind k).prob (q.finiteBind k).prob ≤ tvDist p.prob q.prob := by
  exact tvDist_kernel_contraction p.prob q.prob (fun x y => (k x).prob y)
    (fun x y => (k x).nonneg y) (fun x => (k x).sum_one)

/-- Conditional evaluation under a common alternative kernel. Different
mechanisms may first be represented as two joint distributions on a common
(factual, alternative) output space, then conditioned by the same event. -/
theorem abduct_bind_tv_of_lower_mass {Ω Y : Type*} [Fintype Ω] [Fintype Y]
    (μ ν : NoiseDist Ω) (E : Ω → Prop) [DecidablePred E]
    (hμ : 0 < μ.eventProb E) (hν : 0 < ν.eventProb E)
    (k : Ω → NoiseDist Y) {α ε : ℝ} (hα : 0 < α)
    (hmass : α ≤ μ.eventProb E) (hε : tvDist μ.prob ν.prob ≤ ε) :
    tvDist ((μ.abduct E hμ).finiteBind k).prob ((ν.abduct E hν).finiteBind k).prob ≤ ε / α :=
  le_trans (finiteBind_tv_contract _ _ k) (abduct_tv_of_lower_mass μ ν E hμ hν hα hmass hε)

/-- A deterministic structural mechanism is exactly a Dirac kernel under the
existing finiteBind operation, so the conditional TV bound applies to marg. -/
theorem marg_eq_finiteBind_dirac {X Y Ω : Type*} [Fintype Ω] [Fintype Y]
    [DecidableEq Y] (μ : NoiseDist Ω) (P : CausalProcess X Y Ω) (x : X) (y : Y) :
    marg μ P x y = (μ.finiteBind (fun w => NoiseDist.dirac (P.eval x w))).prob y := by
  unfold marg NoiseDist.finiteBind NoiseDist.dirac
  rw [Finset.sum_filter]
  apply Finset.sum_congr rfl
  intro w _
  by_cases h : P.eval x w = y
  · simp [h]
  · have hn : y ≠ P.eval x w := Ne.symm h
    simp [h, hn]

 theorem abduct_marg_tv_of_lower_mass {X Y Ω : Type*} [Fintype Ω] [Fintype Y]
    [DecidableEq Y] (μ ν : NoiseDist Ω) (E : Ω → Prop) [DecidablePred E]
    (hμ : 0 < μ.eventProb E) (hν : 0 < ν.eventProb E)
    (P : CausalProcess X Y Ω) (x : X) {α ε : ℝ} (hα : 0 < α)
    (hmass : α ≤ μ.eventProb E) (hε : tvDist μ.prob ν.prob ≤ ε) :
    tvDist (marg (μ.abduct E hμ) P x) (marg (ν.abduct E hν) P x) ≤ ε / α := by
  have hp : marg (μ.abduct E hμ) P x =
      ((μ.abduct E hμ).finiteBind (fun w => NoiseDist.dirac (P.eval x w))).prob :=
    funext (marg_eq_finiteBind_dirac _ P x)
  have hq : marg (ν.abduct E hν) P x =
      ((ν.abduct E hν).finiteBind (fun w => NoiseDist.dirac (P.eval x w))).prob :=
    funext (marg_eq_finiteBind_dirac _ P x)
  rw [hp, hq]
  exact abduct_bind_tv_of_lower_mass μ ν E hμ hν _ hα hmass hε

end NoiseDist
end CGB.GenerativeCausalDomain
