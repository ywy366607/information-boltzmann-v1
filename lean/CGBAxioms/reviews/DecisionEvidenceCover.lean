import reviews.GoalBindingComposition
import Mathlib.Data.Finset.Max

noncomputable section
open scoped BigOperators
namespace CGB.DecisionEvidenceCover

variable {H Y A I T B : Type*} [Fintype H] [Fintype Y]

def pairWeight (d : H × H → ℝ) (p : H → ℝ) (i : H × H) : ℝ :=
  d i * Real.sqrt (p i.1 * p i.2)

def ambiguity (d : H × H → ℝ) (p : H → ℝ) : ℝ := ∑ i, pairWeight d p i

def separation (P Q : Y → ℝ) : ℝ := 1 - ∑ y, Real.sqrt (P y * Q y)

def removed (d : H × H → ℝ) (p : H → ℝ) (L : H → Y → ℝ) : ℝ :=
  ∑ i, pairWeight d p i * separation (L i.1) (L i.2)

theorem ambiguity_scale (d : H × H → ℝ) (p : H → ℝ) (m : ℝ) (hm : 0 ≤ m) :
    ambiguity d (fun h => m * p h) = m * ambiguity d p := by
  unfold ambiguity pairWeight
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  rw [show m * p i.1 * (m * p i.2) = m ^ 2 * (p i.1 * p i.2) by ring,
      Real.sqrt_mul (sq_nonneg m), Real.sqrt_sq hm]
  ring

theorem receipt_ambiguity_drop (d : H × H → ℝ) (p : H → ℝ) (L : H → Y → ℝ)
    (hp : ∀ h, 0 ≤ p h) :
    (∑ y, ambiguity d (fun h => p h * L h y)) = ambiguity d p - removed d p L := by
  unfold ambiguity removed
  rw [Finset.sum_comm, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  have h (y : Y) : pairWeight d (fun h => p h * L h y) i =
      pairWeight d p i * Real.sqrt (L i.1 y * L i.2 y) := by
    unfold pairWeight
    rw [show p i.1 * L i.1 y * (p i.2 * L i.2 y) =
        (p i.1 * p i.2) * (L i.1 y * L i.2 y) by ring,
        Real.sqrt_mul (mul_nonneg (hp _) (hp _))]
    ring
  simp_rw [h, ← Finset.mul_sum, separation]
  ring

theorem posterior_ambiguity_drop (d : H × H → ℝ) (p : H → ℝ) (L : H → Y → ℝ)
    (m : Y → ℝ) (post : Y → H → ℝ) (hp : ∀ h, 0 ≤ p h) (hm : ∀ y, 0 ≤ m y)
    (bayes : ∀ y h, m y * post y h = p h * L h y) :
    (∑ y, m y * ambiguity d (post y)) = ambiguity d p - removed d p L := by
  calc
    _ = ∑ y, ambiguity d (fun h => p h * L h y) := by
      apply Finset.sum_congr rfl
      intro y _
      rw [← ambiguity_scale d _ _ (hm y)]
      simp_rw [bayes]
    _ = _ := receipt_ambiguity_drop d p L hp

theorem gibbs_loss_le_ambiguity (d : H × H → ℝ) (p : H → ℝ)
    (hd : ∀ i, 0 ≤ d i) (hp : ∀ h, 0 ≤ p h) (hu : ∀ h, p h ≤ 1) :
    (∑ i : H × H, d i * (p i.1 * p i.2)) ≤ ambiguity d p := by
  apply Finset.sum_le_sum
  intro i _
  apply mul_le_mul_of_nonneg_left _ (hd i)
  have he : 0 ≤ p i.1 * p i.2 := mul_nonneg (hp _) (hp _)
  have hu' : p i.1 * p i.2 ≤ 1 := by
    calc
      _ ≤ 1 * p i.2 := mul_le_mul_of_nonneg_right (hu _) (hp _)
      _ ≤ 1 := by simpa using hu i.2
  have hs : (p i.1 * p i.2)^2 ≤ p i.1 * p i.2 := by
    nlinarith [mul_nonneg he (sub_nonneg.mpr hu')]
  simpa only [Real.sqrt_sq he] using Real.sqrt_le_sqrt hs

/-- A binary statistic of a receipt. Failure or no consumption can be coded as
false, but its mass must be present in the actual channel. -/
def binaryLaw (r : ℝ) (y : Bool) : ℝ := if y then r else 1-r

theorem binary_gap (p q : ℝ) (hp : p ∈ Set.Icc 0 1) (hq : q ∈ Set.Icc 0 1) :
    (p-q)^2 / 2 ≤ separation (binaryLaw p) (binaryLaw q) := by
  let a := Real.sqrt p
  let b := Real.sqrt q
  let c := Real.sqrt (1-p)
  let e := Real.sqrt (1-q)
  have ha : a^2 = p := Real.sq_sqrt hp.1
  have hb : b^2 = q := Real.sq_sqrt hq.1
  have hc : c^2 = 1-p := Real.sq_sqrt (sub_nonneg.mpr hp.2)
  have he : e^2 = 1-q := Real.sq_sqrt (sub_nonneg.mpr hq.2)
  have hnorm : (a+b)^2+(c+e)^2 ≤ 4 := by
    nlinarith [sq_nonneg (a-b), sq_nonneg (c-e)]
  have hdiff : (a-b)*(a+b)-(c-e)*(c+e) = 2*(p-q) := by nlinarith
  have hcs : ((a-b)*(a+b)-(c-e)*(c+e))^2 ≤
      ((a-b)^2+(c-e)^2)*((a+b)^2+(c+e)^2) := by
    nlinarith [sq_nonneg ((a-b)*(c+e)+(c-e)*(a+b))]
  have hmul := mul_le_mul_of_nonneg_left hnorm
    (add_nonneg (sq_nonneg (a-b)) (sq_nonneg (c-e)))
  rw [hdiff] at hcs
  unfold separation
  rw [Fintype.sum_bool]
  simp only [binaryLaw, Bool.false_eq_true, ite_false, ite_true]
  rw [Real.sqrt_mul (sub_nonneg.mpr hp.2), Real.sqrt_mul hp.1]
  change (p-q)^2/2 ≤ 1 - (a*b + c*e)
  nlinarith

theorem anchored_binary_gap (p q u v δ η : ℝ)
    (hp : p ∈ Set.Icc 0 1) (hq : q ∈ Set.Icc 0 1)
    (hsep : δ ≤ u-v) (hleft : |p-u| ≤ η) (hright : |q-v| ≤ η) :
    (max 0 (δ-2*η))^2 / 2 ≤ separation (binaryLaw p) (binaryLaw q) := by
  apply le_trans _ (binary_gap p q hp hq)
  have h : max 0 (δ-2*η) ≤ |p-q| := by
    apply max_le (abs_nonneg _)
    linarith [(abs_le.mp hleft).1, (abs_le.mp hright).2, le_abs_self (p-q)]
  exact div_le_div_of_nonneg_right
    (by simpa using pow_le_pow_left₀ (le_max_left 0 (δ-2*η)) h 2) (by norm_num)

/-- The current inverse solver materializes the probe. Its probability errors
include the retained-goal/transport error and real action realization. -/
theorem inverse_anchor_gap
    (actualL predictedL actualR predictedR : A → ℝ) (selected reference : A)
    (p q u v δ c e r : ℝ)
    (hp : p ∈ Set.Icc 0 1) (hq : q ∈ Set.Icc 0 1) (hsep : δ ≤ u-v)
    (hsL : |predictedL selected-actualL selected| ≤ c)
    (hrL : |predictedL reference-actualL reference| ≤ c)
    (hcL : predictedL selected ≤ predictedL reference+e)
    (heL : |p-u| ≤ actualL selected+r) (hrefL : actualL reference = 0)
    (hsR : |predictedR selected-actualR selected| ≤ c)
    (hrR : |predictedR reference-actualR reference| ≤ c)
    (hcR : predictedR selected ≤ predictedR reference+e)
    (heR : |q-v| ≤ actualR selected+r) (hrefR : actualR reference = 0) :
    (max 0 (δ-2*(2*c+e+r)))^2 / 2 ≤ separation (binaryLaw p) (binaryLaw q) := by
  apply anchored_binary_gap p q u v δ (2*c+e+r) hp hq hsep
  · have h := GoalBindingComposition.inverse_reuse_bound actualL predictedL selected reference
        c e r |p-u| hsL hrL hcL heL
    rwa [hrefL, zero_add] at h
  · have h := GoalBindingComposition.inverse_reuse_bound actualR predictedR selected reference
        c e r |q-v| hsR hrR hcR heR
    rwa [hrefR, zero_add] at h

/-- Construct a probe by the finite inverse comparison. `residual` is the
actual cost of missing the shared retained goal, before action realization.
Both conditional response errors must be controlled by that same residual. -/
theorem generated_anchor_gap [DecidableEq A] (menu : Finset A) (ref : A)
    (residual estimate left right : A → ℝ) (u v δ calibration realization : ℝ)
    (href : ref ∈ menu) (hsep : δ ≤ u-v)
    (hcal : ∀ a ∈ menu, |estimate a-residual a| ≤ calibration)
    (hleft : ∀ a ∈ menu, left a ∈ Set.Icc 0 1 ∧ |left a-u| ≤ residual a+realization)
    (hright : ∀ a ∈ menu, right a ∈ Set.Icc 0 1 ∧ |right a-v| ≤ residual a+realization) :
    ∃ a ∈ menu, (max 0 (δ-2*(residual ref+2*calibration+realization)))^2/2 ≤
      separation (binaryLaw (left a)) (binaryLaw (right a)) := by
  obtain ⟨a, ha, hmin⟩ := Finset.exists_min_image menu estimate ⟨ref, href⟩
  refine ⟨a, ha, anchored_binary_gap _ _ u v δ _ (hleft a ha).1 (hright a ha).1 hsep ?_ ?_⟩
  · have h := GoalBindingComposition.inverse_reuse_bound residual estimate a ref calibration 0
      realization |left a-u| (hcal a ha) (hcal ref href) (by simpa using hmin ref href) (hleft a ha).2
    linarith
  · have h := GoalBindingComposition.inverse_reuse_bound residual estimate a ref calibration 0
      realization |right a-v| (hcal a ha) (hcal ref href) (by simpa using hmin ref href) (hright a ha).2
    linarith

omit [Fintype H] in
/-- Readout factorization supplies a coordinate to resolve. A typed parent ID
alone gives no such implication. -/
theorem disagreeing_coordinate
    (coord : H → I → B) (choose : (I → B) → T → A) {h g : H} {t : T}
    (hne : choose (coord h) t ≠ choose (coord g) t) : ∃ i, coord h i ≠ coord g i := by
  by_contra! h
  exact hne (congrArg (fun z => choose z t) (funext h))

omit [Fintype H] in
/-- Different targets add tasks, not probes, if their readout factors through
these law coordinates and the same materialized probes separate them. -/
theorem inverse_probes_cover
    (coord : H → I → B) (choose : (I → B) → T → A)
    (probe : I → A) (L : A → H → Y → ℝ) (κ : ℝ)
    (hsep : ∀ i h g, coord h i ≠ coord g i → separation (L (probe i) h) (L (probe i) g) ≥ κ)
    {h g : H} {t : T} (hne : choose (coord h) t ≠ choose (coord g) t) :
    ∃ i, κ ≤ separation (L (probe i) h) (L (probe i) g) := by
  obtain ⟨i, hi⟩ := disagreeing_coordinate coord choose hne
  exact ⟨i, hsep i h g hi⟩

/-- Charge exactly the covered mass; uncovered pairs need not have useful
probes. Summing over coordinate probes also counts duplicate probes safely. -/
theorem total_cover_removal [Fintype I]
    (w : H × H → ℝ) (s : I → H × H → ℝ) (covered : Finset (H × H)) (κ : ℝ)
    (hw : ∀ e, 0 ≤ w e) (hs : ∀ i e, 0 ≤ s i e)
    (cover : ∀ e ∈ covered, ∃ i, κ ≤ s i e) :
    κ * (∑ e ∈ covered, w e) ≤ ∑ i, ∑ e, w e * s i e := by
  classical
  rw [Finset.mul_sum, Finset.sum_comm]
  calc
    _ ≤ ∑ e ∈ covered, ∑ i, w e * s i e := by
      apply Finset.sum_le_sum
      intro e he
      obtain ⟨i, hi⟩ := cover e he
      calc
        κ * w e ≤ w e * s i e := by simpa [mul_comm] using mul_le_mul_of_nonneg_left hi (hw e)
        _ ≤ _ := Finset.single_le_sum (f := fun j => w e * s j e)
          (fun j _ => mul_nonneg (hw e) (hs j e)) (Finset.mem_univ i)
    _ ≤ _ := Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ covered)
      (fun e _ _ => Finset.sum_nonneg (fun i _ => mul_nonneg (hw e) (hs i e)))

theorem attained_cover_removal [Fintype I] [Nonempty I]
    (w : H × H → ℝ) (s : I → H × H → ℝ) (covered : Finset (H × H)) (κ α : ℝ)
    (hk : 0 ≤ κ) (hw : ∀ e, 0 ≤ w e) (hs : ∀ i e, 0 ≤ s i e)
    (cover : ∀ e ∈ covered, ∃ i, κ ≤ s i e)
    (mass : α * (∑ e, w e) ≤ ∑ e ∈ covered, w e) :
    ∃ i, (κ*α / Fintype.card I) * (∑ e, w e) ≤ ∑ e, w e * s i e := by
  classical
  let f : I → ℝ := fun i => ∑ e, w e * s i e
  obtain ⟨i, _, hi⟩ := Finset.exists_max_image Finset.univ f Finset.univ_nonempty
  refine ⟨i, ?_⟩
  have hsum : (∑ j, f j) ≤ (Fintype.card I : ℝ) * f i := by
    calc
      _ ≤ ∑ _j : I, f i := Finset.sum_le_sum hi
      _ = _ := by simp
  have h := (mul_le_mul_of_nonneg_left mass hk).trans (total_cover_removal w s covered κ hw hs cover)
  have hcard : 0 < (Fintype.card I : ℝ) := by exact_mod_cast Fintype.card_pos
  rw [div_mul_eq_mul_div, div_le_iff₀ hcard]
  simpa [mul_assoc, mul_comm, mul_left_comm] using h.trans hsum

theorem contraction_after_consumption (d : H × H → ℝ) (p : H → ℝ) (L : H → Y → ℝ)
    (m : Y → ℝ) (post : Y → H → ℝ) (gap : ℝ)
    (hp : ∀ h, 0 ≤ p h) (hm : ∀ y, 0 ≤ m y)
    (bayes : ∀ y h, m y * post y h = p h * L h y)
    (hgap : gap * ambiguity d p ≤ removed d p L) :
    (∑ y, m y * ambiguity d (post y)) ≤ (1-gap) * ambiguity d p := by
  rw [posterior_ambiguity_drop d p L m post hp hm bayes]
  linarith

open CGB.JointLearningDynamics in
/-- The same native inverse call can choose a different contact on the next
issue. Only an actual consumed result can take this revision branch; arrival
on its own never changes the learned condition. -/
theorem consumed_revision_changes_inverse
    {X K C W P V Act Obs : Type} (d : Transition X K C W P V Act Obs)
    (s : Flow X K C W P) (probe : C → Act)
    (w : W) (o : Obs) (fee : ℕ) (x : X) (k : K) (c : C) (p : P) (learnFee : ℕ)
    (hc : d.consume s.world s.fast s.knowledge s.condition = (w, some o, fee))
    (hr : d.revise s.fast s.knowledge s.condition s.pending o = (x,k,c,p,learnFee))
    (hchoice : d.choose x k c (d.visible w) = probe c)
    (before : probe s.condition ≠ probe c) :
    let next := evolve d s .receive
    d.choose next.fast next.knowledge next.condition (d.visible next.world) ≠ probe s.condition ∧
      next.received = s.received + 1 ∧ next.cost = s.cost + fee + learnFee := by
  simp [evolve, hc, hr, hchoice, Ne.symm before]

/-- Resource composition: the second term remains an external error, e.g.
missed laws or physical realization. It cannot disappear into Bayes risk. -/
theorem covered_clock_with_residual
    (risk residual initial κ C A exponent : ℝ) (gap : ℕ → ℝ) (n : ℕ)
    (hi : 0 ≤ initial) (hupper : ∀ j < n, gap j ≤ 1)
    (hread : risk - residual ≤ initial * (∏ j ∈ Finset.range n, (1-gap j)))
    (hclock : κ*(C/A)^exponent ≤ ∑ j ∈ Finset.range n, gap j) :
    risk ≤ initial * Real.exp (-κ*(C/A)^exponent) + residual := by
  have h := JointLearningEscape.variable_clock_resource (risk-residual) initial 1 κ C A exponent
    gap n hi zero_le_one hupper (by simpa using hread) hclock
  rw [one_mul] at h
  linarith

/-- `none` is a genuine observed failure to obtain a usable receipt, not a
response silently discarded from the invoice. `P` is conditional on reading. -/
def readLaw (r : ℝ) (P : Y → ℝ) : Option Y → ℝ
  | none => 1-r
  | some y => r * P y

theorem read_separation (P Q : Y → ℝ) (r s : ℝ) (hr : 0 ≤ r) (hs : 0 ≤ s) :
    separation (readLaw r P) (readLaw s Q) =
      separation (binaryLaw r) (binaryLaw s) + Real.sqrt (r*s) * separation P Q := by
  unfold separation
  rw [Fintype.sum_option, Fintype.sum_bool]
  simp only [readLaw, binaryLaw, Bool.false_eq_true, ite_false, ite_true]
  have h (y : Y) : Real.sqrt (r * P y * (s * Q y)) =
      Real.sqrt (r*s) * Real.sqrt (P y*Q y) := by
    rw [show r*P y*(s*Q y) = (r*s)*(P y*Q y) by ring, Real.sqrt_mul (mul_nonneg hr hs)]
  simp_rw [h, ← Finset.mul_sum]
  ring

theorem common_read_rate (P Q : Y → ℝ) (r : ℝ) (hr : r ∈ Set.Icc 0 1) :
    separation (readLaw r P) (readLaw r Q) = r * separation P Q := by
  rw [read_separation P Q r r hr.1 hr.1, ← sq, Real.sqrt_sq hr.1]
  unfold separation binaryLaw
  rw [Fintype.sum_bool]
  simp only [Bool.false_eq_true, ite_false, ite_true, ← sq, Real.sqrt_sq hr.1,
    Real.sqrt_sq (sub_nonneg.mpr hr.2)]
  ring

example (p q : ℝ) (hp : p ∈ Set.Icc 0 1) (hq : q ∈ Set.Icc 0 1)
    (hl : |p-3/4| ≤ 1/10) (hr : |q-1/4| ≤ 1/10) :
    (9/200 : ℝ) ≤ separation (binaryLaw p) (binaryLaw q) := by
  have h := anchored_binary_gap p q (3/4) (1/4) (1/2) (1/10) hp hq (by norm_num) hl hr
  norm_num at h ⊢
  exact h

#print axioms posterior_ambiguity_drop
#print axioms gibbs_loss_le_ambiguity
#print axioms anchored_binary_gap
#print axioms inverse_anchor_gap
#print axioms generated_anchor_gap
#print axioms inverse_probes_cover
#print axioms attained_cover_removal
#print axioms contraction_after_consumption
#print axioms consumed_revision_changes_inverse
#print axioms covered_clock_with_residual
end CGB.DecisionEvidenceCover
