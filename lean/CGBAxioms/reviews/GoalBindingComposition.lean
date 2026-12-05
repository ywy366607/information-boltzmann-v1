import reviews.JointLearningGenerativeClosure
import reviews.AdaptiveEvidenceGeometry

/-! Reuse of a learned conditional operator by binding an actually retained
result as its goal. Uniform law calibration, realizability and complete paid
work are explicit; no hypothesis says the desired goal was actually achieved. -/
noncomputable section
open scoped BigOperators
open Finset Real
namespace CGB.GoalBindingComposition
open CGB.JointLearningGenerativeClosure

/-- Rebinding one law to a goal preserves its strict winner when the signed
score error is smaller than half the margin over each actual alternative. -/
theorem goal_choice_margin {A : Type*} (actual forecast : A → ℝ)
    (winner : A) (error : ℝ)
    (herror : ∀ a, |forecast a - actual a| ≤ error)
    (hmargin : ∀ a, a ≠ winner → actual a + 2 * error < actual winner) :
    ∀ a, a ≠ winner → forecast a < forecast winner := by
  intro a ha
  have hl := (abs_le.mp (herror winner)).1
  have hu := (abs_le.mp (herror a)).2
  linarith [hmargin a ha]

/-- Two retained goals can select different actions using the same operator
on a common action set. Goal-dependent normalization leaves their order intact. -/
theorem distinct_goal_winners {A : Type*} {w₁ w₂ : A}
    (actual₁ actual₂ forecast₁ forecast₂ : A → ℝ)
    (error₁ error₂ offset₁ offset₂ : ℝ) (hdistinct : w₁ ≠ w₂)
    (herror₁ : ∀ a, |forecast₁ a - actual₁ a| ≤ error₁)
    (herror₂ : ∀ a, |forecast₂ a - actual₂ a| ≤ error₂)
    (hmargin₁ : ∀ a, a ≠ w₁ → actual₁ a + 2 * error₁ < actual₁ w₁)
    (hmargin₂ : ∀ a, a ≠ w₂ → actual₂ a + 2 * error₂ < actual₂ w₂) :
    forecast₁ w₂ - offset₁ < forecast₁ w₁ - offset₁ ∧
      forecast₂ w₁ - offset₂ < forecast₂ w₂ - offset₂ := by
  constructor
  · exact sub_lt_sub_right
      (goal_choice_margin actual₁ forecast₁ w₁ error₁ herror₁ hmargin₁ w₂ hdistinct.symm) _
  · exact sub_lt_sub_right
      (goal_choice_margin actual₂ forecast₂ w₂ error₂ herror₂ hmargin₂ w₁ hdistinct) _

/-- The current inverse binding chooses one concrete candidate. Calibration
and imperfect realization are charged separately from selecting the intent. -/
theorem inverse_reuse_bound {A : Type*}
    (actual estimate : A → ℝ) (selected reference : A)
    (calibration selectionError realization realized : ℝ)
    (hs : |estimate selected-actual selected| ≤ calibration)
    (hr : |estimate reference-actual reference| ≤ calibration)
    (hc : estimate selected ≤ estimate reference+selectionError)
    (he : realized ≤ actual selected+realization) :
    realized ≤ actual reference+2*calibration+selectionError+realization := by
  have h1 := (abs_le.mp hs).1
  have h2 := (abs_le.mp hr).2
  linarith

/-- An inaccurate retained goal costs its own calibration term. Real stored
operands have no model-prediction error merely from being reused; encoding,
world drift or a semantic readout mismatch still must be charged if present. -/
theorem retained_goal_error (exactGoal estimatedGoal output error : ℝ)
    (hg : |estimatedGoal-exactGoal| ≤ error) :
    |output-exactGoal| ≤ |output-estimatedGoal|+error := by
  calc
    _ = |(output-estimatedGoal)+(estimatedGoal-exactGoal)| := by congr 1; ring
    _ ≤ |output-estimatedGoal|+|estimatedGoal-exactGoal| := abs_add_le _ _
    _ ≤ _ := add_le_add (le_refl _) hg

/-- With a real uniform discrete margin, reuse of ONE calibrated law solves
its entire family of new bindings without independently identifying each one. -/
theorem inverse_reuses_discrete_law {T A : Type*} [DecidableEq A]
    (actions : T → Finset A) (best selected : T → A)
    (actual estimate : T → A → ℝ) (gap calibration : ℝ)
    (hb : ∀ t, best t ∈ actions t) (hs : ∀ t, selected t ∈ actions t)
    (hm : ∀ t a, a ∈ actions t → a ≠ best t → actual t (best t)+gap ≤ actual t a)
    (he : ∀ t a, a ∈ actions t → |estimate t a-actual t a| ≤ calibration)
    (hc : ∀ t, estimate t (selected t) ≤ estimate t (best t))
    (hg : 2*calibration < gap) : ∀ t, selected t = best t := by
  intro t
  apply evidence_selects_law (actions t) (best t) (selected t)
    (fun a => -actual t a) (fun a => -estimate t a) gap calibration (hb t) (hs t)
  · intro a ha hn
    have h := hm t a ha hn
    linarith
  · intro a ha
    simpa only [neg_sub_neg, abs_sub_comm] using he t a ha
  · have h := hc t
    linarith
  · exact hg

/-- The same calibration event is reused across tasks. The error bound has
no multiplier equal to the number of contexts or goal combinations. -/
theorem shared_family_excess_bound {T A : Type*} [Fintype T]
    (weight : T → ℝ) (actual estimate : T → A → ℝ)
    (selected reference : T → A) (realized : T → ℝ)
    (calibration selectionError realization : ℝ)
    (hw : ∀ t, 0 ≤ weight t) (hmass : ∑ t, weight t ≤ 1)
    (hcost : 0 ≤ 2*calibration+selectionError+realization)
    (hs : ∀ t, |estimate t (selected t)-actual t (selected t)| ≤ calibration)
    (hr : ∀ t, |estimate t (reference t)-actual t (reference t)| ≤ calibration)
    (hc : ∀ t, estimate t (selected t) ≤ estimate t (reference t)+selectionError)
    (he : ∀ t, realized t ≤ actual t (selected t)+realization) :
    (∑ t, weight t*(realized t-actual t (reference t))) ≤
      2*calibration+selectionError+realization := by
  calc
    _ ≤ ∑ t, weight t*(2*calibration+selectionError+realization) := by
      apply Finset.sum_le_sum
      intro t _
      apply mul_le_mul_of_nonneg_left _ (hw t)
      have h := inverse_reuse_bound (actual t) (estimate t) (selected t) (reference t)
        calibration selectionError realization (realized t) (hs t) (hr t) (hc t) (he t)
      linarith
    _ = (∑ t, weight t)*(2*calibration+selectionError+realization) := by rw [Finset.sum_mul]
    _ ≤ _ := by nlinarith

/-- Binding a known condition and a retained goal does not add a new law to
identify. All arities remain permitted; the caller supplies known operands. -/
theorem known_operands_keep_law_scope (law : ℕ) (arity n : ℕ)
    (args : Fin arity → Term V) (hlaw : law < n)
    (hargs : ∀ i, usesBefore n (args i)) :
    usesBefore n (Term.apply law arity args) := ⟨hlaw,hargs⟩

theorem composed_known_law_semantics
    (truth learned : ℕ → (n : ℕ) → (Fin n → V) → V)
    (n law arity : ℕ) (args : Fin arity → Term V)
    (h : ∀ j < n, learned j = truth j) (hlaw : law < n)
    (hargs : ∀ i, usesBefore n (args i)) :
    eval learned (Term.apply law arity args) = eval truth (Term.apply law arity args) :=
  shared_semantics truth learned n h _ (known_operands_keep_law_scope law arity n args hlaw hargs)

/-- Discovery is charged once at the shared law. Each actual application
still pays creation, read, bounded inverse comparison, execution, verification
and repair. Reusing a law does not make serving exponentially many tasks free. -/
theorem reusable_law_invoice {T : Type*} [Fintype T]
    (lawWork create read inverse execute verify repair : ℝ) (paid : T → ℝ)
    (h : ∀ t, paid t ≤ create+read+inverse+execute+verify+repair) :
    lawWork+∑ t, paid t ≤ lawWork+(Fintype.card T : ℝ)*
      (create+read+inverse+execute+verify+repair) := by
  apply add_le_add (le_refl lawWork)
  calc
    _ ≤ ∑ _t : T, (create+read+inverse+execute+verify+repair) :=
      Finset.sum_le_sum (fun t _ => h t)
    _ = _ := by simp; ring

/-- Actual re-anchoring prevents a product of all historical model transport
errors: each new inverse call is bounded against its own real condition/goal.
The theorem charges a uniform bound; it does not assert it is already learned. -/
theorem reanchored_calls_no_error_product {T A : Type*}
    (actual estimate : T → A → ℝ) (selected reference : T → A)
    (realized : T → ℝ) (calibration selectionError realization : ℝ)
    (hs : ∀ t, |estimate t (selected t)-actual t (selected t)| ≤ calibration)
    (hr : ∀ t, |estimate t (reference t)-actual t (reference t)| ≤ calibration)
    (hc : ∀ t, estimate t (selected t) ≤ estimate t (reference t)+selectionError)
    (he : ∀ t, realized t ≤ actual t (selected t)+realization) :
    ∀ t, realized t ≤ actual t (reference t)+2*calibration+selectionError+realization := by
  intro t
  exact inverse_reuse_bound (actual t) (estimate t) (selected t) (reference t)
    calibration selectionError realization _ (hs t) (hr t) (hc t) (he t)

#print axioms inverse_reuse_bound
#print axioms retained_goal_error
#print axioms inverse_reuses_discrete_law
#print axioms shared_family_excess_bound
#print axioms known_operands_keep_law_scope
#print axioms composed_known_law_semantics
#print axioms reusable_law_invoice
#print axioms reanchored_calls_no_error_product

/-- One uniform law-calibration event controls its reused goal family.
This is an explicit shared event: N unrelated pointwise confidence statements
cannot be substituted for it without paying their union/coverage cost. -/
theorem shared_inverse_family_risk {Ω T A : Type*} [Fintype Ω] [Fintype T]
    [DecidableEq A] (prob : Ω → ℝ) (weight : T → ℝ)
    (selected : Ω → T → A) (best : T → A) (good : Ω → Prop)
    [DecidablePred good]
    (hp : ∀ o, 0 ≤ prob o) (hw : ∀ t, 0 ≤ weight t)
    (hm : ∑ t, weight t ≤ 1)
    (hg : ∀ o, good o → ∀ t, selected o t = best t) :
    (∑ o, prob o*(∑ t, weight t*(if selected o t = best t then 0 else 1))) ≤
      ∑ o, prob o*(if good o then 0 else 1) := by
  apply Finset.sum_le_sum
  intro o _
  apply mul_le_mul_of_nonneg_left _ (hp o)
  by_cases h : good o
  · simp [h, hg o h]
  · simp only [h, ↓reduceIte]
    calc
      _ ≤ ∑ t, weight t := by
        apply Finset.sum_le_sum
        intro t _
        split_ifs
        · simpa using hw t
        · simp
      _ ≤ 1 := hm

/-- Non-iid distinguishing evidence plus a polynomial FULL invoice implies
a stretched exponential risk envelope for the reused inverse family. The
uniform good-law event, real candidate coverage/realization and risk readout
remain physical obligations. No desired result is treated as observation. -/
theorem adaptive_inverse_family_escape
    {Ω T A S O : Type*} [Fintype Ω] [Fintype T] [Fintype O] [DecidableEq A]
    (prob : Ω → ℝ) (weight : T → ℝ) (selected : Ω → T → A) (best : T → A)
    (good : Ω → Prop) [DecidablePred good]
    (next : S → O → S) (response : S → O → ℝ) (score : S → O → ℝ) (initial : S)
    (risk cost budget prefactor information kappa : ℝ) (samples n degree : ℕ)
    (hp : ∀ o, 0 ≤ prob o) (hw : ∀ t, 0 ≤ weight t)
    (hm : ∑ t, weight t ≤ 1)
    (hg : ∀ o, good o → ∀ t, selected o t = best t)
    (hread : risk ≤ ∑ o, prob o*(∑ t, weight t*(if selected o t = best t then 0 else 1)))
    (hresponse : ∀ s o, 0 ≤ response s o)
    (hpre : 0 < prefactor)
    (hcond : ∀ s, (∑ o, response s o*Real.exp (-score s o)) ≤ Real.exp (-information))
    (hbad : (∑ o, prob o*(if good o then 0 else 1)) ≤
      prefactor*CGB.AdaptiveEvidenceGeometry.expEvidence next response score samples initial)
    (hpay : Real.log (prefactor/Real.exp (-kappa*n)) ≤ information*samples)
    (hcost : 0 ≤ cost) (hbudget : 0 < budget) (hk : 0 ≤ kappa) (hdegree : degree ≠ 0)
    (hinvoice : cost ≤ budget*((n : ℝ)+2)^degree) :
    risk ≤ Real.exp (2*kappa)*Real.exp (-kappa*(cost/budget)^((degree : ℝ)⁻¹)) := by
  have hf := shared_inverse_family_risk prob weight selected best good hp hw hm hg
  have he := CGB.AdaptiveEvidenceGeometry.adaptive_sample_invoice next response score initial
    (∑ o, prob o*(if good o then 0 else 1)) prefactor information
    (Real.exp (-kappa*n)) samples hresponse hpre (Real.exp_pos _) hcond hbad hpay
  have hr : risk ≤ 1*Real.exp (-kappa*n) := by simpa using hread.trans (hf.trans he)
  simpa using growing_world_paid_escape risk cost budget 1 kappa n degree
    hcost hbudget (by norm_num) hk hdegree hinvoice hr

#print axioms shared_inverse_family_risk
#print axioms adaptive_inverse_family_escape


open CGB.JointLearningDynamics CGB.JointLearningEscape
/-- Bind the shared-family result to the ORIGINAL executed body/world events.
Policy reads only learnerPart; hidden unread world is not a law oracle. The
invoice is the actual Flow.cost increment on every executed path, including
failed and unfinished work. The external readout premise pays realization. -/
theorem original_evolve_inverse_family_escape
    {X K B W P View Act Y Ω T A S O : Type}
    [Fintype Ω] [Fintype T] [Fintype O] [DecidableEq A]
    (dynamics : Transition X K B W P View Act Y)
    (initial : Flow X K B W P) (steps : Ω → List Beat)
    (selectBody : BodyView X K B P → T → A) (best : T → A)
    (external : Ω → ℝ) (prob : Ω → ℝ) (weight : T → ℝ)
    (good : Ω → Prop) [DecidablePred good]
    (next : S → O → S) (response : S → O → ℝ) (score : S → O → ℝ) (history : S)
    (budget prefactor information kappa : ℝ) (samples n degree : ℕ)
    (hp : ∀ o, 0 ≤ prob o) (hprob : ∑ o, prob o = 1)
    (hw : ∀ t, 0 ≤ weight t) (hm : ∑ t, weight t ≤ 1)
    (hg : ∀ o, good o → ∀ t,
      selectBody (learnerPart (events dynamics initial (steps o))) t = best t)
    (hread : ∀ o, external o ≤ ∑ t, weight t*
      (if selectBody (learnerPart (events dynamics initial (steps o))) t = best t then 0 else 1))
    (hresponse : ∀ s o, 0 ≤ response s o) (hpre : 0 < prefactor)
    (hcond : ∀ s, (∑ o, response s o*Real.exp (-score s o)) ≤ Real.exp (-information))
    (hbad : (∑ o, prob o*(if good o then 0 else 1)) ≤
      prefactor*CGB.AdaptiveEvidenceGeometry.expEvidence next response score samples history)
    (hpay : Real.log (prefactor/Real.exp (-kappa*n)) ≤ information*samples)
    (hbudget : 0 < budget) (hk : 0 ≤ kappa) (hdegree : degree ≠ 0)
    (hwork : ∀ o, ((events dynamics initial (steps o)).cost : ℝ)-initial.cost ≤
      budget*((n : ℝ)+2)^degree)
    (hpaid : ∀ o, 0 ≤ ((events dynamics initial (steps o)).cost : ℝ)-initial.cost) :
    let cost := ∑ o, prob o*(((events dynamics initial (steps o)).cost : ℝ)-initial.cost)
    (∑ o, prob o*external o) ≤
      Real.exp (2*kappa)*Real.exp (-kappa*(cost/budget)^((degree : ℝ)⁻¹)) := by
  dsimp only
  have hC : 0 ≤ ∑ o, prob o*(((events dynamics initial (steps o)).cost : ℝ)-initial.cost) :=
    Finset.sum_nonneg (fun o _ => mul_nonneg (hp o) (hpaid o))
  have hi : (∑ o, prob o*(((events dynamics initial (steps o)).cost : ℝ)-initial.cost)) ≤
      budget*((n : ℝ)+2)^degree := by
    calc
      _ ≤ ∑ o, prob o*(budget*((n : ℝ)+2)^degree) :=
        Finset.sum_le_sum (fun o _ => mul_le_mul_of_nonneg_left (hwork o) (hp o))
      _ = _ := by rw [← Finset.sum_mul, hprob, one_mul]
  apply adaptive_inverse_family_escape prob weight
    (fun o => selectBody (learnerPart (events dynamics initial (steps o)))) best good
    next response score history (∑ o, prob o*external o) _ budget prefactor information
    kappa samples n degree hp hw hm hg
  · exact Finset.sum_le_sum (fun o _ => mul_le_mul_of_nonneg_left (hread o) (hp o))
  · exact hresponse
  · exact hpre
  · exact hcond
  · exact hbad
  · exact hpay
  · exact hC
  · exact hbudget
  · exact hk
  · exact hdegree
  · exact hi

#print axioms original_evolve_inverse_family_escape

end CGB.GoalBindingComposition
