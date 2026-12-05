import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Tactic.Abel
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Topology.MetricSpace.Basic

/-! A fixed-version relation fit, goal-dependent decision margins and the cost in
accuracy of composing latent transitions. The geometric transfer is in the
actual design features of the posterior. It does not posit linear raw encodings. -/
noncomputable section
open scoped BigOperators
namespace CGB.SharedEvidenceReasoning

variable {I A X Y : Type*} [Fintype I]
  [AddCommGroup X] [Module ℝ X] [AddCommGroup Y] [Module ℝ Y]

/-- The posterior response is a possibly nonlinear base plus a *fixed* linear
residual operator. Both sources of interpolation defect are identified exactly. -/
theorem response_interpolation_defect (B : X →ₗ[ℝ] Y) (w : I → ℝ)
    (b : I → Y) (q : I → X) (b' : Y) (q' : X) :
    (b' + B q') - (∑ i, w i • (b i + B (q i))) =
      (b' - ∑ i, w i • b i) + B (q' - ∑ i, w i • q i) := by
  simp only [smul_add, Finset.sum_add_distrib, map_sub, map_sum, map_smul]
  abel

/-- Apply the same relation fit to action contrasts. The chosen goal supplies
one readout; its one-sided calibration errors cover any nonlinear remainder. -/
theorem shared_fit_goal_margin (B : X →ₗ[ℝ] Y) (g : Y →ₗ[ℝ] ℝ)
    (w : I → ℝ) (hw : ∀ i, 0 ≤ w i) (b : I → Y) (q : I → X) (b' : Y) (q' : X)
    (gap err : I → ℝ) (newGap e : ℝ)
    (anchors : ∀ i, gap i - err i ≤ g (b i + B (q i)))
    (atNew : g (b' + B q') - e ≤ newGap)
    (margin : e < (∑ i, w i * (gap i - err i)) +
      g ((b' - ∑ i, w i • b i) + B (q' - ∑ i, w i • q i))) :
    0 < newGap := by
  have h := congrArg g (response_interpolation_defect B w b q b' q')
  simp only [map_sub, map_sum, map_smul, smul_eq_mul] at h margin
  have bound : (∑ i, w i * (gap i - err i)) ≤ ∑ i, w i * g (b i + B (q i)) :=
    Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (anchors i) (hw i)
  linarith

/-- In a goal-specific score chart the affine part cancels. The same weights
interpolate the same joint context for each candidate. All terms are signed
winner-minus-rival gaps, so a common score offset does not consume the margin. -/
theorem goal_gap_transfer (w : I → ℝ) (hw : ∀ i, 0 ≤ w i)
    (mass : ∑ i, w i = 1) (x : I → X) (x' : X)
    (mix : x' = ∑ i, w i • x i) (L : X →ₗ[ℝ] ℝ) (offset : ℝ)
    (gap residual : I → ℝ) (gap' residual' : ℝ)
    (atAnchor : ∀ i, gap i = L (x i) + offset + residual i)
    (atNew : gap' = L x' + offset + residual')
    (err : I → ℝ) (e : ℝ) (anchorError : ∀ i, residual i ≤ err i)
    (newError : -e ≤ residual')
    (margin : e < ∑ i, w i * (gap i - err i)) : 0 < gap' := by
  have h : (∑ i, w i * (gap i - err i)) ≤ ∑ i, w i * (L (x i) + offset) := by
    apply Finset.sum_le_sum
    intro i _
    apply mul_le_mul_of_nonneg_left _ (hw i)
    linarith [atAnchor i, anchorError i]
  simp only [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, mass, one_mul] at h
  rw [atNew, mix, map_sum]
  simp only [map_smul, smul_eq_mul]
  linarith

/-- Exact affine transfer in a directly usable special case: with a common
whitened Euclidean metric, squared-distance action gaps are affine in the goal.
The two action means are fixed; the goal is free to change. -/
theorem squared_goal_gap (u v y : I → ℝ) :
    (∑ i, (y i - v i)^2) - (∑ i, (y i - u i)^2) =
      ∑ i, (2 * (u i - v i) * y i + (v i^2 - u i^2)) := by
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  ring

/-- Geometric coverage alone permits a local exception even at a midpoint. -/
theorem midpoint_can_reverse :
    let gap := fun x : ℝ => 2*x^2-1
    0 < gap (-1) ∧ 0 < gap 1 ∧ gap (((-1 : ℝ)+1)/2) < 0 := by norm_num

def errorBudget (L defect : ℕ → ℝ) (start : ℝ) : ℕ → ℝ
  | 0 => start
  | n+1 => L n * errorBudget L defect start n + defect n

/-- Shared imagined transitions following the same bound actions. Amplification
is only required on the true/imagined pair reached by this particular branch. -/
theorem rollout_distance {Z : Type*} [PseudoMetricSpace Z]
    (step : ℕ → Z → Z) (imagined actual : ℕ → Z) (L defect : ℕ → ℝ) (start : ℝ)
    (hstart : dist (imagined 0) (actual 0) ≤ start) (hL : ∀ n, 0 ≤ L n)
    (advance : ∀ n, imagined (n+1) = step n (imagined n))
    (amp : ∀ n, dist (step n (imagined n)) (step n (actual n)) ≤
        L n * dist (imagined n) (actual n))
    (localError : ∀ n, dist (step n (actual n)) (actual (n+1)) ≤ defect n)
    (n : ℕ) : dist (imagined n) (actual n) ≤ errorBudget L defect start n := by
  induction n with
  | zero => exact hstart
  | succ n ih =>
    rw [advance, errorBudget]
    exact (dist_triangle _ (step n (actual n)) _).trans
      (add_le_add ((amp n).trans (mul_le_mul_of_nonneg_left ih (hL n))) (localError n))

/-- End a branch using the current goal and every competing action. A
goal reversal changes this readout. Its pairwise sensitivity is charged once. -/
theorem endpoint_choice {Z : Type*} [PseudoMetricSpace Z] (goalValue : Z → A → ℝ)
    (z realZ : Z) (winner : A) (budget : ℝ) (hbudget : dist z realZ ≤ budget)
    (K : A → ℝ) (nonneg : ∀ a, 0 ≤ K a)
    (sensitivity : ∀ a, a ≠ winner →
      (goalValue z winner - goalValue z a) - (goalValue realZ winner - goalValue realZ a)
        ≤ K a * dist z realZ)
    (margin : ∀ a, a ≠ winner → K a * budget < goalValue z winner - goalValue z a) :
    ∀ a, a ≠ winner → goalValue realZ a < goalValue realZ winner := by
  intro a ha
  have h := mul_le_mul_of_nonneg_left hbudget (nonneg a)
  linarith [sensitivity a ha, margin a ha]

section Record
variable {Z T U G O : Type*}

/-- A continuation is a sequence of internal operations conditioned on already
available information. External observations, when included, are fixed inputs. -/
def follow (step : Z → U → Z) (z : Z) : List U → Z
  | [] => z
  | u :: us => follow step (step z u) us

/-- Commuting steps and agreement on reachable readouts suffice for a
self-contained record to execute arbitrary finite continuations exactly. -/
theorem record_simulates (step : Z → U → Z) (textStep : T → U → T)
    (encode : Z → T) (answer : Z → G → O) (readText : T → G → O)
    (advance : ∀ z u, encode (step z u) = textStep (encode z) u)
    (readout : ∀ z g, answer z g = readText (encode z) g)
    (z : Z) (us : List U) (g : G) :
    answer (follow step z us) g = readText (follow textStep (encode z) us) g := by
  induction us generalizing z with
  | nil => exact readout z g
  | cons u us ih => simpa only [follow, advance] using ih (step z u)

/-- Necessary and sufficient, including encoders with redundant descriptions:
the record alone determines every future answer iff each equal-code pair has
the same answers to every continuation and goal. The decoder is an existence
statement; the theorem does not pay for computing it or constructing the record. -/
theorem record_suffices_iff (step : Z → U → Z) (answer : Z → G → O) (encode : Z → T) :
    (∃ decode : Set.range encode → List U → G → O,
      ∀ z us g, decode ⟨encode z, z, rfl⟩ us g = answer (follow step z us) g) ↔
    (∀ z z', encode z = encode z' → ∀ us g,
      answer (follow step z us) g = answer (follow step z' us) g) := by
  constructor
  · rintro ⟨decode, h⟩ z z' eq us g
    have codeEq : (⟨encode z, z, rfl⟩ : Set.range encode) = ⟨encode z', z', rfl⟩ :=
      Subtype.ext eq
    exact (h z us g).symm.trans ((congrArg (fun c => decode c us g) codeEq).trans (h z' us g))
  · intro h
    refine ⟨fun c us g => answer (follow step (Classical.choose c.property) us) g, ?_⟩
    intro z us g
    exact h _ z (Classical.choose_spec (show ∃ x, encode x = encode z from ⟨z, rfl⟩)) us g

/-- A finite scratchpad needs enough distinguishable records for every
pairwise future-separable member of a finite family. A record may aggregate
any other shared state that remains accessible to the reader. -/
theorem record_capacity {J : Type*} [Fintype J] [Fintype T]
    (states : J → Z) (step : Z → U → Z) (answer : Z → G → O) (encode : Z → T)
    (sufficient : ∀ z z', encode z = encode z' → ∀ us g,
      answer (follow step z us) g = answer (follow step z' us) g)
    (separate : ∀ i j, i ≠ j → ∃ us g,
      answer (follow step (states i) us) g ≠ answer (follow step (states j) us) g) :
    Fintype.card J ≤ Fintype.card T := by
  apply Fintype.card_le_of_injective (fun i => encode (states i))
  intro i j h
  by_contra ne
  obtain ⟨us, g, diff⟩ := separate i j ne
  exact diff (sufficient _ _ h us g)
end Record

#print axioms record_simulates
#print axioms record_suffices_iff
#print axioms record_capacity
#print axioms response_interpolation_defect
#print axioms shared_fit_goal_margin
#print axioms goal_gap_transfer
#print axioms squared_goal_gap
#print axioms midpoint_can_reverse
#print axioms rollout_distance
#print axioms endpoint_choice
end CGB.SharedEvidenceReasoning
