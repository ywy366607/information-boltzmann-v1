import CGBAxioms.GenerativeCausalDomain.Core

/-!
# Block C: Gluing Obstructions, Cost-Gated Inquiry & Non-Monotonic Revision (`T3`, `T6`, `B3`, `B7`)

Proves:
* Type-1 local overlap conflict prohibits a shared global section;
* Type-2 global contextuality / satisfiability obstruction (`X=Y, Y=Z, X≠Z`): all pairwise
  constraints are individually satisfiable and admit uniform compatible single-variable
  marginals, yet no global model exists (`B7`);
* Conflict generates candidate inquiry targets, yet negative inquiry value occurs whenever
  action cost exceeds expected risk reduction;
* Non-monotonic belief revision (revoking an erroneous rule or splitting scope) violates the
  domain information order `⊑` yet strictly decreases real-world prediction loss (`B3`).
-/

noncomputable section

namespace CGB.GenerativeCausalDomain

/-- Type-1 overlap conflict: disagreeing local sections on `u ∈ U₁ ∩ U₂` admit no global section. -/
theorem overlap_conflict_no_global {U V : Type*} (U₁ U₂ : Set U)
    (s₁ : U₁ → V) (s₂ : U₂ → V) (u : U) (hu₁ : u ∈ U₁) (hu₂ : u ∈ U₂)
    (hconflict : s₁ ⟨u, hu₁⟩ ≠ s₂ ⟨u, hu₂⟩) :
    ¬ ∃ g : U → V, (∀ x : U₁, g x.1 = s₁ x) ∧ (∀ x : U₂, g x.1 = s₂ x) := by
  rintro ⟨g, hg₁, hg₂⟩
  apply hconflict
  exact (hg₁ ⟨u, hu₁⟩).symm.trans (hg₂ ⟨u, hu₂⟩)

/-- Uniform pair distribution supported on equal pairs `{(false, false), (true, true)}`. -/
def eqPairDist : NoiseDist (Bool × Bool) where
  prob p := if p.1 = p.2 then (1 / 2 : ℝ) else 0
  nonneg p := by split_ifs <;> norm_num
  sum_one := by
    rw [Fintype.sum_prod_type]
    norm_num

/-- Uniform pair distribution supported on unequal pairs `{(false, true), (true, false)}`. -/
def neqPairDist : NoiseDist (Bool × Bool) where
  prob p := if p.1 ≠ p.2 then (1 / 2 : ℝ) else 0
  nonneg p := by split_ifs <;> norm_num
  sum_one := by
    rw [Fintype.sum_prod_type]
    norm_num

/-- `B7` Type-2 obstruction: pairwise equality/inequality constraints `(x=y, y=z, x≠z)` are
all locally satisfiable with compatible `1/2` marginals, yet no global assignment exists. -/
theorem triangle_pairwise_sat_no_global :
    let c12 : Bool → Bool → Prop := fun x y => x = y
    let c23 : Bool → Bool → Prop := fun y z => y = z
    let c31 : Bool → Bool → Prop := fun z x => x ≠ z
    (∃ x y, c12 x y) ∧ (∃ y z, c23 y z) ∧ (∃ z x, c31 z x) ∧
      (∀ b : Bool, (∑ y : Bool, eqPairDist.prob (b, y)) = 1 / 2) ∧
      (∀ b : Bool, (∑ x : Bool, neqPairDist.prob (b, x)) = 1 / 2) ∧
      ¬ ∃ x y z : Bool, c12 x y ∧ c23 y z ∧ c31 z x := by
  refine ⟨⟨false, false, rfl⟩, ⟨false, false, rfl⟩, ⟨true, false, by decide⟩, ?_, ?_, ?_⟩
  · intro b; cases b <;> simp [eqPairDist]
  · intro b; cases b <;> simp [neqPairDist]
  · rintro ⟨x, y, z, h12, h23, h31⟩
    exact h31 (h12.trans h23)

/-- Cost-adjusted expected utility `J(H_t) - E[J(Revise(H_t, e))] - C(a)` of inquiry. -/
def inquiryValue (jBefore expJAfter actionCost : ℝ) : ℝ :=
  jBefore - expJAfter - actionCost

/-- A real structural contradiction with positive risk drop still yields negative inquiry value
whenever action cost exceeds expected improvement. -/
theorem contradiction_not_implies_positive_value
    (jBefore expJAfter actionCost : ℝ)
    (_h_drop : expJAfter < jBefore)
    (h_expensive : jBefore - expJAfter < actionCost) :
    inquiryValue jBefore expJAfter actionCost < 0 := by
  unfold inquiryValue
  linarith

/-- Partial Boolean rule assigning optional predictions `none` (undetermined) or `some b`. -/
abbrev PartialRule (X : Type*) := X → Option Bool

/-- Semantic information-refinement order `r₁ ⊑ r₂` (`none ≤ some b`). -/
def leRule {X : Type*} (r₁ r₂ : PartialRule X) : Prop :=
  ∀ x b, r₁ x = some b → r₂ x = some b

/-- Pointwise factual loss penalizing false predictions heavily relative to abstention. -/
def ruleLoss (truth : Bool → Bool) (r : PartialRule Bool) : ℝ :=
  ∑ x : Bool, match r x with
    | none => 1
    | some b => if b = truth x then 0 else 4

/-- `B3`: revising an overgeneralized belief `K₀` to a non-comparable belief `K₁` violates
semantic monotonicity (`¬ leRule K₀ K₁ ∧ ¬ leRule K₁ K₀`) while strictly reducing loss. -/
theorem nonmonotonic_revision_reduces_error :
    let truth : Bool → Bool := fun x => x
    let K₀ : PartialRule Bool := fun _ => some false
    let K₁ : PartialRule Bool := fun x => if x then some true else none
    ¬ leRule K₀ K₁ ∧ ¬ leRule K₁ K₀ ∧ ruleLoss truth K₁ < ruleLoss truth K₀ := by
  dsimp only
  refine ⟨?_, ?_, ?_⟩
  · intro hle
    have h := hle true false rfl
    simp at h
  · intro hle
    have h := hle true true rfl
    simp at h
  · simp [ruleLoss]

end CGB.GenerativeCausalDomain
