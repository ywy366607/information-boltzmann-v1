import CGBAxioms.GenerativeCausalDomain.V2_ExpectationCarrier
import Mathlib.MeasureTheory.Constructions.BorelSpace.Order
import Mathlib.MeasureTheory.Measure.Lebesgue.Basic
import Mathlib.MeasureTheory.Integral.Lebesgue.Basic

/-! Candidate: the concrete scalar and partial randomizations needed by the
statistical powerdomain construction. Integrals are defined only after showing
measurability of their integrands. We do not yet construct E as an ωQBS morphism
R X → J X (joint parameter measurability and monotone convergence are next),
nor the ω-closed image T or the normalized subobject P. -/
noncomputable section
open MeasureTheory OmegaCompletePartialOrder
open scoped ENNReal
namespace CGB.GenerativeCausalDomain
namespace RandomizedExpectation

/-- The nonflat scalar order used for nonnegative, possibly infinite weights. -/
@[reducible] def scalarCPO : OmegaCompletePartialOrder ℝ≥0∞ where
  ωSup c := ⨆ n : ℕ, c n
  le_ωSup c n := le_iSup (fun n : ℕ => c n) n
  ωSup_le c a h := iSup_le h

local instance : OmegaCompletePartialOrder ℝ≥0∞ := scalarCPO
local instance (X : Type*) [OmegaCompletePartialOrder X] :
    OmegaCompletePartialOrder (WithBot X) := OrderedPartiality.orderedWithBotCPO X

/-- Borel random weights and pointwise countable monotone suprema. -/
def scalar : OmegaQBS ℝ≥0∞ where
  toQBS := QBS.ofMeasurable ℝ≥0∞
  ωSup_closed c hmono hc := by
    change Measurable (fun r => ⨆ n : ℕ, c n r)
    exact Measurable.iSup hc

abbrev seed : OmegaQBS (DiscreteOrder ℝ) := OmegaQBS.ofMeasurableDiscrete ℝ

/-- Partial randomization uses the actual nonflat lift, not a flat Part. -/
abbrev randomizationSpace {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :=
  OmegaQBS.exp seed (OrderedPartiality.liftOrdered oX)

def integrand {X : Type*} [OmegaCompletePartialOrder X] {oX : OmegaQBS X}
    (α : OmegaQBSHom seed (OrderedPartiality.liftOrdered oX))
    (w : OmegaQBSHom oX scalar) (r : ℝ) : ℝ≥0∞ :=
  WithBot.recBotCoe 0 (fun x => w.toHom x) (α.toHom r)

/-- The partial randomization supplies a measurable defined domain and a
measurable/admissible witness on that domain. Unsuccessful outcomes contribute
zero weight. This proof does not presume that X itself is a measurable space. -/
theorem integrand_measurable {X : Type*} [OmegaCompletePartialOrder X] {oX : OmegaQBS X}
    (α : OmegaQBSHom seed (OrderedPartiality.liftOrdered oX))
    (w : OmegaQBSHom oX scalar) : Measurable (integrand α w) := by
  classical
  have hα := α.map_mem (show (fun r : ℝ => (r : DiscreteOrder ℝ)) ∈ seed.M from measurable_id)
  change MeasurableSet {r : ℝ | α.toHom r ≠ ⊥} ∧
    (Nonempty X → ∃ β ∈ oX.M, ∀ r : ℝ, α.toHom r ≠ ⊥ → α.toHom r = (β r : WithBot X)) at hα
  rcases hα with ⟨hdom, hwit⟩
  by_cases hX : Nonempty X
  · obtain ⟨β, hβ, he⟩ := hwit hX
    have hm : Measurable (fun r : ℝ => w.toHom (β r)) := w.map_mem hβ
    let D : Set ℝ := {r | α.toHom r ≠ ⊥}
    have heq : integrand α w = D.indicator (fun r => w.toHom (β r)) := by
      funext r
      by_cases hr : α.toHom r = ⊥
      · simp [D, integrand, hr]
      · have hmem : r ∈ D := hr
        rw [Set.indicator_of_mem hmem]
        unfold integrand
        rw [he r hr] <;> rfl
    rw [heq]
    exact hm.indicator hdom
  · have heq : integrand α w = fun _ => 0 := by
      funext r
      have hr : α.toHom r = ⊥ := by
        by_contra h
        exact hX ⟨(α.toHom r).unbot h⟩
      simp [integrand, hr]
    rw [heq]
    exact measurable_const

/-- Expectation against Lebesgue randomization. The mass may be zero, finite,
or infinite. This is a scalar pairing, not yet the full expectation morphism. -/
def expect {X : Type*} [OmegaCompletePartialOrder X] {oX : OmegaQBS X}
    (α : OmegaQBSHom seed (OrderedPartiality.liftOrdered oX))
    (w : OmegaQBSHom oX scalar) : ℝ≥0∞ :=
  ∫⁻ r : ℝ, integrand α w r

end RandomizedExpectation
end CGB.GenerativeCausalDomain
