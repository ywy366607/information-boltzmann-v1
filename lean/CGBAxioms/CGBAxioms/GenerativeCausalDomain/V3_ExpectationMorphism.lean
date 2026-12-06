import CGBAxioms.GenerativeCausalDomain.V2_RandomizedExpectation
import Mathlib.MeasureTheory.Measure.Prod
import Mathlib.MeasureTheory.Integral.Lebesgue.Add
import Mathlib.MeasureTheory.Constructions.Polish.Basic
import Mathlib.Analysis.Real.Cardinality

/-! Candidate V3: upgrade the verified scalar pairing to an actual ωQBS
morphism. Both orders of variation (randomization and test) and *joint*
measurability are treated. No probability powerdomain is assumed here. -/
noncomputable section
open scoped Classical
open MeasureTheory OmegaCompletePartialOrder
open scoped ENNReal
namespace CGB.GenerativeCausalDomain.RandomizedExpectation

local instance : OmegaCompletePartialOrder ℝ≥0∞ := scalarCPO
local instance (X : Type*) [OmegaCompletePartialOrder X] :
    OmegaCompletePartialOrder (WithBot X) := OrderedPartiality.orderedWithBotCPO X

abbrev Tests {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :=
  ExpectationCarrier.testSpace oX scalar
abbrev J {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :=
  ExpectationCarrier.J oX scalar

/-- Forget the extra failure marker in weights by giving failure zero weight.
This is a left adjoint to the ordinary inclusion into the lifted weights. -/
def collapseWeight (z : WithBot ℝ≥0∞) : ℝ≥0∞ := WithBot.recBotCoe 0 id z

theorem collapseWeight_le_iff (z : WithBot ℝ≥0∞) (a : ℝ≥0∞) :
    collapseWeight z ≤ a ↔ z ≤ (a : WithBot ℝ≥0∞) := by
  cases z with
  | bot => simp [collapseWeight]
  | coe z => simp [collapseWeight]

private theorem collapseWeight_mono : Monotone collapseWeight := by
  intro x y h
  apply (collapseWeight_le_iff x (collapseWeight y)).2
  exact h.trans ((collapseWeight_le_iff y (collapseWeight y)).1 le_rfl)

def collapseWeightHom : OmegaQBSHom (OrderedPartiality.liftOrdered scalar) scalar where
  toHom := {
    toFun := collapseWeight
    monotone' := collapseWeight_mono
    map_ωSup' := by
      intro c
      let d := c.map (⟨collapseWeight, collapseWeight_mono⟩ : WithBot ℝ≥0∞ →o ℝ≥0∞)
      change collapseWeight (ωSup c) = ωSup d
      apply le_antisymm
      · apply (collapseWeight_le_iff _ _).2
        apply ωSup_le
        intro n
        exact (collapseWeight_le_iff _ _).1 (le_ωSup d n)
      · apply ωSup_le
        intro n
        exact collapseWeight_mono (le_ωSup c n) }
  map_mem := by
    classical
    intro α hα
    change MeasurableSet {r : ℝ | α r ≠ ⊥} ∧
      (Nonempty ℝ≥0∞ → ∃ β ∈ scalar.M, ∀ r : ℝ, α r ≠ ⊥ → α r = (β r : WithBot ℝ≥0∞)) at hα
    obtain ⟨β, hβ, he⟩ := hα.2 ⟨0⟩
    let D : Set ℝ := {r | α r ≠ ⊥}
    have heq : collapseWeight ∘ α = D.indicator β := by
      funext r
      by_cases hr : α r = ⊥
      · simp [D, Function.comp_def, collapseWeight, hr]
      · have hm : r ∈ D := hr
        rw [Set.indicator_of_mem hm]
        simp [Function.comp_def, he r hr, collapseWeight]
    change Measurable (collapseWeight ∘ α)
    rw [heq]
    exact (show Measurable β from hβ).indicator hα.1

/-- Strict extension is a genuine morphism on the nonflat lift. -/
def strictWeight {X : Type*} [OmegaCompletePartialOrder X] {oX : OmegaQBS X}
    (w : OmegaQBSHom oX scalar) : OmegaQBSHom (OrderedPartiality.liftOrdered oX) scalar :=
  collapseWeightHom.comp (OrderedPartiality.mapHom w)

theorem integrand_strict {X : Type*} [OmegaCompletePartialOrder X] {oX : OmegaQBS X}
    (a : OmegaQBSHom seed (OrderedPartiality.liftOrdered oX))
    (w : OmegaQBSHom oX scalar) (r : ℝ) :
    integrand a w r = (strictWeight w).toHom (a.toHom r) := by
  cases h : a.toHom r with
  | bot => simp [integrand, h, strictWeight, OmegaQBSHom.comp, collapseWeightHom, collapseWeight]
  | coe x => simp [integrand, h, strictWeight, OmegaQBSHom.comp, collapseWeightHom, collapseWeight]

/-- Borel coding is used only for admissibility, NOT as a measure-preserving
splitting of Lebesgue seeds. These are different requirements. -/
def realPairCode : ℝ ≃ᵐ (ℝ × ℝ) := by
  have hR : ¬ Countable ℝ := by
    exact not_countable (α := ℝ)
  have hPair : ¬ Countable (ℝ × ℝ) := by
    intro h
    letI : Countable (ℝ × ℝ) := h
    apply hR
    have hinj : Function.Injective (fun r : ℝ => (r, (0 : ℝ))) := fun _ _ h => congrArg Prod.fst h
    exact hinj.countable
  exact PolishSpace.measurableEquivOfNotCountable hR hPair

/-- Joint measurability of the integrand for simultaneous random families.
Unlike separate measurability this suffices for parameterized integration. -/
theorem family_integrand_measurable {X : Type*} [OmegaCompletePartialOrder X]
    {oX : OmegaQBS X}
    {a : ℝ → OmegaQBSHom seed (OrderedPartiality.liftOrdered oX)}
    {w : ℝ → OmegaQBSHom oX scalar}
    (ha : a ∈ (randomizationSpace oX).M) (hw : w ∈ (Tests oX).M) :
    Measurable (fun p : ℝ × ℝ => integrand (a p.1) (w p.1) p.2) := by
  classical
  let e := realPairCode
  let b : ℝ → WithBot X := fun z => (a (e z).1).toHom (e z).2
  have he1 : Measurable (fun z : ℝ => (e z).1) := measurable_fst.comp e.measurable
  have he2 : Measurable (fun z : ℝ => (e z).2) := measurable_snd.comp e.measurable
  have hb : b ∈ (OrderedPartiality.liftOrdered oX).M := ha _ _ he1 he2
  change MeasurableSet {z : ℝ | b z ≠ ⊥} ∧
    (Nonempty X → ∃ β ∈ oX.M, ∀ z : ℝ, b z ≠ ⊥ → b z = (β z : WithBot X)) at hb
  have hcode : Measurable (fun z : ℝ => integrand (a (e z).1) (w (e z).1) (e z).2) := by
    by_cases hX : Nonempty X
    · obtain ⟨β, hβ, he⟩ := hb.2 hX
      have hm : Measurable (fun z : ℝ => (w (e z).1).toHom (β z)) := hw _ _ he1 hβ
      let D : Set ℝ := {z | b z ≠ ⊥}
      have heq : (fun z : ℝ => integrand (a (e z).1) (w (e z).1) (e z).2) =
          D.indicator (fun z => (w (e z).1).toHom (β z)) := by
        funext z
        change WithBot.recBotCoe (C := fun _ => ℝ≥0∞) 0 (fun x => (w (e z).1).toHom x) (b z) = _
        by_cases hz : b z = ⊥
        · simp [D, hz]
        · rw [Set.indicator_of_mem (show z ∈ D from hz), he z hz]
          rfl
      rw [heq]
      exact hm.indicator hb.1
    · have heq : (fun z : ℝ => integrand (a (e z).1) (w (e z).1) (e z).2) = fun _ => 0 := by
        funext z
        have hz : b z = ⊥ := by
          by_contra h
          exact hX ⟨(b z).unbot h⟩
        change WithBot.recBotCoe (C := fun _ => ℝ≥0∞) 0 (fun x => (w (e z).1).toHom x) (b z) = 0
        rw [hz]
        rfl
      rw [heq]
      exact measurable_const
  have hh := hcode.comp e.symm.measurable
  simpa [Function.comp_def] using hh

theorem family_expect_measurable {X : Type*} [OmegaCompletePartialOrder X]
    {oX : OmegaQBS X}
    {a : ℝ → OmegaQBSHom seed (OrderedPartiality.liftOrdered oX)}
    {w : ℝ → OmegaQBSHom oX scalar}
    (ha : a ∈ (randomizationSpace oX).M) (hw : w ∈ (Tests oX).M) :
    Measurable (fun s => expect (a s) (w s)) := by
  exact (family_integrand_measurable ha hw).lintegral_prod_right' (ν := volume)

private theorem integrand_mono_test {X : Type*} [OmegaCompletePartialOrder X]
    {oX : OmegaQBS X} (a : OmegaQBSHom seed (OrderedPartiality.liftOrdered oX))
    {w v : OmegaQBSHom oX scalar} (h : w ≤ v) (r : ℝ) :
    integrand a w r ≤ integrand a v r := by
  cases hr : a.toHom r with
  | bot => simp [integrand, hr]
  | coe x => simpa [integrand, hr] using h x

private theorem integrand_mono_randomization {X : Type*} [OmegaCompletePartialOrder X]
    {oX : OmegaQBS X} {a b : OmegaQBSHom seed (OrderedPartiality.liftOrdered oX)}
    (h : a ≤ b) (w : OmegaQBSHom oX scalar) (r : ℝ) :
    integrand a w r ≤ integrand b w r := by
  rw [integrand_strict, integrand_strict]
  exact (strictWeight w).toHom.monotone (h r)

/-- A single expectation is an internal continuous admissible functional. -/
def expectOperator {X : Type*} [OmegaCompletePartialOrder X] {oX : OmegaQBS X}
    (a : OmegaQBSHom seed (OrderedPartiality.liftOrdered oX)) :
    OmegaQBSHom (Tests oX) scalar where
  toHom := {
    toFun := expect a
    monotone' := fun _ _ h => lintegral_mono (integrand_mono_test a h)
    map_ωSup' := by
      intro c
      change (∫⁻ r : ℝ, integrand a (ωSup c) r) = ⨆ n : ℕ, ∫⁻ r : ℝ, integrand a (c n) r
      have heq : ∀ r : ℝ, integrand a (ωSup c) r = ⨆ n : ℕ, integrand a (c n) r := by
        intro r
        cases hr : a.toHom r with
        | bot => simp [integrand, hr]
        | coe x =>
          simp only [integrand, hr]
          rfl
      simp_rw [heq]
      exact lintegral_iSup (fun n => integrand_measurable a (c n))
        (fun i j hij r => integrand_mono_test a (c.monotone hij) r) }
  map_mem := by
    intro w hw
    exact family_expect_measurable ((randomizationSpace oX).const a) hw

/-- The sought E : R X → J X. The outer continuity is a second use of
monotone convergence, this time along a chain of partial randomizations. -/
def expectationHom {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :
    OmegaQBSHom (randomizationSpace oX) (J oX) where
  toHom := {
    toFun := expectOperator
    monotone' := fun _ _ h w => lintegral_mono (integrand_mono_randomization h w)
    map_ωSup' := by
      intro c
      apply OmegaQBSHom.ext
      intro w
      change (∫⁻ r : ℝ, integrand (ωSup c) w r) = ⨆ n : ℕ, ∫⁻ r : ℝ, integrand (c n) w r
      have heq : ∀ r : ℝ, integrand (ωSup c) w r = ⨆ n : ℕ, integrand (c n) w r := by
        intro r
        simp_rw [integrand_strict]
        let d : Chain (WithBot X) := ⟨fun n => (c n).toHom r, fun _ _ h => c.monotone h r⟩
        change (strictWeight w).toHom.toFun (ωSup d) = ωSup (d.map (strictWeight w).toHom.toOrderHom)
        exact (strictWeight w).toHom.map_ωSup' d
      simp_rw [heq]
      exact lintegral_iSup (fun n => integrand_measurable (c n) w)
        (fun i j hij r => integrand_mono_randomization (c.monotone hij) w r) }
  map_mem := by
    intro a ha φ w hφ hw
    exact family_expect_measurable ((randomizationSpace oX).reparam ha hφ) hw

theorem expectationHom_eval {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X)
    (a : OmegaQBSHom seed (OrderedPartiality.liftOrdered oX)) (w : OmegaQBSHom oX scalar) :
    ((expectationHom oX).toHom a).toHom w = expect a w := rfl

end CGB.GenerativeCausalDomain.RandomizedExpectation
