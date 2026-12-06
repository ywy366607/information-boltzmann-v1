import CGBAxioms.GenerativeCausalDomain.V3_StatisticalClosure

/-! Candidate: Dirac randomization, its genuine higher-order admissibility,
and the normalized statistical subobject. Unit and pushforward are constructed
from the existing carrier; the unrestricted statistical bind remains open. -/
noncomputable section
open scoped Classical
open MeasureTheory OmegaCompletePartialOrder
open scoped ENNReal
namespace CGB.GenerativeCausalDomain.RandomizedExpectation
open GeneratedOmegaQBS

local instance : OmegaCompletePartialOrder ℝ≥0∞ := scalarCPO
local instance (X : Type*) [OmegaCompletePartialOrder X] :
    OmegaCompletePartialOrder (WithBot X) := OrderedPartiality.orderedWithBotCPO X
local instance {A : Type*} [OmegaCompletePartialOrder A] (s : Set (ℝ → A)) :
    OmegaCompletePartialOrder (GeneratedOmegaQBS.Carrier s) := GeneratedOmegaQBS.carrierCPO s

private def unitInterval : Set ℝ := Set.Icc 0 1
private theorem unitInterval_measurable : MeasurableSet unitInterval := measurableSet_Icc

/-- A Dirac distribution from Lebesgue randomization with unit-mass domain. -/
def pointRandomization {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) (x : X) :
    OmegaQBSHom seed (OrderedPartiality.liftOrdered oX) where
  toHom := {
    toFun := fun r => if (r : ℝ) ∈ unitInterval then (x : WithBot X) else ⊥
    monotone' := by
      intro a b h
      change a = b at h
      subst b
      exact le_rfl
    map_ωSup' := by
      intro c
      have hc : ∀ n, c n = c 0 := fun n => (c.monotone (Nat.zero_le n)).symm
      have hsup : ωSup c = c 0 := rfl
      let F : DiscreteOrder ℝ → WithBot X :=
        fun r => if (r : ℝ) ∈ unitInterval then (x : WithBot X) else ⊥
      let d : Chain (WithBot X) := ⟨fun n => F (c n), by
        intro i j _
        change F (c i) ≤ F (c j)
        rw [hc i, hc j]⟩
      change F (ωSup c) = ωSup d
      rw [hsup]
      have hd : ∀ n, d n = F (c 0) := fun n => congrArg F (hc n)
      apply le_antisymm
      · calc
          F (c 0) = d 0 := (hd 0).symm
          _ ≤ ωSup d := le_ωSup d 0
      · exact ωSup_le _ _ (fun n => (hd n).le) }
  map_mem := by
    intro a ha
    change @Measurable ℝ ℝ _ _ a at ha
    change MeasurableSet {r : ℝ | (if (a r : ℝ) ∈ unitInterval then (x : WithBot X) else ⊥) ≠ ⊥} ∧ _
    refine ⟨?_, ?_⟩
    · have he : {r : ℝ | (if (a r : ℝ) ∈ unitInterval then (x : WithBot X) else ⊥) ≠ ⊥} = a ⁻¹' unitInterval := by
        ext r
        change ((if (a r : ℝ) ∈ unitInterval then (x : WithBot X) else ⊥) ≠ ⊥) ↔
          (a r : ℝ) ∈ unitInterval
        by_cases hr : (a r : ℝ) ∈ unitInterval <;> simp [hr]
      rw [he]
      exact ha unitInterval_measurable
    · intro _
      refine ⟨fun _ => x, oX.const x, ?_⟩
      intro r hr
      change (if (a r : ℝ) ∈ unitInterval then (x : WithBot X) else ⊥) ≠ ⊥ at hr
      change (if (a r : ℝ) ∈ unitInterval then (x : WithBot X) else ⊥) = (x : WithBot X)
      by_cases h : (a r : ℝ) ∈ unitInterval
      · simp [h]
      · exact False.elim (hr (by simp [h]))

/-- Dirac randomization depends admissibly and continuously on the point,
including nonflat information orders. -/
def pointRandomizationHom {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :
    OmegaQBSHom oX (randomizationSpace oX) where
  toHom := {
    toFun := pointRandomization oX
    monotone' := by
      intro x y h r
      change (if (r : ℝ) ∈ unitInterval then (x : WithBot X) else ⊥) ≤
        (if (r : ℝ) ∈ unitInterval then (y : WithBot X) else ⊥)
      split_ifs <;> simp [h]
    map_ωSup' := by
      intro c
      apply OmegaQBSHom.ext
      intro r
      let d : Chain (WithBot X) := ⟨fun n => (pointRandomization oX (c n)).toHom r, by
        intro i j hij
        change (if (r : ℝ) ∈ unitInterval then (c i : WithBot X) else ⊥) ≤
          (if (r : ℝ) ∈ unitInterval then (c j : WithBot X) else ⊥)
        split_ifs
        · exact WithBot.coe_le_coe.2 (c.monotone hij)
        · exact le_rfl⟩
      change (if (r : ℝ) ∈ unitInterval then ((ωSup c : X) : WithBot X) else ⊥) = ωSup d
      by_cases hr : (r : ℝ) ∈ unitInterval
      · have hd : d = c.map (OrderedPartiality.pureHom oX).toHom.toOrderHom := by
          ext n
          change (if (r : ℝ) ∈ unitInterval then (c n : WithBot X) else ⊥) = (c n : WithBot X)
          rw [if_pos hr]
        rw [if_pos hr, hd]
        exact (OrderedPartiality.pureHom oX).toHom.map_ωSup' c
      · rw [if_neg hr]
        apply le_antisymm bot_le
        apply ωSup_le
        intro n
        change (if (r : ℝ) ∈ unitInterval then (c n : WithBot X) else ⊥) ≤ ⊥
        rw [if_neg hr] }
  map_mem := by
    intro a ha φ b hφ hb
    change @Measurable ℝ ℝ _ _ b at hb
    change MeasurableSet {r : ℝ | (if (b r : ℝ) ∈ unitInterval then (a (φ r) : WithBot X) else ⊥) ≠ ⊥} ∧ _
    refine ⟨?_, ?_⟩
    · have he : {r : ℝ | (if (b r : ℝ) ∈ unitInterval then (a (φ r) : WithBot X) else ⊥) ≠ ⊥} = b ⁻¹' unitInterval := by
        ext r
        change ((if (b r : ℝ) ∈ unitInterval then (a (φ r) : WithBot X) else ⊥) ≠ ⊥) ↔
          (b r : ℝ) ∈ unitInterval
        by_cases hr : (b r : ℝ) ∈ unitInterval <;> simp [hr]
      rw [he]
      exact hb unitInterval_measurable
    · intro _
      refine ⟨a ∘ φ, oX.reparam ha hφ, ?_⟩
      intro r hr
      change (if (b r : ℝ) ∈ unitInterval then (a (φ r) : WithBot X) else ⊥) ≠ ⊥ at hr
      change (if (b r : ℝ) ∈ unitInterval then (a (φ r) : WithBot X) else ⊥) = (a (φ r) : WithBot X)
      by_cases h : (b r : ℝ) ∈ unitInterval
      · simp [h, Function.comp_def]
      · exact False.elim (hr (by simp [h]))

theorem expect_point {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) (x : X)
    (w : OmegaQBSHom oX scalar) : expect (pointRandomization oX x) w = w.toHom x := by
  have he : integrand (pointRandomization oX x) w = unitInterval.indicator (fun _ => w.toHom x) := by
    funext r
    change WithBot.recBotCoe (C := fun _ => ℝ≥0∞) 0 (fun y => w.toHom y)
      (if r ∈ unitInterval then (x : WithBot X) else ⊥) = _
    by_cases hr : r ∈ unitInterval <;> simp [hr]
  unfold expect
  change (∫⁻ r : ℝ, integrand (pointRandomization oX x) w r) = w.toHom x
  simp_rw [he]
  rw [lintegral_indicator_const unitInterval_measurable]
  have hm : volume unitInterval = 1 := by
    simp [unitInterval, Real.volume_Icc]
  rw [hm, mul_one]

/-- Actual unit in the generated statistical carrier. -/
def statisticalUnit {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :
    OmegaQBSHom oX (statisticalSpace oX) :=
  (randomizationToStatistical oX).comp (pointRandomizationHom oX)

theorem statisticalUnit_agrees {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :
    (statisticalInclusion oX).comp (statisticalUnit oX) = ExpectationCarrier.unit oX scalar := by
  apply OmegaQBSHom.ext
  intro x
  apply OmegaQBSHom.ext
  intro w
  exact expect_point oX x w

/-- Normalized carrier P, with the order inherited from statisticalSpace. -/
abbrev NormalizedCarrier {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :=
  {p : StatisticalCarrier oX // (massHom oX).toHom p.val = 1}

@[reducible] def normalizedCPO {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :
    OmegaCompletePartialOrder (NormalizedCarrier oX) :=
  OmegaCompletePartialOrder.subtype (fun p : StatisticalCarrier oX => (massHom oX).toHom p.val = 1)
    (fun c hc => mass_one_closed oX c (fun n => hc (c n) ⟨n, rfl⟩))

local instance {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :
    OmegaCompletePartialOrder (NormalizedCarrier oX) := normalizedCPO oX

/-- The induced normalized ωQBS (not yet proved a probability monad). -/
def normalizedSpace {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :
    OmegaQBS (NormalizedCarrier oX) where
  M := {a | (fun r => (a r).val) ∈ (statisticalSpace oX).M}
  reparam ha hφ := (statisticalSpace oX).reparam ha hφ
  const p := (statisticalSpace oX).const p.val
  glue hP ha := (statisticalSpace oX).glue hP ha
  ωSup_closed c hm hc := by
    change (fun r => ωSup (⟨fun n => (c n r).val, fun i j h => hm r h⟩ : Chain (StatisticalCarrier oX))) ∈ (statisticalSpace oX).M
    exact (statisticalSpace oX).ωSup_closed (fun n r => (c n r).val) (fun r i j h => hm r h) hc

def normalizedInclusion {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :
    OmegaQBSHom (normalizedSpace oX) (statisticalSpace oX) where
  toHom := ⟨OrderHom.Subtype.val _, fun _ => rfl⟩
  map_mem h := h

theorem statisticalUnit_mass_one {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) (x : X) :
    (massHom oX).toHom ((statisticalUnit oX).toHom x).val = 1 := by
  change expect (pointRandomization oX x) (oneTest oX) = 1
  rw [expect_point]
  rfl

def normalizedUnit {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :
    OmegaQBSHom oX (normalizedSpace oX) where
  toHom := {
    toFun := fun x => ⟨(statisticalUnit oX).toHom x, statisticalUnit_mass_one oX x⟩
    monotone' := fun _ _ h => (statisticalUnit oX).toHom.monotone h
    map_ωSup' := by
      intro c
      apply Subtype.ext
      exact (statisticalUnit oX).toHom.map_ωSup' c }
  map_mem h := (statisticalUnit oX).map_mem h

theorem normalizedUnit_agrees {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :
    (normalizedInclusion oX).comp (normalizedUnit oX) = statisticalUnit oX := by
  apply OmegaQBSHom.ext
  intro x
  rfl

end CGB.GenerativeCausalDomain.RandomizedExpectation
