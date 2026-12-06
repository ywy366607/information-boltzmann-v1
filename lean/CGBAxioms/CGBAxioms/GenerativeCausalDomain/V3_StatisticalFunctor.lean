import CGBAxioms.GenerativeCausalDomain.V3_StatisticalUnit

/-! Candidate: functoriality of the generated statistical object and its
normalized slice, and preservation of EP pairs. The probabilistic bind is
still open; the mass equation below separates its normalization obligation
from its statistical-closure obligation. -/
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
local instance {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :
    OmegaCompletePartialOrder (NormalizedCarrier oX) := normalizedCPO oX

abbrev testMap {X Y : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    {oX : OmegaQBS X} {oY : OmegaQBS Y} (f : OmegaQBSHom oX oY) :
    OmegaQBSHom (Tests oY) (Tests oX) :=
  OmegaSemanticEP.sandwich f (OmegaQBSHom.id scalar)

def jMap {X Y : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    {oX : OmegaQBS X} {oY : OmegaQBS Y} (f : OmegaQBSHom oX oY) :
    OmegaQBSHom (J oX) (J oY) :=
  OmegaSemanticEP.sandwich (testMap f) (OmegaQBSHom.id scalar)

def rMap {X Y : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    {oX : OmegaQBS X} {oY : OmegaQBS Y} (f : OmegaQBSHom oX oY) :
    OmegaQBSHom (randomizationSpace oX) (randomizationSpace oY) :=
  OmegaSemanticEP.sandwich (OmegaQBSHom.id seed) (OrderedPartiality.mapHom f)

/-- E commutes with actual pushforward of partial randomizations, without
renormalizing the undefined part. -/
theorem expectation_natural {X Y : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    {oX : OmegaQBS X} {oY : OmegaQBS Y} (f : OmegaQBSHom oX oY) :
    (expectationHom oY).comp (rMap f) = (jMap f).comp (expectationHom oX) := by
  apply OmegaQBSHom.ext
  intro a
  apply OmegaQBSHom.ext
  intro w
  change expect ((rMap f).toHom a) w = expect a ((testMap f).toHom w)
  unfold expect
  apply lintegral_congr_ae
  refine Filter.Eventually.of_forall (fun r => ?_)
  change integrand ((rMap f).toHom a) w r = integrand a ((testMap f).toHom w) r
  have hR : ((rMap f).toHom a).toHom r = (OrderedPartiality.mapHom f).toHom (a.toHom r) := rfl
  cases hr : a.toHom r with
  | bot => simp [integrand, hR, hr]
  | coe x =>
    simp only [integrand, hR, hr, OrderedPartiality.mapHom_coe]
    rfl

/-- Pushing forward a seed random family stays in the seed families. -/
theorem map_statisticalSeed {X Y : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    {oX : OmegaQBS X} {oY : OmegaQBS Y} (f : OmegaQBSHom oX oY)
    {a : ℝ → OmegaQBSHom (Tests oX) scalar} (ha : a ∈ statisticalSeeds oX) :
    (jMap f).toHom ∘ a ∈ statisticalSeeds oY := by
  obtain ⟨b, hb, rfl⟩ := ha
  refine ⟨(rMap f).toHom ∘ b, (rMap f).map_mem hb, ?_⟩
  funext r
  have h := congrArg (fun k : OmegaQBSHom (randomizationSpace oX) (J oY) => k.toHom (b r))
    (expectation_natural f)
  exact h.symm

/-- Restrict the continuation pushforward to the *generated* statistical
carrier by the closure-induction theorem, not by assuming a new functor. -/
theorem map_statisticalGenerated {X Y : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    {oX : OmegaQBS X} {oY : OmegaQBS Y} (f : OmegaQBSHom oX oY)
    {a : ℝ → OmegaQBSHom (Tests oX) scalar} (ha : a ∈ generated (statisticalSeeds oX)) :
    (jMap f).toHom ∘ a ∈ generated (statisticalSeeds oY) :=
  map_generated (jMap f) (fun _ hb => seed_mem (map_statisticalSeed f hb)) ha

def statisticalMap {X Y : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    {oX : OmegaQBS X} {oY : OmegaQBS Y} (f : OmegaQBSHom oX oY) :
    OmegaQBSHom (statisticalSpace oX) (statisticalSpace oY) where
  toHom := {
    toFun := fun p => ⟨(jMap f).toHom p.val, map_statisticalGenerated f p.property⟩
    monotone' := fun _ _ h => (jMap f).toHom.monotone h
    map_ωSup' := by
      intro c
      apply Subtype.ext
      exact (jMap f).toHom.map_ωSup' (c.map (OrderHom.Subtype.val _)) }
  map_mem h := map_statisticalGenerated f h

theorem statisticalMap_id {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :
    statisticalMap (OmegaQBSHom.id oX) = OmegaQBSHom.id (statisticalSpace oX) := by
  apply OmegaQBSHom.ext
  intro p
  apply Subtype.ext
  apply OmegaQBSHom.ext
  intro w
  change p.val.toHom ((testMap (OmegaQBSHom.id oX)).toHom w) = p.val.toHom w
  apply congrArg (fun v => p.val.toHom v)
  apply OmegaQBSHom.ext
  intro x
  rfl

theorem statisticalMap_comp {X Y Z : Type*} [OmegaCompletePartialOrder X]
    [OmegaCompletePartialOrder Y] [OmegaCompletePartialOrder Z] {oX : OmegaQBS X}
    {oY : OmegaQBS Y} {oZ : OmegaQBS Z} (g : OmegaQBSHom oY oZ) (f : OmegaQBSHom oX oY) :
    statisticalMap (g.comp f) = (statisticalMap g).comp (statisticalMap f) := by
  apply OmegaQBSHom.ext
  intro p
  apply Subtype.ext
  apply OmegaQBSHom.ext
  intro w
  change p.val.toHom ((testMap (g.comp f)).toHom w) =
    p.val.toHom ((testMap f).toHom ((testMap g).toHom w))
  apply congrArg (fun v => p.val.toHom v)
  apply OmegaQBSHom.ext
  intro x
  rfl

theorem jMap_preserves_mass {X Y : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    {oX : OmegaQBS X} {oY : OmegaQBS Y} (f : OmegaQBSHom oX oY)
    (p : OmegaQBSHom (Tests oX) scalar) :
    (massHom oY).toHom ((jMap f).toHom p) = (massHom oX).toHom p := by
  change p.toHom ((testMap f).toHom (oneTest oY)) = p.toHom (oneTest oX)
  apply congrArg (fun v => p.toHom v)
  apply OmegaQBSHom.ext
  intro x
  rfl

def normalizedMap {X Y : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    {oX : OmegaQBS X} {oY : OmegaQBS Y} (f : OmegaQBSHom oX oY) :
    OmegaQBSHom (normalizedSpace oX) (normalizedSpace oY) where
  toHom := {
    toFun := fun p => ⟨(statisticalMap f).toHom p.val,
      (jMap_preserves_mass f p.val.val).trans p.property⟩
    monotone' := fun _ _ h => (statisticalMap f).toHom.monotone h
    map_ωSup' := by
      intro c
      apply Subtype.ext
      exact (statisticalMap f).toHom.map_ωSup' (c.map (OrderHom.Subtype.val _)) }
  map_mem h := (statisticalMap f).map_mem h

theorem normalizedMap_id {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :
    normalizedMap (OmegaQBSHom.id oX) = OmegaQBSHom.id (normalizedSpace oX) := by
  apply OmegaQBSHom.ext
  intro p
  apply Subtype.ext
  change (statisticalMap (OmegaQBSHom.id oX)).toHom p.val = p.val
  rw [statisticalMap_id]
  rfl

theorem normalizedMap_comp {X Y Z : Type*} [OmegaCompletePartialOrder X]
    [OmegaCompletePartialOrder Y] [OmegaCompletePartialOrder Z] {oX : OmegaQBS X}
    {oY : OmegaQBS Y} {oZ : OmegaQBS Z} (g : OmegaQBSHom oY oZ) (f : OmegaQBSHom oX oY) :
    normalizedMap (g.comp f) = (normalizedMap g).comp (normalizedMap f) := by
  apply OmegaQBSHom.ext
  intro p
  apply Subtype.ext
  change (statisticalMap (g.comp f)).toHom p.val =
    ((statisticalMap g).comp (statisticalMap f)).toHom p.val
  rw [statisticalMap_comp]

/-- This is the mixed-variance recursive-domain bridge for statistical
objects: functoriality and local monotonicity imply EP preservation. -/
theorem statisticalMap_mono {X Y : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    {oX : OmegaQBS X} {oY : OmegaQBS Y} {f g : OmegaQBSHom oX oY} (h : f ≤ g) :
    statisticalMap f ≤ statisticalMap g := by
  intro p w
  change p.val.toHom ((testMap f).toHom w) ≤ p.val.toHom ((testMap g).toHom w)
  apply p.val.toHom.monotone
  intro x
  exact w.toHom.monotone (h x)

/-- Local omega-continuity in the map argument, derived from continuity of
both the test and the expectation. Needed in the recursive type construction. -/
theorem statisticalMap_ωSup {X Y : Type*} [OmegaCompletePartialOrder X]
    [OmegaCompletePartialOrder Y] {oX : OmegaQBS X} {oY : OmegaQBS Y}
    (c : Chain (OmegaQBSHom oX oY)) :
    statisticalMap (ωSup c) = ωSup (c.map ⟨statisticalMap, fun _ _ h => statisticalMap_mono h⟩) := by
  apply OmegaQBSHom.ext
  intro p
  apply Subtype.ext
  apply OmegaQBSHom.ext
  intro w
  let t : Chain (OmegaQBSHom oX scalar) := ⟨fun n => (testMap (c n)).toHom w,
    fun i j hij x => w.toHom.monotone (c.monotone hij x)⟩
  have ht : (testMap (ωSup c)).toHom w = ωSup t := by
    apply OmegaQBSHom.ext
    intro x
    let d : Chain Y := ⟨fun n => (c n).toHom x, fun i j hij => c.monotone hij x⟩
    change w.toHom.toFun (ωSup d) = ωSup (d.map w.toHom.toOrderHom)
    exact w.toHom.map_ωSup' d
  change p.val.toHom ((testMap (ωSup c)).toHom w) = ωSup (t.map p.val.toHom.toOrderHom)
  rw [ht]
  exact p.val.toHom.map_ωSup' t

def statisticalEP {X Y : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    {oX : OmegaQBS X} {oY : OmegaQBS Y} (E : OmegaSemanticEP oX oY) :
    OmegaSemanticEP (statisticalSpace oX) (statisticalSpace oY) where
  e := statisticalMap E.e
  p := statisticalMap E.p
  retract x := by
    have h : E.p.comp E.e = OmegaQBSHom.id oX := OmegaQBSHom.ext E.retract
    change ((statisticalMap E.p).comp (statisticalMap E.e)).toHom x = x
    rw [← statisticalMap_comp, h, statisticalMap_id]
    rfl
  deflate y := by
    have h : E.e.comp E.p ≤ OmegaQBSHom.id oY := E.deflate
    have hm := statisticalMap_mono h
    rw [statisticalMap_comp, statisticalMap_id] at hm
    exact hm y

/-- Exact mass equation for arbitrary continuation bind. If a statistical
bind has been shown to stay in T, this equation gives normalization for free.
No randomizable-closure assumption is hidden in this theorem. -/
theorem extend_mass_one {X Y : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    {oX : OmegaQBS X} {oY : OmegaQBS Y}
    (p : OmegaQBSHom (Tests oX) scalar) (k : OmegaQBSHom oX (J oY))
    (hp : (massHom oX).toHom p = 1)
    (hk : ∀ x, (massHom oY).toHom (k.toHom x) = 1) :
    (massHom oY).toHom ((ExpectationCarrier.extend k).toHom p) = 1 := by
  change p.toHom ((ExpectationCarrier.testPull k).toHom (oneTest oY)) = 1
  have h : (ExpectationCarrier.testPull k).toHom (oneTest oY) = oneTest oX := by
    apply OmegaQBSHom.ext
    intro x
    exact hk x
  rw [h]
  exact hp

end CGB.GenerativeCausalDomain.RandomizedExpectation
