import CGBAxioms.GenerativeCausalDomain.V3_ExpectationMorphism

/-! Candidate V3. The generated ωQBS subobject is constructed from families
of random elements, not merely from a set of points of J. This is the
closed-image step in the statistical powerdomain construction. It does NOT
by itself establish that J's Kleisli bind restricts to this subobject.
The normalized slice is constructed as an object, not claimed a monad. -/
noncomputable section
open scoped Classical
open OmegaCompletePartialOrder
open scoped ENNReal
namespace CGB.GenerativeCausalDomain

namespace GeneratedOmegaQBS

variable {A : Type*} [OmegaCompletePartialOrder A]

/-- A family of random curves closed under the actual ωQBS operations. Constants
are induced from members by reparameterization with a constant real map. -/
structure ClosedFamily (S : Set (ℝ → A)) : Prop where
  reparam : ∀ {a : ℝ → A} {φ : ℝ → ℝ}, a ∈ S → Measurable φ → (a ∘ φ) ∈ S
  glue : ∀ {P : ℝ → ℕ} {a : ℕ → ℝ → A}, Measurable P →
    (∀ n, a n ∈ S) → (fun r => a (P r) r) ∈ S
  sup : ∀ (c : ℕ → ℝ → A) (hm : ∀ r, Monotone (fun n => c n r)),
    (∀ n, c n ∈ S) → (fun r => ωSup ⟨fun n => c n r, hm r⟩) ∈ S

/-- Intersection of all closed families containing the seeds. This uses no
axiom about the existence or closure of a probability monad. -/
def generated (seed : Set (ℝ → A)) : Set (ℝ → A) :=
  {a | ∀ S : Set (ℝ → A), ClosedFamily S → seed ⊆ S → a ∈ S}

theorem seed_mem {seed : Set (ℝ → A)} {a : ℝ → A} (h : a ∈ seed) : a ∈ generated seed :=
  fun _ _ hs => hs h

theorem closed (seed : Set (ℝ → A)) : ClosedFamily (generated seed) where
  reparam ha hφ S hS hs := hS.reparam (ha S hS hs) hφ
  glue hP ha S hS hs := hS.glue hP (fun n => ha n S hS hs)
  sup c hm hc S hS hs := hS.sup c hm (fun n => hc n S hS hs)

theorem minimal {seed S : Set (ℝ → A)} (hS : ClosedFamily S) (hs : seed ⊆ S) :
    generated seed ⊆ S := fun _ ha => ha S hS hs

/-- Points are recovered from constant random elements. -/
def points (seed : Set (ℝ → A)) : Set A :=
  {x | (fun _ : ℝ => x) ∈ generated seed}

theorem point_mem {seed : Set (ℝ → A)} {a : ℝ → A} (ha : a ∈ generated seed) (r : ℝ) :
    a r ∈ points seed := (closed seed).reparam ha (show Measurable (fun _ : ℝ => r) from measurable_const)

theorem points_closed (seed : Set (ℝ → A)) (c : Chain A)
    (hc : ∀ x ∈ c, x ∈ points seed) : ωSup c ∈ points seed := by
  exact (closed seed).sup (fun n _ => c n) (fun _ => c.monotone)
    (fun n => hc (c n) ⟨n, rfl⟩)

abbrev Carrier (seed : Set (ℝ → A)) := {x : A // x ∈ points seed}

/-- Inherited order; no discrete-order flattening. -/
@[reducible] def carrierCPO (seed : Set (ℝ → A)) : OmegaCompletePartialOrder (Carrier seed) :=
  OmegaCompletePartialOrder.subtype (fun x => x ∈ points seed) (points_closed seed)

local instance (seed : Set (ℝ → A)) : OmegaCompletePartialOrder (Carrier seed) := carrierCPO seed

/-- Actual ωQBS on the generated carrier. Random elements are the generated
families, not all arbitrary ambient families with values in the carrier. -/
def space (seed : Set (ℝ → A)) : OmegaQBS (Carrier seed) where
  M := {a | (fun r => (a r).val) ∈ generated seed}
  reparam ha hφ := (closed seed).reparam ha hφ
  const x := x.property
  glue hP ha := (closed seed).glue hP ha
  ωSup_closed c hm hc := by
    change (fun r => ωSup (⟨fun n => (c n r).val, fun i j h => hm r h⟩ : Chain A)) ∈ generated seed
    exact (closed seed).sup (fun n r => (c n r).val) (fun r i j h => hm r h) hc

theorem ambient_closed (oA : OmegaQBS A) : ClosedFamily oA.M where
  reparam := oA.reparam
  glue := oA.glue
  sup := oA.ωSup_closed

/-- Inclusion preserves both the original order and the random elements. -/
def includeHom (oA : OmegaQBS A) (seed : Set (ℝ → A)) (hs : seed ⊆ oA.M) :
    OmegaQBSHom (space seed) oA where
  toHom := ⟨OrderHom.Subtype.val _, fun _ => rfl⟩
  map_mem h := minimal (ambient_closed oA) hs h

/-- Generated image of an arbitrary morphism; this defines the construction
on the original common ωQBS semantics, without a second probability type. -/
def imageSeed {B : Type*} [OmegaCompletePartialOrder B] {oB : OmegaQBS B}
    {oA : OmegaQBS A} (f : OmegaQBSHom oB oA) : Set (ℝ → A) :=
  {a | ∃ b ∈ oB.M, a = f.toHom ∘ b}

theorem imageSeed_admissible {B : Type*} [OmegaCompletePartialOrder B] {oB : OmegaQBS B}
    {oA : OmegaQBS A} (f : OmegaQBSHom oB oA) : imageSeed f ⊆ oA.M := by
  rintro a ⟨b, hb, rfl⟩
  exact f.map_mem hb

/-- The first arrow of the closed-image factorization. -/
def factorHom {B : Type*} [OmegaCompletePartialOrder B] {oB : OmegaQBS B}
    {oA : OmegaQBS A} (f : OmegaQBSHom oB oA) : OmegaQBSHom oB (space (imageSeed f)) where
  toHom := {
    toFun := fun b => ⟨f.toHom b, seed_mem ⟨fun _ => b, oB.const b, rfl⟩⟩
    monotone' := fun _ _ h => f.toHom.monotone h
    map_ωSup' := by
      intro c
      apply Subtype.ext
      exact f.toHom.map_ωSup' c }
  map_mem {a} ha := seed_mem ⟨a, ha, rfl⟩

theorem factorization {B : Type*} [OmegaCompletePartialOrder B] {oB : OmegaQBS B}
    {oA : OmegaQBS A} (f : OmegaQBSHom oB oA) :
    (includeHom oA (imageSeed f) (imageSeed_admissible f)).comp (factorHom f) = f := by
  apply OmegaQBSHom.ext
  intro b
  rfl

/-- A useful closure-induction lemma: it suffices to show preservation of the
seed families if the ambient function is an ωQBS morphism. -/
theorem map_generated {B : Type*} [OmegaCompletePartialOrder B] {oA : OmegaQBS A}
    {oB : OmegaQBS B} (f : OmegaQBSHom oA oB) {S : Set (ℝ → A)} {T : Set (ℝ → B)}
    (h : ∀ a ∈ S, f.toHom ∘ a ∈ generated T) {a : ℝ → A} (ha : a ∈ generated S) :
    f.toHom ∘ a ∈ generated T := by
  let V : Set (ℝ → A) := {a | f.toHom ∘ a ∈ generated T}
  have hV : ClosedFamily V := {
    reparam := fun ha hφ => (closed T).reparam ha hφ
    glue := fun hP ha => (closed T).glue hP ha
    sup := by
      intro c hm hc
      change (fun r => f.toHom (ωSup (⟨fun n => c n r, hm r⟩ : Chain A))) ∈ generated T
      have heq : (fun r => f.toHom (ωSup (⟨fun n => c n r, hm r⟩ : Chain A))) =
        (fun r => ωSup (⟨fun n => f.toHom (c n r), fun i j hij => f.toHom.monotone (hm r hij)⟩ : Chain B)) := by
        funext r
        exact f.toHom.map_ωSup' (⟨fun n => c n r, hm r⟩ : Chain A)
      rw [heq]
      exact (closed T).sup _ _ hc }
  exact ha V hV h

end GeneratedOmegaQBS

namespace RandomizedExpectation
open GeneratedOmegaQBS
local instance : OmegaCompletePartialOrder ℝ≥0∞ := scalarCPO
local instance (X : Type*) [OmegaCompletePartialOrder X] :
    OmegaCompletePartialOrder (WithBot X) := OrderedPartiality.orderedWithBotCPO X
local instance {A : Type*} [OmegaCompletePartialOrder A] (s : Set (ℝ → A)) :
    OmegaCompletePartialOrder (GeneratedOmegaQBS.Carrier s) := GeneratedOmegaQBS.carrierCPO s

abbrev statisticalSeeds {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :=
  imageSeed (expectationHom oX)

abbrev StatisticalCarrier {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :=
  Carrier (statisticalSeeds oX)

/-- Closed randomizable image T (object construction only). Monad restriction
requires the additional random-family density / bind closure theorem. -/
def statisticalSpace {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :
    OmegaQBS (StatisticalCarrier oX) := space (statisticalSeeds oX)

def statisticalInclusion {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :
    OmegaQBSHom (statisticalSpace oX) (J oX) :=
  includeHom (J oX) _ (imageSeed_admissible (expectationHom oX))

def randomizationToStatistical {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :
    OmegaQBSHom (randomizationSpace oX) (statisticalSpace oX) := factorHom (expectationHom oX)

theorem statistical_factorization {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :
    (statisticalInclusion oX).comp (randomizationToStatistical oX) = expectationHom oX :=
  factorization (expectationHom oX)

/-- Constant-one test is used to separate probability from arbitrary weights. -/
def oneTest {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :
    OmegaQBSHom oX scalar where
  toHom := {
    toFun := fun _ => 1
    monotone' := fun _ _ _ => le_rfl
    map_ωSup' := by
      intro c
      change (1 : ℝ≥0∞) = ⨆ _ : ℕ, (1 : ℝ≥0∞)
      simp }
  map_mem _ := scalar.const 1

def massHom {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :
    OmegaQBSHom (J oX) scalar where
  toHom := {
    toFun := fun p => p.toHom (oneTest oX)
    monotone' := fun _ _ h => h (oneTest oX)
    map_ωSup' := fun _ => rfl }
  map_mem ha := ha id _ measurable_id ((Tests oX).const (oneTest oX))

/-- The total-mass-one slice is closed under ω-chains. This property alone
is not a proof that normalization/restriction of statistical bind exists. -/
theorem mass_one_closed {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X)
    (c : Chain (StatisticalCarrier oX))
    (hc : ∀ n, (massHom oX).toHom ((c n).val) = 1) :
    (massHom oX).toHom ((ωSup c).val) = 1 := by
  let m := (massHom oX).comp (statisticalInclusion oX)
  change m.toHom.toFun (ωSup c) = 1
  rw [m.toHom.map_ωSup' c]
  apply le_antisymm
  · exact ωSup_le _ _ (fun n => le_of_eq (hc n))
  · have h := le_ωSup (c.map m.toHom.toOrderHom) 0
    change (massHom oX).toHom ((c 0).val) ≤ ωSup (c.map m.toHom.toOrderHom) at h
    rwa [hc 0] at h

end RandomizedExpectation
end CGB.GenerativeCausalDomain
