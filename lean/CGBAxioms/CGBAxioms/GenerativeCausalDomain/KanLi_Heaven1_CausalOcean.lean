import CGBAxioms.GenerativeCausalDomain.Core
import CGBAxioms.GenerativeCausalDomain.BlockA_CausalWiring
import CGBAxioms.GenerativeCausalDomain.BlockC_GluingAndRevision
import CGBAxioms.GenerativeCausalDomain.BlockD_RealizationAndLifeBridge
import CGBAxioms.GenerativeCausalDomain.V1C_OrderedPartiality
import CGBAxioms.GenerativeCausalDomain.V1E_CrossTypeAndNonFlatChange
import CGBAxioms.GenerativeCausalDomain.V3_StatisticalUnit
import CGBAxioms.GenerativeCausalDomain.V4_StatisticalBind
import CGBAxioms.GenerativeCausalDomain.V5_PartialEP
import CGBAxioms.GenerativeCausalDomain.V5_StatisticalExponential
import CGBAxioms.GenerativeCausalDomain.V5_UnifiedSemantics

/-!
# Kan-Li Heaven 1 (`天一生水`): Deep Causal Ocean on `L`, `S`, `EP`, and Recursive Domain `D`

Formalizes the unified deep-water substrate for MengLi's causal matter (`一气流行`) directly on top
of `Core`, `V1C` ordered partiality (`L = liftOrdered`), `V3–V4` unnormalized statistical carriers
(`S = statisticalSpace`), `V5` embedding–projection pairs (`PartialSemanticEP`) and recursive domain
`D ≃ B + D × D + (S D)^D`, plus `BlockA` causal hierarchy:

1. `StatisticalHolonOnLS`: causal droplets grounded directly on `L` and `S` (`OmegaQBSHom oX (statisticalSpace oY)`),
   whose unresolved / open-unknown mass is intrinsic (`partialToStatistical` maps `⊥` to `statisticalZero`
   with `massHom = 0`, defined outputs to `statisticalUnit` with `massHom = 1`), closed under associative
   `V4.statisticalExtend`, and losslessly embedded as first-class citizens in `V5.Domain B` (unifying
   byte encoders, temporal state transitions, world laws, port-action models, and body-self policies).
2. `OceanOntologyAndGauge`: unbounded versioned DAG ocean supporting both `pinned` and `tracking`
   dependencies, supersession, orthogonal `(epistemic, economic, residency)` axes, multi-source
   provenance-preserving obligation merge, layout/residency gauge invariance, blocked-node zero
   perturbation, multi-dimensional smooth scope isolation, and the `16351` shared-slot obstruction.
3. `DualFaceEPBridgeAndCrystallization`: genuine dual representation between an explicit
   **Relational Process Face** (guards, roles, discrete sufficient statistics) and a
   **Continuous Nonlinear Operator Face** (`AnchorSubspace ⊕ DarkWaterSubspace`), linked by an exact
   embedding–projection retraction (`proj ∘ embed = id`). Proves exact transport–revision
   commutativity on semantic anchor queries, zero relational corruption under orthogonal dark-water
   learning, lossless **Concept Crystallization** (`凝水成象`: promoting a dark-water channel from
   `dPerp + 1` into `m + 1` explicit relational concepts), as well as quantitative `CarrierBridge`
   defect bounds.
4. `CausalHierarchyArbitration`: grounded in `BlockA.obs_eq_not_implies_do_eq`, proves that
   interventional causal truth is shielded from passive observational mislabeling at the same locus.
-/

noncomputable section
open scoped BigOperators ENNReal
open OmegaCompletePartialOrder

namespace CGB.GenerativeCausalDomain.KanLi

/-! ## 1. Persistent Identity, Lineage Modes, Three Axes & Multi-Source Obligations -/

/-- Persistent lineage identity of a unified causal holon across versions and representations. -/
@[ext]
structure CausalId where
  raw : ℕ
  deriving DecidableEq

/-- Immutable versioned handle `(cid, ver)` of a causal holon. -/
@[ext]
structure VersionId where
  cid : CausalId
  ver : ℕ
  deriving DecidableEq

/-- Explicit dependency mode separating exact historical pinning from live lineage tracking. -/
inductive DepEdge where
  | pinned (vid : VersionId)
  | tracking (cid : CausalId)
  deriving DecidableEq

/-- Causal hierarchy tier aligned with Pearl / `BlockA` (`obs` < `do` < `cf`). -/
inductive ValidationLevel where
  | observational
  | interventional
  | counterfactual
  deriving DecidableEq

/-- Rank in the causal hierarchy (`observational = 0 < interventional = 1 < counterfactual = 2`). -/
def ValidationLevel.rank : ValidationLevel → ℕ
  | .observational => 0
  | .interventional => 1
  | .counterfactual => 2

/-- Epistemic truth-and-provenance axis, orthogonal to residency and economic metabolism. -/
@[ext]
structure EpistemicStatus where
  level : ValidationLevel
  supportCount : ℕ
  hasCounterexample : Bool
  validTruth : Bool
  deriving DecidableEq

/-- Economic metabolism axis tracking full lifecycle discovery, execution, maintenance, gain. -/
@[ext]
structure EconomicStatus where
  discoveryCost : ℝ
  execCost : ℝ
  maintCost : ℝ
  cumGain : ℝ

/-- Physical residency axis (`hotManifold`, `warmGraph`, `coldAbyss`); never alters semantics. -/
inductive ResidencyTier where
  | hotManifold
  | warmGraph
  | coldAbyss
  deriving DecidableEq

/-- Multi-source open-unknown hyperedge preserving all originating causal branches on merge. -/
structure OpenObligationNode where
  cid : CausalId
  vid : VersionId
  signatureKey : ℕ
  provenanceSources : Finset VersionId

/-- Merges two co-signature open obligations while strictly preserving all originating branches. -/
def mergeObligationProvenance (a b : OpenObligationNode) : OpenObligationNode where
  cid := a.cid
  vid := ⟨a.cid, max a.vid.ver b.vid.ver + 1⟩
  signatureKey := a.signatureKey
  provenanceSources := a.provenanceSources ∪ b.provenanceSources

/-- Merging two open obligations retains every provenance version from both branches. -/
theorem mergeObligation_preserves_all_sources (a b : OpenObligationNode) (s : VersionId) :
    s ∈ a.provenanceSources ∨ s ∈ b.provenanceSources →
      s ∈ (mergeObligationProvenance a b).provenanceSources :=
  Finset.mem_union.mpr

/-! ## 2. Causal Holons Built Directly on `V1C` Ordered Partiality `L` and `V3–V4` Statistical Carrier `S` -/

section StatisticalHolonOnLS

open OrderedPartiality RandomizedExpectation GeneratedOmegaQBS MixedRecursiveDomain

local instance kanliLiftCPO (X : Type*) [OmegaCompletePartialOrder X] :
    OmegaCompletePartialOrder (WithBot X) := orderedWithBotCPO X
local instance kanliScalarCPO : OmegaCompletePartialOrder ℝ≥0∞ := scalarCPO
local instance kanliCarrierCPO {A : Type*} [OmegaCompletePartialOrder A] (s : Set (ℝ → A)) :
    OmegaCompletePartialOrder (Carrier s) := carrierCPO s
local instance kanliNormalizedCPO {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :
    OmegaCompletePartialOrder (NormalizedCarrier oX) := normalizedCPO oX

/-- Genuine `V1C–V4` causal holon over `OmegaQBS` spaces `(oX, oY)`:
its causal semantics is an unnormalized statistical kernel `OmegaQBSHom oX (statisticalSpace oY)`
carrying both resolved expectation and intrinsic unresolved/open mass (`1 - resolvedMass`). -/
structure StatisticalHolon {X Y : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    (oX : OmegaQBS X) (oY : OmegaQBS Y) where
  vid : VersionId
  deps : List DepEdge
  epistemic : EpistemicStatus
  economic : EconomicStatus
  residency : ResidencyTier
  kernel : OmegaQBSHom oX (statisticalSpace oY)

/-- Lifts any deterministic partial law `f : X → L Y` (`liftOrdered oY`) into a `StatisticalHolon`
via `V4.partialToStatistical`, without inventing ad-hoc failure tags. -/
def StatisticalHolon.ofPartialLaw {X Y : Type*}
    [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    {oX : OmegaQBS X} {oY : OmegaQBS Y}
    (vid : VersionId) (deps : List DepEdge)
    (epi : EpistemicStatus) (econ : EconomicStatus) (res : ResidencyTier)
    (f : OmegaQBSHom oX (liftOrdered oY)) : StatisticalHolon oX oY where
  vid := vid
  deps := deps
  epistemic := epi
  economic := econ
  residency := res
  kernel := (partialToStatistical oY).comp f

/-- Intrinsic resolved statistical mass of a holon at input `x`, read via `V3.massHom`. -/
def StatisticalHolon.resolvedMass {X Y : Type*}
    [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    {oX : OmegaQBS X} {oY : OmegaQBS Y}
    (h : StatisticalHolon oX oY) (x : X) : ℝ≥0∞ :=
  (massHom oY).toHom (h.kernel.toHom x)

/-- Whenever a partial causal law is out-of-scope / undefined (`f(x) = ⊥`), its `StatisticalHolon`
evaluates to exact `statisticalZero oY` and carries zero resolved mass (full open unknown). -/
theorem partialLaw_undefined_zero_mass {X Y : Type*}
    [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    {oX : OmegaQBS X} {oY : OmegaQBS Y}
    (vid : VersionId) (deps : List DepEdge)
    (epi : EpistemicStatus) (econ : EconomicStatus) (res : ResidencyTier)
    (f : OmegaQBSHom oX (liftOrdered oY)) (x : X) (hbot : f.toHom x = ⊥) :
    let H := StatisticalHolon.ofPartialLaw vid deps epi econ res f
    H.kernel.toHom x = statisticalZero oY ∧ H.resolvedMass x = 0 := by
  intro H
  have hk : H.kernel.toHom x = statisticalZero oY := by
    change (partialToStatistical oY).toHom (f.toHom x) = statisticalZero oY
    rw [hbot, partialToStatistical_bot]
  refine ⟨hk, ?_⟩
  unfold StatisticalHolon.resolvedMass
  rw [hk]
  change (zeroExpectation oY).toHom (oneTest oY) = 0
  exact zeroExpectation_eval oY (oneTest oY)

/-- Whenever a partial causal law is defined (`f(x) = ↑y`), its `StatisticalHolon` evaluates to
`statisticalUnit oY y` and carries unit resolved mass `1` (zero unresolved deficit). -/
theorem partialLaw_defined_unit_mass {X Y : Type*}
    [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    {oX : OmegaQBS X} {oY : OmegaQBS Y}
    (vid : VersionId) (deps : List DepEdge)
    (epi : EpistemicStatus) (econ : EconomicStatus) (res : ResidencyTier)
    (f : OmegaQBSHom oX (liftOrdered oY)) (x : X) (y : Y) (hdef : f.toHom x = (y : WithBot Y)) :
    let H := StatisticalHolon.ofPartialLaw vid deps epi econ res f
    H.kernel.toHom x = (statisticalUnit oY).toHom y ∧ H.resolvedMass x = 1 := by
  intro H
  have hk : H.kernel.toHom x = (statisticalUnit oY).toHom y := by
    change (partialToStatistical oY).toHom (f.toHom x) = (statisticalUnit oY).toHom y
    rw [hdef, partialToStatistical_pure]
  refine ⟨hk, ?_⟩
  unfold StatisticalHolon.resolvedMass
  rw [hk]
  exact statisticalUnit_mass_one oY y

/-- Kleisli sequential composition of two `StatisticalHolon` kernels via `V4.statisticalExtend`. -/
def composeHolonKernels {X Y Z : Type*}
    [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y] [OmegaCompletePartialOrder Z]
    {oX : OmegaQBS X} {oY : OmegaQBS Y} {oZ : OmegaQBS Z}
    (h₁ : StatisticalHolon oX oY) (h₂ : StatisticalHolon oY oZ) :
    OmegaQBSHom oX (statisticalSpace oZ) :=
  (statisticalExtend h₂.kernel).comp h₁.kernel

/-- Associativity of sequential `StatisticalHolon` composition on `S`, plus zero-mass preservation
when the upstream holon abstains (`statisticalZero` never fabricates downstream mass). -/
theorem holon_kleisli_compose_laws {X Y Z W : Type*}
    [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    [OmegaCompletePartialOrder Z] [OmegaCompletePartialOrder W]
    {oX : OmegaQBS X} {oY : OmegaQBS Y} {oZ : OmegaQBS Z} {oW : OmegaQBS W}
    (h₁ : StatisticalHolon oX oY) (h₂ : StatisticalHolon oY oZ) (h₃ : StatisticalHolon oZ oW)
    (x : X) (hzero : h₁.kernel.toHom x = statisticalZero oY) :
    (statisticalExtend h₃.kernel).comp (composeHolonKernels h₁ h₂) =
      (statisticalExtend ((statisticalExtend h₃.kernel).comp h₂.kernel)).comp h₁.kernel ∧
    (composeHolonKernels h₁ h₂).toHom x = statisticalZero oZ := by
  constructor
  · unfold composeHolonKernels
    apply OmegaQBSHom.ext
    intro u
    exact congrArg (fun k : OmegaQBSHom (statisticalSpace oY) (statisticalSpace oW) =>
      k.toHom (h₁.kernel.toHom u)) (statisticalExtend_assoc h₂.kernel h₃.kernel)
  · change (statisticalExtend h₂.kernel).toHom (h₁.kernel.toHom x) = statisticalZero oZ
    rw [hzero, statisticalExtend_zero]

/-- `PartialSemanticEP` transport invariance on `S` and `[X, S X]`: embedding a relational statistical
distribution or higher-order statistical process into a richer continuous space and projecting back
via `E` recovers the exact relational semantics (`E.statisticalEP.retract`, `E.statisticalExponential.retract`). -/
theorem ep_statistical_and_process_retract {X Y : Type*}
    [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    {oRel : OmegaQBS X} {oCont : OmegaQBS Y}
    (E : PartialSemanticEP oRel oCont)
    (μ : StatisticalCarrier oRel)
    (proc : OmegaQBSHom oRel (statisticalSpace oRel)) :
    E.statisticalEP.p.toHom (E.statisticalEP.e.toHom μ) = μ ∧
      E.statisticalExponential.p.toHom (E.statisticalExponential.e.toHom proc) = proc :=
  ⟨E.statisticalEP.retract μ, E.statisticalExponential.retract proc⟩

/-- Every `StatisticalHolon` over `V5`'s recursive universe `Domain B` — whether perceptual encoder,
temporal state transition, world causal law, port-action model, or body-self policy — embeds
losslessly as a first-class object inside `Domain B` and unfolds back without truncation. -/
def embedHolonInDomain {B : Obj.{u}}
    (h : StatisticalHolon (domainSpace B) (domainSpace B)) : Domain B :=
  (fold B).toHom (.inr (.inr h.kernel))

theorem higherOrder_morphism_embed_recover {B : Obj.{u}}
    (f : OmegaQBSHom (domainSpace B) (statisticalSpace (domainSpace B))) :
    (unfoldDomain B).toHom ((fold B).toHom (.inr (.inr f))) = .inr (.inr f) :=
  congrArg (fun k : OmegaQBSHom (generatedDomainSpace B) (generatedDomainSpace B) =>
    k.toHom (.inr (.inr f))) (unfold_fold B)

theorem embedHolonInDomain_recover {B : Obj.{u}}
    (h : StatisticalHolon (domainSpace B) (domainSpace B)) :
    (unfoldDomain B).toHom (embedHolonInDomain h) = .inr (.inr h.kernel) :=
  higherOrder_morphism_embed_recover h.kernel

/-- Higher-order combinator application on first-class domain morphisms stays closed inside `Domain B`. -/
def applyHigherOrderCombinator {B : Obj.{u}}
    (combinator : OmegaQBSHom
      (OmegaQBS.exp (domainSpace B) (statisticalSpace (domainSpace B)))
      (OmegaQBS.exp (domainSpace B) (statisticalSpace (domainSpace B))))
    (arg : Domain B) : Option (Domain B) :=
  match (unfoldDomain B).toHom arg with
  | .inr (.inr f) => some ((fold B).toHom (.inr (.inr (combinator.toHom f))))
  | _ => none

theorem higherOrder_combinator_closed_in_D {B : Obj.{u}}
    (combinator : OmegaQBSHom
      (OmegaQBS.exp (domainSpace B) (statisticalSpace (domainSpace B)))
      (OmegaQBS.exp (domainSpace B) (statisticalSpace (domainSpace B))))
    (f : OmegaQBSHom (domainSpace B) (statisticalSpace (domainSpace B))) :
    applyHigherOrderCombinator combinator ((fold B).toHom (.inr (.inr f))) =
      some ((fold B).toHom (.inr (.inr (combinator.toHom f)))) := by
  unfold applyHigherOrderCombinator
  rw [higherOrder_morphism_embed_recover]

/-- Temporal state pairing `(state, context) ∈ D × D` and higher-order transition `(D → S D)` live in
the very same recursive domain `Domain B` via the middle and right arms of `B + D × D + (S D)^D`. -/
def packStateContextInDomain {B : Obj.{u}} (state ctx : Domain B) : Domain B :=
  (fold B).toHom (.inr (.inl (state, ctx)))

theorem packStateContextInDomain_recover {B : Obj.{u}} (state ctx : Domain B) :
    (unfoldDomain B).toHom (packStateContextInDomain state ctx) = .inr (.inl (state, ctx)) :=
  congrArg (fun k : OmegaQBSHom (generatedDomainSpace B) (generatedDomainSpace B) =>
    k.toHom (.inr (.inl (state, ctx)))) (unfold_fold B)

/-- Body self-transition operators live in the exact same `V1E` `semanticEditCategory` and
satisfy the exact same typed edit composition & statistical transport laws as world laws. -/
theorem body_self_shares_semantic_edit_category {B : Obj.{u}}
    (Φb₁ Φb₂ : SemanticEdit (recursiveObj B) (recursiveObj B))
    (s : (recursiveObj B).A)
    (h₁ : semanticEditCategory.Valid Φb₁ s)
    (h₂ : semanticEditCategory.Valid Φb₂ (semanticEditCategory.apply Φb₁ s h₁)) :
    semanticEditCategory.apply (semanticEditCategory.compEdit Φb₁ Φb₂) s
      (semanticEditCategory.valid_comp Φb₁ Φb₂ s h₁ h₂) =
        semanticEditCategory.apply Φb₂ (semanticEditCategory.apply Φb₁ s h₁) h₂ ∧
      statisticalEditFunctor.mapVal (semanticEditCategory.apply Φb₁ s h₁) =
        semanticEditCategory.apply (statisticalEditFunctor.mapEdit Φb₁)
          (statisticalEditFunctor.mapVal s) (statisticalEditFunctor.map_valid Φb₁ s h₁) :=
  ⟨semanticEditCategory.apply_comp Φb₁ Φb₂ s h₁ h₂,
    statisticalEditFunctor.transport_law Φb₁ s h₁⟩

end StatisticalHolonOnLS

/-! ## 3. Parametric Operator-Valued Deep Ocean DAG, Three Axes, Smooth Scope & Gauge Invariance -/

/-- Parametric versioned holon node in the Ocean carrying an arbitrary causal operator/process `payload : α`
(e.g., multi-dimensional operator `X → Fin k → ℝ`, `DualFaceLaw`, or `StatisticalHolon`). -/
structure HolonNode (α : Type*) where
  vid : VersionId
  parents : List VersionId
  trackingParents : List CausalId := []
  supersededBy : Option VersionId := none
  epistemic : EpistemicStatus
  economic : EconomicStatus
  residency : ResidencyTier
  payload : α

/-- Backward-compatible alias for scalar readout witnesses while generalizing `payload` to arbitrary `α`. -/
abbrev OceanNode := HolonNode ℝ

/-- Append-only (non-deleting) parametric deep causal ocean repository. -/
structure ParametricOcean (α : Type*) where
  nodes : List (HolonNode α)

abbrev CausalOcean := ParametricOcean ℝ

/-- Membership predicate for a version ID in the parametric ocean. -/
def ParametricOcean.vidInOcean {α : Type*} (ocean : ParametricOcean α) (v : VersionId) : Prop :=
  ∃ n ∈ ocean.nodes, n.vid = v

/-- Membership predicate for a causal lineage `cid` in the parametric ocean. -/
def ParametricOcean.cidInOcean {α : Type*} (ocean : ParametricOcean α) (c : CausalId) : Prop :=
  ∃ n ∈ ocean.nodes, n.vid.cid = c

/-- Full lineage-closure invariant covering both pinned version parents and tracking lineage parents. -/
def ParametricOcean.LineageClosed {α : Type*} (ocean : ParametricOcean α) : Prop :=
  ∀ n ∈ ocean.nodes,
    (∀ p ∈ n.parents, ocean.vidInOcean p) ∧
    (∀ c ∈ n.trackingParents, ocean.cidInOcean c)

/-- Appends a new versioned holon node without physically deleting any historical version. -/
def ParametricOcean.insertNode {α : Type*} (ocean : ParametricOcean α) (n : HolonNode α) :
    ParametricOcean α :=
  ⟨n :: ocean.nodes⟩

/-- Inserting a holon whose pinned and tracking parents exist (or reference itself) preserves `LineageClosed`. -/
theorem insert_preserves_lineageClosed_parametric {α : Type*}
    (ocean : ParametricOcean α) (n : HolonNode α)
    (hclosed : ocean.LineageClosed)
    (hp : ∀ p ∈ n.parents, ocean.vidInOcean p ∨ p = n.vid)
    (ht : ∀ c ∈ n.trackingParents, ocean.cidInOcean c ∨ c = n.vid.cid) :
    (ocean.insertNode n).LineageClosed := by
  intro m hm
  simp only [ParametricOcean.insertNode, List.mem_cons] at hm
  rcases hm with rfl | hmOld
  · constructor
    · intro p hpMem
      rcases hp p hpMem with ⟨q, hqMem, hqEq⟩ | hSelf
      · exact ⟨q, List.mem_cons_of_mem m hqMem, hqEq⟩
      · exact ⟨m, List.mem_cons_self, hSelf.symm⟩
    · intro c hcMem
      rcases ht c hcMem with ⟨q, hqMem, hqEq⟩ | hSelf
      · exact ⟨q, List.mem_cons_of_mem m hqMem, hqEq⟩
      · exact ⟨m, List.mem_cons_self, hSelf.symm⟩
  · obtain ⟨hP, hT⟩ := hclosed m hmOld
    constructor
    · intro p hpMem
      obtain ⟨q, hqMem, hqEq⟩ := hP p hpMem
      exact ⟨q, List.mem_cons_of_mem n hqMem, hqEq⟩
    · intro c hcMem
      obtain ⟨q, hqMem, hqEq⟩ := hT c hcMem
      exact ⟨q, List.mem_cons_of_mem n hqMem, hqEq⟩

/-- Compatibility specialization for pinned-parent `CausalOcean`. -/
theorem insert_preserves_lineageClosed (ocean : CausalOcean) (n : OceanNode)
    (hclosed : ocean.LineageClosed)
    (hp : ∀ p ∈ n.parents, ocean.vidInOcean p ∨ p = n.vid)
    (ht : ∀ c ∈ n.trackingParents, ocean.cidInOcean c ∨ c = n.vid.cid := by simp) :
    (ocean.insertNode n).LineageClosed :=
  insert_preserves_lineageClosed_parametric ocean n hclosed hp ht

/-- Changes only the physical residency tier of matching version IDs (`hot ↔ warm ↔ cold`). -/
def ParametricOcean.setResidency {α : Type*} (ocean : ParametricOcean α) (target : VersionId)
    (tier : ResidencyTier) : ParametricOcean α :=
  ⟨ocean.nodes.map (fun n => if n.vid = target then { n with residency := tier } else n)⟩

/-- Demoting or promoting residency tiers preserves `LineageClosed` for arbitrary operator payloads `α`. -/
theorem demote_preserves_lineageClosed {α : Type*} (ocean : ParametricOcean α) (target : VersionId)
    (tier : ResidencyTier) (hclosed : ocean.LineageClosed) :
    (ocean.setResidency target tier).LineageClosed := by
  intro m hm
  simp only [ParametricOcean.setResidency, List.mem_map] at hm
  rcases hm with ⟨m0, hm0Mem, rfl⟩
  obtain ⟨hP, hT⟩ := hclosed m0 hm0Mem
  constructor
  · intro p hpMem
    have hp0 : p ∈ m0.parents := by
      by_cases h : m0.vid = target <;> simpa [h] using hpMem
    obtain ⟨q, hqMem, hqEq⟩ := hP p hp0
    refine ⟨if q.vid = target then { q with residency := tier } else q,
      List.mem_map.mpr ⟨q, hqMem, rfl⟩, ?_⟩
    split_ifs <;> simp [hqEq]
  · intro c hcMem
    have hc0 : c ∈ m0.trackingParents := by
      by_cases h : m0.vid = target <;> simpa [h] using hcMem
    obtain ⟨q, hqMem, hqEq⟩ := hT c hc0
    refine ⟨if q.vid = target then { q with residency := tier } else q,
      List.mem_map.mpr ⟨q, hqMem, rfl⟩, ?_⟩
    split_ifs <;> simp [hqEq]

/-- Updates only the economic metadata of matching version IDs. -/
def ParametricOcean.updateEconomic {α : Type*} (ocean : ParametricOcean α) (target : VersionId)
    (econ : EconomicStatus) : ParametricOcean α :=
  ⟨ocean.nodes.map (fun n => if n.vid = target then { n with economic := econ } else n)⟩

/-- Marks an older version `oldVid` as superseded by `newVid` without altering its historical payload. -/
def ParametricOcean.supersedeVersion {α : Type*} (ocean : ParametricOcean α)
    (oldVid newVid : VersionId) : ParametricOcean α :=
  ⟨ocean.nodes.map (fun n => if n.vid = oldVid then { n with supersededBy := some newVid } else n)⟩

/-- Three-axis orthogonality over arbitrary causal operator payloads `α`. -/
theorem three_axis_orthogonality {α : Type*} (ocean : ParametricOcean α) (target : VersionId)
    (tier : ResidencyTier) (econ : EconomicStatus) (nNew : HolonNode α) :
    (∀ n ∈ ocean.nodes, ∃ m ∈ (ocean.setResidency target tier).nodes,
      m.vid = n.vid ∧ m.epistemic = n.epistemic ∧ m.payload = n.payload) ∧
    (∀ n ∈ ocean.nodes, ∃ m ∈ (ocean.updateEconomic target econ).nodes,
      m.vid = n.vid ∧ m.epistemic = n.epistemic ∧ m.payload = n.payload) ∧
    (∀ n ∈ ocean.nodes, n ∈ (ocean.insertNode nNew).nodes) := by
  refine ⟨?_, ?_, ?_⟩
  · intro n hn
    refine ⟨if n.vid = target then { n with residency := tier } else n,
      List.mem_map.mpr ⟨n, hn, rfl⟩, ?_⟩
    by_cases h : n.vid = target <;> simp [h]
  · intro n hn
    refine ⟨if n.vid = target then { n with economic := econ } else n,
      List.mem_map.mpr ⟨n, hn, rfl⟩, ?_⟩
    by_cases h : n.vid = target <;> simp [h]
  · intro n hn
    exact List.mem_cons_of_mem nNew hn

/-- Smooth bounded ratio gate `x / (|x| + τ)` replacing discontinuous near-zero normalization. -/
def smoothRatio (τ x : ℝ) : ℝ :=
  x / (|x| + τ)

theorem smoothRatio_abs_le_one {τ : ℝ} (hτ : 0 < τ) (x : ℝ) : |smoothRatio τ x| ≤ 1 := by
  have hden : 0 < |x| + τ := by positivity
  unfold smoothRatio
  rw [abs_div, abs_of_pos hden, div_le_one hden]
  linarith [hτ]

theorem smoothRatio_lipschitz {τ : ℝ} (hτ : 0 < τ) (x y : ℝ) :
    |smoothRatio τ x - smoothRatio τ y| ≤ (2 / τ) * |x - y| := by
  have hdx : 0 < |x| + τ := by positivity
  have hdy : 0 < |y| + τ := by positivity
  have hnum : |x * (|y| + τ) - y * (|x| + τ)| ≤ 2 * |x - y| * (|y| + τ) := by
    have heq : x * (|y| + τ) - y * (|x| + τ) =
        (x - y) * (|y| + τ) + y * (|y| - |x|) := by ring
    rw [heq]
    have htri := abs_add_le ((x - y) * (|y| + τ)) (y * (|y| - |x|))
    have h1 : |(x - y) * (|y| + τ)| = |x - y| * (|y| + τ) := by
      rw [abs_mul, abs_of_pos hdy]
    have h2 : |y * (|y| - |x|)| ≤ |y| * |x - y| := by
      rw [abs_mul, abs_sub_comm |y| |x|]
      exact mul_le_mul_of_nonneg_left (abs_abs_sub_abs_le_abs_sub x y) (abs_nonneg y)
    have h3 : |y| ≤ |y| + τ := by linarith
    calc
      |(x - y) * (|y| + τ) + y * (|y| - |x|)|
          ≤ |(x - y) * (|y| + τ)| + |y * (|y| - |x|)| := htri
      _ ≤ |x - y| * (|y| + τ) + |y| * |x - y| := by linarith [h1, h2]
      _ ≤ |x - y| * (|y| + τ) + (|y| + τ) * |x - y| := by
            have := mul_le_mul_of_nonneg_right h3 (abs_nonneg (x - y))
            linarith
      _ = 2 * |x - y| * (|y| + τ) := by ring
  unfold smoothRatio
  rw [div_sub_div _ _ hdx.ne' hdy.ne', abs_div, abs_of_pos (mul_pos hdx hdy), mul_comm (|x| + τ) y]
  calc
    |x * (|y| + τ) - y * (|x| + τ)| / ((|x| + τ) * (|y| + τ))
        ≤ (2 * |x - y| * (|y| + τ)) / ((|x| + τ) * (|y| + τ)) :=
          div_le_div_of_nonneg_right hnum (mul_pos hdx hdy).le
    _ = (2 / (|x| + τ)) * |x - y| := by
          field_simp [hdy.ne', hdx.ne']
    _ ≤ (2 / τ) * |x - y| := by
          refine mul_le_mul_of_nonneg_right ?_ (abs_nonneg _)
          exact div_le_div_of_nonneg_left (by norm_num) hτ (by linarith [abs_nonneg x])

def hardCut (x : ℝ) : ℝ :=
  if 0 < x then 1 else 0

theorem hardCut_eps_cliff_discontinuous (δ : ℝ) (hδ : 0 < δ) :
    |hardCut δ - hardCut 0| = 1 := by
  simp [hardCut, hδ]

def openSinkMass (ws : List ℝ) : ℝ :=
  (ws.map (fun w => 1 - w)).prod

theorem openSinkMass_bounds (ws : List ℝ) (hw : ∀ w ∈ ws, 0 ≤ w ∧ w ≤ 1) :
    0 ≤ openSinkMass ws ∧ openSinkMass ws ≤ 1 := by
  induction ws with
  | nil => simp [openSinkMass]
  | cons a tl ih =>
    have ha : 0 ≤ a ∧ a ≤ 1 := hw a List.mem_cons_self
    have htl := ih (fun w hwMem => hw w (List.mem_cons_of_mem a hwMem))
    simp only [openSinkMass, List.map_cons, List.prod_cons]
    constructor
    · exact mul_nonneg (by linarith) htl.1
    · calc
        (1 - a) * openSinkMass tl ≤ 1 * 1 := mul_le_mul (by linarith) htl.2 htl.1 (by norm_num)
        _ = 1 := one_mul 1

theorem openSinkMass_all_zero (ws : List ℝ) (hz : ∀ w ∈ ws, w = 0) :
    openSinkMass ws = 1 := by
  induction ws with
  | nil => simp [openSinkMass]
  | cons a tl ih =>
    have ha : a = 0 := hz a List.mem_cons_self
    have htl : openSinkMass tl = 1 := ih (fun w hw => hz w (List.mem_cons_of_mem a hw))
    unfold openSinkMass at htl ⊢
    rw [List.map_cons, List.prod_cons, ha, sub_zero, one_mul, htl]

theorem openSinkMass_covered (ws : List ℝ) (hcov : ∃ w ∈ ws, w = 1) :
    openSinkMass ws = 0 := by
  induction ws with
  | nil =>
    rcases hcov with ⟨w, hw, _⟩
    simp at hw
  | cons a tl ih =>
    rcases hcov with ⟨w, hw, hw1⟩
    simp only [List.mem_cons] at hw
    rcases hw with rfl | hwTl
    · unfold openSinkMass
      rw [List.map_cons, List.prod_cons, hw1, sub_self, zero_mul]
    · have htl := ih ⟨w, hwTl, hw1⟩
      unfold openSinkMass at htl ⊢
      rw [List.map_cons, List.prod_cons, htl, mul_zero]

/-- Active head check over arbitrary operator-valued `HolonNode α`: requires `supersededBy = none`,
`validTruth = true`, every pinned parent truth-valid, and every tracking lineage having at least one
active head. -/
def nodeActiveBool {α : Type*} (nodes : List (HolonNode α)) (n : HolonNode α) : Bool :=
  n.supersededBy.isNone &&
    n.epistemic.validTruth &&
    n.parents.all (fun p => nodes.any (fun pn => decide (pn.vid = p) && pn.epistemic.validTruth)) &&
    n.trackingParents.all (fun c =>
      nodes.any (fun pn => decide (pn.vid.cid = c) && pn.supersededBy.isNone && pn.epistemic.validTruth))

private theorem nodeActiveBool_perm {α : Type*} {l₁ l₂ : List (HolonNode α)}
    (hp : l₁.Perm l₂) (n : HolonNode α) :
    nodeActiveBool l₁ n = nodeActiveBool l₂ n := by
  unfold nodeActiveBool
  have h1 : n.parents.all (fun p => l₁.any (fun pn => decide (pn.vid = p) && pn.epistemic.validTruth)) =
      n.parents.all (fun p => l₂.any (fun pn => decide (pn.vid = p) && pn.epistemic.validTruth)) := by
    apply Bool.eq_iff_iff.mpr
    simp only [List.all_eq_true, List.any_eq_true]
    exact ⟨fun h p hpM => let ⟨pn, hm, hc⟩ := h p hpM; ⟨pn, hp.mem_iff.mp hm, hc⟩,
           fun h p hpM => let ⟨pn, hm, hc⟩ := h p hpM; ⟨pn, hp.mem_iff.mpr hm, hc⟩⟩
  have h2 : n.trackingParents.all (fun c =>
      l₁.any (fun pn => decide (pn.vid.cid = c) && pn.supersededBy.isNone && pn.epistemic.validTruth)) =
      n.trackingParents.all (fun c =>
      l₂.any (fun pn => decide (pn.vid.cid = c) && pn.supersededBy.isNone && pn.epistemic.validTruth)) := by
    apply Bool.eq_iff_iff.mpr
    simp only [List.all_eq_true, List.any_eq_true]
    exact ⟨fun h c hcM => let ⟨pn, hm, hc⟩ := h c hcM; ⟨pn, hp.mem_iff.mp hm, hc⟩,
           fun h c hcM => let ⟨pn, hm, hc⟩ := h c hcM; ⟨pn, hp.mem_iff.mpr hm, hc⟩⟩
  rw [h1, h2]

/-- Operator-valued Ocean evaluation over any real vector/module codomain `Out` (e.g., `Fin k → ℝ`),
reading each active holon's causal operator `evalPayload : α → X → Out` at context `x`. -/
def evalParametricOcean {α X Out : Type*} [AddCommMonoid Out] [Module ℝ Out]
    (ocean : ParametricOcean α) (evalPayload : α → X → Out)
    (w : VersionId → X → ℝ) (x : X) : Out :=
  (ocean.nodes.map (fun n =>
    if nodeActiveBool ocean.nodes n then w n.vid x • evalPayload n.payload x else 0)).sum

def parametricOpenSink {α X : Type*} (ocean : ParametricOcean α) (w : VersionId → X → ℝ) (x : X) : ℝ :=
  openSinkMass (ocean.nodes.map (fun n => if nodeActiveBool ocean.nodes n then w n.vid x else 0))

/-- Layout permutation invariance for full operator-valued oceans over arbitrary `X` and vector space `Out`. -/
theorem parametric_ocean_eval_perm_invariant {α X Out : Type*} [AddCommMonoid Out] [Module ℝ Out]
    {l₁ l₂ : List (HolonNode α)} (hp : l₁.Perm l₂)
    (evalPayload : α → X → Out) (w : VersionId → X → ℝ) (x : X) :
    evalParametricOcean ⟨l₁⟩ evalPayload w x = evalParametricOcean ⟨l₂⟩ evalPayload w x ∧
      parametricOpenSink ⟨l₁⟩ w x = parametricOpenSink ⟨l₂⟩ w x := by
  constructor
  · unfold evalParametricOcean
    have hmap : l₁.map (fun n => if nodeActiveBool l₁ n then w n.vid x • evalPayload n.payload x else 0) =
        l₁.map (fun n => if nodeActiveBool l₂ n then w n.vid x • evalPayload n.payload x else 0) :=
      List.map_congr_left (fun n _ => by rw [nodeActiveBool_perm hp n])
    rw [hmap]
    exact (hp.map _).sum_eq
  · unfold parametricOpenSink openSinkMass
    have hmap : l₁.map (fun n => 1 - if nodeActiveBool l₁ n then w n.vid x else 0) =
        l₁.map (fun n => 1 - if nodeActiveBool l₂ n then w n.vid x else 0) :=
      List.map_congr_left (fun n _ => by rw [nodeActiveBool_perm hp n])
    rw [List.map_map, List.map_map]
    change (l₁.map (fun n => 1 - if nodeActiveBool l₁ n then w n.vid x else 0)).prod =
      (l₂.map (fun n => 1 - if nodeActiveBool l₂ n then w n.vid x else 0)).prod
    rw [hmap]
    exact (hp.map _).prod_eq

def evalOceanActive (ocean : CausalOcean) (w : VersionId → ℝ) : ℝ :=
  (ocean.nodes.map (fun n => if nodeActiveBool ocean.nodes n then w n.vid * n.payload else 0)).sum

def oceanOpenSink (ocean : CausalOcean) (w : VersionId → ℝ) : ℝ :=
  openSinkMass (ocean.nodes.map (fun n => if nodeActiveBool ocean.nodes n then w n.vid else 0))

theorem ocean_eval_perm_invariant {l₁ l₂ : List OceanNode} (hp : l₁.Perm l₂)
    (w : VersionId → ℝ) :
    evalOceanActive ⟨l₁⟩ w = evalOceanActive ⟨l₂⟩ w ∧
      oceanOpenSink ⟨l₁⟩ w = oceanOpenSink ⟨l₂⟩ w := by
  have h := parametric_ocean_eval_perm_invariant (X := Unit) (Out := ℝ) hp
    (fun v _ => v) (fun vid _ => w vid) ()
  simpa [evalOceanActive, evalParametricOcean, oceanOpenSink, parametricOpenSink, smul_eq_mul] using h

private theorem nodeActiveBool_setResidency {α : Type*} (nodes : List (HolonNode α))
    (target : VersionId) (tier : ResidencyTier) (n : HolonNode α) :
    nodeActiveBool (nodes.map (fun x => if x.vid = target then { x with residency := tier } else x))
      (if n.vid = target then { n with residency := tier } else n) =
      nodeActiveBool nodes n := by
  have hsup : (if n.vid = target then { n with residency := tier } else n).supersededBy = n.supersededBy := by
    by_cases h : n.vid = target <;> simp [h]
  have hepi : (if n.vid = target then { n with residency := tier } else n).epistemic.validTruth =
      n.epistemic.validTruth := by
    by_cases h : n.vid = target <;> simp [h]
  have hpar : (if n.vid = target then { n with residency := tier } else n).parents = n.parents := by
    by_cases h : n.vid = target <;> simp [h]
  have htrk : (if n.vid = target then { n with residency := tier } else n).trackingParents =
      n.trackingParents := by
    by_cases h : n.vid = target <;> simp [h]
  unfold nodeActiveBool
  rw [hsup, hepi, hpar, htrk]
  have hp1 : n.parents.all (fun p =>
      (nodes.map (fun x => if x.vid = target then { x with residency := tier } else x)).any
        (fun pn => decide (pn.vid = p) && pn.epistemic.validTruth)) =
      n.parents.all (fun p => nodes.any (fun pn => decide (pn.vid = p) && pn.epistemic.validTruth)) := by
    apply Bool.eq_iff_iff.mpr
    simp only [List.all_eq_true, List.any_eq_true, List.mem_map]
    constructor
    · intro h p hp
      rcases h p hp with ⟨pn', ⟨pn, hpnMem, rfl⟩, hcond⟩
      refine ⟨pn, hpnMem, ?_⟩
      by_cases hv : pn.vid = target <;> simpa [hv] using hcond
    · intro h p hp
      rcases h p hp with ⟨pn, hpnMem, hcond⟩
      refine ⟨if pn.vid = target then { pn with residency := tier } else pn, ⟨pn, hpnMem, rfl⟩, ?_⟩
      by_cases hv : pn.vid = target <;> simpa [hv] using hcond
  have hp2 : n.trackingParents.all (fun c =>
      (nodes.map (fun x => if x.vid = target then { x with residency := tier } else x)).any
        (fun pn => decide (pn.vid.cid = c) && pn.supersededBy.isNone && pn.epistemic.validTruth)) =
      n.trackingParents.all (fun c =>
        nodes.any (fun pn => decide (pn.vid.cid = c) && pn.supersededBy.isNone && pn.epistemic.validTruth)) := by
    apply Bool.eq_iff_iff.mpr
    simp only [List.all_eq_true, List.any_eq_true, List.mem_map]
    constructor
    · intro h c hc
      rcases h c hc with ⟨pn', ⟨pn, hpnMem, rfl⟩, hcond⟩
      refine ⟨pn, hpnMem, ?_⟩
      by_cases hv : pn.vid = target <;> simpa [hv] using hcond
    · intro h c hc
      rcases h c hc with ⟨pn, hpnMem, hcond⟩
      refine ⟨if pn.vid = target then { pn with residency := tier } else pn, ⟨pn, hpnMem, rfl⟩, ?_⟩
      by_cases hv : pn.vid = target <;> simpa [hv] using hcond
  rw [hp1, hp2]

/-- Residency invariance for operator-valued oceans (`hot ↔ warm ↔ cold` alters zero predictions). -/
theorem parametric_ocean_residency_invariant {α X Out : Type*} [AddCommMonoid Out] [Module ℝ Out]
    (ocean : ParametricOcean α) (target : VersionId) (tier : ResidencyTier)
    (evalPayload : α → X → Out) (w : VersionId → X → ℝ) (x : X) :
    evalParametricOcean (ocean.setResidency target tier) evalPayload w x =
      evalParametricOcean ocean evalPayload w x := by
  unfold evalParametricOcean ParametricOcean.setResidency
  rw [List.map_map]
  congr 1
  refine List.map_congr_left (fun n _ => ?_)
  dsimp only [Function.comp_def]
  rw [nodeActiveBool_setResidency]
  by_cases h : n.vid = target <;> simp [h]

theorem ocean_eval_residency_invariant (ocean : CausalOcean) (target : VersionId)
    (tier : ResidencyTier) (w : VersionId → ℝ) :
    evalOceanActive (ocean.setResidency target tier) w = evalOceanActive ocean w := by
  have h := parametric_ocean_residency_invariant (X := Unit) (Out := ℝ) ocean target tier
    (fun v _ => v) (fun vid _ => w vid) ()
  simpa [evalOceanActive, evalParametricOcean, smul_eq_mul] using h

/-- Falsified nodes cause exact zero perturbation to all active operator evaluations across the ocean. -/
theorem parametric_blocked_node_zero_perturbation {α X Out : Type*}
    [AddCommMonoid Out] [Module ℝ Out]
    (ocean : ParametricOcean α) (nBlocked : HolonNode α)
    (evalPayload : α → X → Out) (w : VersionId → X → ℝ) (x : X)
    (hfalsified : nBlocked.epistemic.validTruth = false) :
    evalParametricOcean (ocean.insertNode nBlocked) evalPayload w x =
      evalParametricOcean ocean evalPayload w x := by
  have hact_false : nodeActiveBool (nBlocked :: ocean.nodes) nBlocked = false := by
    simp [nodeActiveBool, hfalsified]
  have hact_old : ∀ m ∈ ocean.nodes,
      nodeActiveBool (nBlocked :: ocean.nodes) m = nodeActiveBool ocean.nodes m := by
    intro m _
    unfold nodeActiveBool
    have h1 : m.parents.all (fun p => (nBlocked :: ocean.nodes).any
        (fun pn => decide (pn.vid = p) && pn.epistemic.validTruth)) =
        m.parents.all (fun p => ocean.nodes.any
        (fun pn => decide (pn.vid = p) && pn.epistemic.validTruth)) := by
      apply Bool.eq_iff_iff.mpr
      simp only [List.all_eq_true, List.any_eq_true, List.mem_cons]
      constructor
      · intro h p hp
        rcases h p hp with ⟨pn, rfl | hmem, hcond⟩
        · simp [hfalsified] at hcond
        · exact ⟨pn, hmem, hcond⟩
      · intro h p hp
        rcases h p hp with ⟨pn, hmem, hcond⟩
        exact ⟨pn, Or.inr hmem, hcond⟩
    have h2 : m.trackingParents.all (fun c => (nBlocked :: ocean.nodes).any
        (fun pn => decide (pn.vid.cid = c) && pn.supersededBy.isNone && pn.epistemic.validTruth)) =
        m.trackingParents.all (fun c => ocean.nodes.any
        (fun pn => decide (pn.vid.cid = c) && pn.supersededBy.isNone && pn.epistemic.validTruth)) := by
      apply Bool.eq_iff_iff.mpr
      simp only [List.all_eq_true, List.any_eq_true, List.mem_cons]
      constructor
      · intro h c hc
        rcases h c hc with ⟨pn, rfl | hmem, hcond⟩
        · simp [hfalsified] at hcond
        · exact ⟨pn, hmem, hcond⟩
      · intro h c hc
        rcases h c hc with ⟨pn, hmem, hcond⟩
        exact ⟨pn, Or.inr hmem, hcond⟩
    rw [h1, h2]
  unfold evalParametricOcean ParametricOcean.insertNode
  rw [List.map_cons, List.sum_cons, hact_false]
  simp only [Bool.false_eq_true, ↓reduceIte, zero_add]
  congr 1
  exact List.map_congr_left (fun m hm => by rw [hact_old m hm])

theorem blocked_or_falsified_node_zero_perturbation (ocean : CausalOcean) (nBlocked : OceanNode)
    (w : VersionId → ℝ) (hfalsified : nBlocked.epistemic.validTruth = false) :
    evalOceanActive (ocean.insertNode nBlocked) w = evalOceanActive ocean w := by
  have h := parametric_blocked_node_zero_perturbation (X := Unit) (Out := ℝ) ocean nBlocked
    (fun v _ => v) (fun vid _ => w vid) () hfalsified
  simpa [evalOceanActive, evalParametricOcean, smul_eq_mul] using h

/-- `16351` Gap B witness: sharing a fixed physical slot across distinct rules makes zero-write on
inactive rules erase valid predictions (`3409 / 3420` polluted episodes). -/
structure SlotRule where
  slot : Fin 8
  val : ℝ
  active : Bool

def writeSlot (rules : List SlotRule) (s : Fin 8) : ℝ :=
  rules.foldl (fun acc r => if r.slot = s then (if r.active then r.val else 0) else acc) 0

theorem shared_slot_zero_write_obstruction :
    let r₁ : SlotRule := ⟨0, (1.5 : ℝ), true⟩
    let r₂ : SlotRule := ⟨0, (9.0 : ℝ), false⟩
    writeSlot [r₁] 0 ≠ 0 ∧ writeSlot [r₁, r₂] 0 = 0 := by
  simp [writeSlot]
  norm_num

/-! ## 4. Genuine Dual-Face EP Bridge (`Relational ↔ Continuous Nonlinear`) & Concept Crystallization -/

/-- Explicit role-and-polarity relational guard over `m` named semantic anchors. -/
structure RelationalGuard (m : ℕ) where
  posMask : Fin m → Bool
  negExclusionMask : Fin m → Bool
  agentIdx : Option (Fin m)
  patientIdx : Option (Fin m)
  polarity : Bool
  deriving DecidableEq

/-- Role sensitivity: swapping `agentIdx` and `patientIdx` when `a ≠ p` distinguishes `"A追B"` from `"B追A"`. -/
theorem relationalGuard_distinguishes_agent_patient {m : ℕ} (a p : Fin m) (hne : a ≠ p)
    (pos neg : Fin m → Bool) (pol : Bool) :
    (⟨pos, neg, some a, some p, pol⟩ : RelationalGuard m) ≠
      ⟨pos, neg, some p, some a, pol⟩ := by
  intro heq
  injection heq with _ _ ha _ _
  exact hne (Option.some.inj ha)

/-- Explicit Relational Process Face carrying typed guard + exact natural sufficient statistics
`relStats : Fin m → Fin k → ℝ` and precision counts `relCounts : Fin m → ℝ` over `m` explicit
concepts and `k` consequence dimensions. -/
@[ext]
structure RelationalLawFace (m k : ℕ) where
  guard : RelationalGuard m
  relCounts : Fin m → ℝ
  relStats : Fin m → Fin k → ℝ

/-- Continuous Nonlinear Operator Face over split Hilbert feature space
`AnchorSubspace (Fin m → ℝ) ⊕ DarkWaterSubspace (Fin dPerp → ℝ)`:
- `anchorCounts / anchorStats` act on the `m` crystallized relational features;
- `darkCounts / darkStats` act on `dPerp` continuous nonlinear features (`玄武深水`) capturing
  unnamed patterns straight from raw UTF-8 bytes and recurrent temporal state before crystallization! -/
@[ext]
structure ContinuousNonlinearFace (m dPerp k : ℕ) where
  guardHint : RelationalGuard m
  anchorCounts : Fin m → ℝ
  anchorStats : Fin m → Fin k → ℝ
  darkCounts : Fin dPerp → ℝ
  darkStats : Fin dPerp → Fin k → ℝ

/-- Canonical embedding `e : RelationalLawFace m k → ContinuousNonlinearFace m dPerp k`
injecting explicit relational knowledge into the continuous operator with zero dark-water bias. -/
def embedRelToCont {m dPerp k : ℕ} (r : RelationalLawFace m k) :
    ContinuousNonlinearFace m dPerp k where
  guardHint := r.guard
  anchorCounts := r.relCounts
  anchorStats := r.relStats
  darkCounts := fun _ => 0
  darkStats := fun _ _ => 0

/-- Canonical projection `p : ContinuousNonlinearFace m dPerp k → RelationalLawFace m k`
reading out the exact relational natural statistics on the semantic anchor subspace. -/
def projContToRel {m dPerp k : ℕ} (c : ContinuousNonlinearFace m dPerp k) :
    RelationalLawFace m k where
  guard := c.guardHint
  relCounts := c.anchorCounts
  relStats := c.anchorStats

/-- Exact EP retraction (`p ∘ e = id`): embedding an explicit relational law into the continuous
nonlinear operator and projecting back recovers the exact relational law without loss. -/
theorem rel_cont_ep_retract {m dPerp k : ℕ} (r : RelationalLawFace m k) :
    projContToRel (embedRelToCont (dPerp := dPerp) r) = r := by
  cases r
  rfl

/-- Natural-statistic revision on the Relational Process Face under responsibility weight `γ`. -/
def reviseRelFace {m k : ℕ} (r : RelationalLawFace m k)
    (φRel : Fin m → ℝ) (y : Fin k → ℝ) (γ : ℝ) : RelationalLawFace m k where
  guard := r.guard
  relCounts := fun i => r.relCounts i + γ * (φRel i * φRel i)
  relStats := fun i j => r.relStats i j + γ * (φRel i * y j)

/-- Natural-statistic revision on the Continuous Nonlinear Operator Face over joint feature
`(φRel, φDark)` gated by local chart responsibility `γ`. -/
def reviseContFace {m dPerp k : ℕ} (c : ContinuousNonlinearFace m dPerp k)
    (φRel : Fin m → ℝ) (φDark : Fin dPerp → ℝ) (y : Fin k → ℝ) (γ : ℝ) :
    ContinuousNonlinearFace m dPerp k where
  guardHint := c.guardHint
  anchorCounts := fun i => c.anchorCounts i + γ * (φRel i * φRel i)
  anchorStats := fun i j => c.anchorStats i j + γ * (φRel i * y j)
  darkCounts := fun u => c.darkCounts u + γ * (φDark u * φDark u)
  darkStats := fun u j => c.darkStats u j + γ * (φDark u * y j)

/-- Linear/nonlinear feature evaluation of Relational Face on anchor query `q : Fin m → ℝ`. -/
def evalRelFace {m k : ℕ} (r : RelationalLawFace m k) (q : Fin m → ℝ) (j : Fin k) : ℝ :=
  ∑ i : Fin m, q i * r.relStats i j

/-- Feature evaluation of Continuous Nonlinear Face on joint query `(qRel, qDark)`. -/
def evalContFace {m dPerp k : ℕ} (c : ContinuousNonlinearFace m dPerp k)
    (qRel : Fin m → ℝ) (qDark : Fin dPerp → ℝ) (j : Fin k) : ℝ :=
  (∑ i : Fin m, qRel i * c.anchorStats i j) + (∑ u : Fin dPerp, qDark u * c.darkStats u j)

/-- **Exact Dual-Face Transport–Revision Commutativity (`GPT §6` on Relational ↔ Continuous)**:
1. Revising in Continuous space and projecting via `projContToRel` equals projecting first and
   revising in Relational space (`p(Rev_cont(c, e)) = Rev_rel(p(c), e)`) — for ANY dark-water
   component `φDark`!
2. On all anchor queries `(q, 0)`, `embedRelToCont (reviseRelFace r φRel y γ)` and
   `reviseContFace (embedRelToCont r) φRel φDark y γ` produce **identical predictions**! -/
theorem rel_cont_transport_revision_commutes_exact {m dPerp k : ℕ}
    (c : ContinuousNonlinearFace m dPerp k) (r : RelationalLawFace m k)
    (φRel q : Fin m → ℝ) (φDark : Fin dPerp → ℝ) (y : Fin k → ℝ) (γ : ℝ) :
    projContToRel (reviseContFace c φRel φDark y γ) =
      reviseRelFace (projContToRel c) φRel y γ ∧
    (∀ j : Fin k,
      evalContFace (embedRelToCont (dPerp := dPerp) (reviseRelFace r φRel y γ)) q (fun _ => 0) j =
        evalContFace (reviseContFace (embedRelToCont (dPerp := dPerp) r) φRel φDark y γ)
          q (fun _ => 0) j) := by
  constructor
  · ext <;> rfl
  · intro j
    simp [evalContFace, embedRelToCont, reviseRelFace, reviseContFace]

/-- **Dark-Water Orthogonal Learning Isolation (`玄武深水不乱显象`)**:
Learning an unnamed sub-symbolic pattern purely in the nonlinear dark-water subspace (`φRel = 0`)
leaves all explicit relational statistics and anchor predictions **100% untouched**. -/
theorem dark_water_revision_preserves_relational_semantics {m dPerp k : ℕ}
    (c : ContinuousNonlinearFace m dPerp k)
    (φDark : Fin dPerp → ℝ) (y : Fin k → ℝ) (γ : ℝ) :
    projContToRel (reviseContFace c (fun _ => 0) φDark y γ) = projContToRel c := by
  ext i j <;> simp [projContToRel, reviseContFace]

/-- **Multi-Dimensional Orthogonal Basin Isolation**: when a holon's smooth scope responsibility
at evidence point `x_ev` is `γ = 0`, revising across all `m` anchor and `dPerp` nonlinear channels
leaves the entire multi-dimensional operator strictly unchanged. -/
theorem multidim_chart_revision_isolation {m dPerp k : ℕ}
    (c : ContinuousNonlinearFace m dPerp k)
    (φRel : Fin m → ℝ) (φDark : Fin dPerp → ℝ) (y : Fin k → ℝ) :
    reviseContFace c φRel φDark y 0 = c := by
  ext <;> simp [reviseContFace]

/-- Legacy scalar corollary preserved for downstream compatibility. -/
def localChartRevise (param : ℝ) (wLoc grad : ℝ) : ℝ :=
  param - wLoc * grad

theorem orthogonal_basin_revision_isolation (param grad : ℝ) :
    localChartRevise param 0 grad = param := by
  simp [localChartRevise]

/-- **Concept Crystallization (`凝水成象`, cross-type arity growth `m → m + 1`)**:
Promotes the last nonlinear dark-water feature channel from `Fin (dPerp + 1)` into a newly named
explicit relational concept in `Fin (m + 1)` (shrinking `dPerp + 1 → dPerp` and growing `m → m + 1`,
mirroring `V1E.addPortEdit`). -/
def crystallizeDarkChannel {m dPerp k : ℕ}
    (c : ContinuousNonlinearFace m (dPerp + 1) k) :
    ContinuousNonlinearFace (m + 1) dPerp k where
  guardHint := {
    posMask := Fin.snoc c.guardHint.posMask true
    negExclusionMask := Fin.snoc c.guardHint.negExclusionMask false
    agentIdx := c.guardHint.agentIdx.map Fin.castSucc
    patientIdx := c.guardHint.patientIdx.map Fin.castSucc
    polarity := c.guardHint.polarity
  }
  anchorCounts := Fin.snoc c.anchorCounts (c.darkCounts (Fin.last dPerp))
  anchorStats := fun i j =>
    Fin.snoc (α := fun _ => ℝ) (fun i₀ : Fin m => c.anchorStats i₀ j) (c.darkStats (Fin.last dPerp) j) i
  darkCounts := fun u => c.darkCounts u.castSucc
  darkStats := fun u j => c.darkStats u.castSucc j

/-- **Lossless Concept Crystallization Theorem**: promoting a discovered dark-water nonlinear
direction into an explicit relational symbol strictly doubles the Boolean relational concept space
(`2^m → 2^(m+1)`) while preserving **exact point-for-point operator predictions** across the entire
joint manifold! -/
theorem crystallizeDarkChannel_preserves_semantics_and_expands_concepts {m dPerp k : ℕ}
    (c : ContinuousNonlinearFace m (dPerp + 1) k)
    (qRel : Fin m → ℝ) (qDark : Fin (dPerp + 1) → ℝ) (j : Fin k) :
    let qRelNew : Fin (m + 1) → ℝ := Fin.snoc qRel (qDark (Fin.last dPerp))
    let qDarkRem : Fin dPerp → ℝ := fun u => qDark u.castSucc
    evalContFace (crystallizeDarkChannel c) qRelNew qDarkRem j =
      evalContFace c qRel qDark j ∧
    Fintype.card (Fin (m + 1) → Bool) = 2 * Fintype.card (Fin m → Bool) := by
  intro qRelNew qDarkRem
  constructor
  · unfold evalContFace crystallizeDarkChannel
    dsimp only [qRelNew, qDarkRem]
    rw [Fin.sum_univ_castSucc (n := m), Fin.sum_univ_castSucc (n := dPerp)]
    simp only [Fin.snoc_castSucc, Fin.snoc_last]
    ring
  · exact addPort_changes_type_card m

/-- General quantitative `CarrierBridge` for approximate representations (`≃_Q` defect bound). -/
structure PseudoMetricQ (D : Type*) where
  d : D → D → ℝ
  d_nonneg : ∀ x y, 0 ≤ d x y
  d_self : ∀ x, d x x = 0
  d_symm : ∀ x y, d x y = d y x
  d_triangle : ∀ x y z, d x z ≤ d x y + d y z

structure CarrierBridge (X₁ X₂ D E : Type*) where
  pm : PseudoMetricQ D
  ρ₁ : X₁ → D
  ρ₂ : X₂ → D
  T₁₂ : X₁ → X₂
  rev₁ : X₁ → E → X₁
  rev₂ : X₂ → E → X₂
  revD : D → E → D
  δ_trans : ℝ
  δ_rev1 : ℝ
  δ_rev2 : ℝ
  L : E → ℝ
  h_L_nonneg : ∀ e, 0 ≤ L e
  h_trans : ∀ r, pm.d (ρ₂ (T₁₂ r)) (ρ₁ r) ≤ δ_trans
  h_rev1 : ∀ r e, pm.d (ρ₁ (rev₁ r e)) (revD (ρ₁ r) e) ≤ δ_rev1
  h_rev2 : ∀ r' e, pm.d (ρ₂ (rev₂ r' e)) (revD (ρ₂ r') e) ≤ δ_rev2
  h_lipD : ∀ d₁ d₂ e, pm.d (revD d₁ e) (revD d₂ e) ≤ L e * pm.d d₁ d₂

theorem transport_revision_commutes_upto_defect {X₁ X₂ D E : Type*}
    (B : CarrierBridge X₁ X₂ D E) (r : X₁) (e : E) :
    B.pm.d (B.ρ₂ (B.T₁₂ (B.rev₁ r e))) (B.ρ₂ (B.rev₂ (B.T₁₂ r) e)) ≤
      (1 + B.L e) * B.δ_trans + B.δ_rev1 + B.δ_rev2 := by
  have h1 := B.h_trans (B.rev₁ r e)
  have h2 := B.h_rev1 r e
  have h3 := B.h_lipD (B.ρ₁ r) (B.ρ₂ (B.T₁₂ r)) e
  have h4 := B.h_rev2 (B.T₁₂ r) e
  have h3' : B.pm.d (B.revD (B.ρ₁ r) e) (B.revD (B.ρ₂ (B.T₁₂ r)) e) ≤ B.L e * B.δ_trans := by
    refine le_trans h3 (mul_le_mul_of_nonneg_left ?_ (B.h_L_nonneg e))
    rw [B.pm.d_symm]
    exact B.h_trans r
  have h4' : B.pm.d (B.revD (B.ρ₂ (B.T₁₂ r)) e) (B.ρ₂ (B.rev₂ (B.T₁₂ r) e)) ≤ B.δ_rev2 := by
    rw [B.pm.d_symm]
    exact h4
  have ht1 := B.pm.d_triangle (B.ρ₂ (B.T₁₂ (B.rev₁ r e))) (B.ρ₁ (B.rev₁ r e))
    (B.ρ₂ (B.rev₂ (B.T₁₂ r) e))
  have ht2 := B.pm.d_triangle (B.ρ₁ (B.rev₁ r e)) (B.revD (B.ρ₁ r) e)
    (B.ρ₂ (B.rev₂ (B.T₁₂ r) e))
  have ht3 := B.pm.d_triangle (B.revD (B.ρ₁ r) e) (B.revD (B.ρ₂ (B.T₁₂ r)) e)
    (B.ρ₂ (B.rev₂ (B.T₁₂ r) e))
  linarith

theorem exact_sufficient_bridge_commutes_identically {X₁ X₂ D E : Type*}
    (B : CarrierBridge X₁ X₂ D E)
    (ht : B.δ_trans = 0) (hr1 : B.δ_rev1 = 0) (hr2 : B.δ_rev2 = 0)
    (r : X₁) (e : E) :
    B.pm.d (B.ρ₂ (B.T₁₂ (B.rev₁ r e))) (B.ρ₂ (B.rev₂ (B.T₁₂ r) e)) = 0 := by
  have hle := transport_revision_commutes_upto_defect B r e
  rw [ht, hr1, hr2] at hle
  simp only [mul_zero, add_zero] at hle
  exact le_antisymm hle (B.pm.d_nonneg _ _)

theorem exact_conjugate_transport_revision_commutes
    (p m w y : ℝ) (hp : 0 < p) (hw : 0 ≤ w) :
    let T12 : ℝ × ℝ → ℝ × ℝ := fun pm => (pm.1, pm.1 * pm.2)
    let revMean : ℝ × ℝ → ℝ × ℝ → ℝ × ℝ :=
      fun pm ey => (pm.1 + ey.1, (pm.1 * pm.2 + ey.1 * ey.2) / (pm.1 + ey.1))
    let revNat : ℝ × ℝ → ℝ × ℝ → ℝ × ℝ :=
      fun pη ey => (pη.1 + ey.1, pη.2 + ey.1 * ey.2)
    T12 (revMean (p, m) (w, y)) = revNat (T12 (p, m)) (w, y) := by
  have hden : p + w ≠ 0 := by linarith
  dsimp only
  ext <;> simp only []
  field_simp [hden]

/-! ## 5. Causal-Hierarchy Source Arbitration (`BlockA` Observational vs Interventional Shield) -/

/-- Causal-hierarchy-gated update weight: passive `observational` claims cannot overwrite a
higher-rank `interventional` or `counterfactual` holon (`ValidationLevel.rank ev < holon.rank → 0`),
grounded directly in `BlockA.obs_eq_not_implies_do_eq`. -/
def causalHierarchyGate (holonLevel evLevel : ValidationLevel) (rawWeight : ℝ) : ℝ :=
  if evLevel.rank < holonLevel.rank then 0 else rawWeight

/-- **Interventional Shield Theorem**: an interventional or counterfactual holon (e.g. Mother's
direct answer on an exception) suffers **exact zero overwrite** from conflicting passive observational
streams (e.g. an over-generalizing book), while remaining 100% plastic to new interventional or
counterfactual evidence! -/
theorem interventional_holon_immune_to_observational_mislabel {m dPerp k : ℕ}
    (c : ContinuousNonlinearFace m dPerp k)
    (φRel : Fin m → ℝ) (φDark : Fin dPerp → ℝ) (yWrong : Fin k → ℝ) (γ : ℝ) :
    reviseContFace c φRel φDark yWrong
      (causalHierarchyGate .interventional .observational γ) = c ∧
    causalHierarchyGate .interventional .interventional γ = γ ∧
    (∃ (M₁ M₂ : TwoVarSCM Bool Bool Bool) (μ : NoiseDist Bool),
      (∀ z, marg μ M₁.obsProcess () z = marg μ M₂.obsProcess () z) ∧
      ∃ x y, marg μ M₁.doYProcess x y ≠ marg μ M₂.doYProcess x y) := by
  refine ⟨?_, rfl, ?_⟩
  · simp only [causalHierarchyGate, ValidationLevel.rank, Nat.zero_lt_one, ↓reduceIte]
    exact multidim_chart_revision_isolation c φRel φDark yWrong
  · have hobs := obs_eq_not_implies_do_eq
    exact ⟨⟨fun u => u, fun x _ => x⟩, ⟨fun u => u, fun _ u => u⟩,
      NoiseDist.uniformBool, hobs.1, false, true, hobs.2⟩

end CGB.GenerativeCausalDomain.KanLi
