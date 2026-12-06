import CGBAxioms.GenerativeCausalDomain.V5_MixedGenerator
import CGBAxioms.GenerativeCausalDomain.V4_StatisticalBind

/-! Tensorial strength on the actual generated T and mass-one P objects. -/
noncomputable section
open OmegaCompletePartialOrder MeasureTheory
open scoped ENNReal Classical
namespace CGB.GenerativeCausalDomain.RandomizedExpectation
open OmegaQBS OrderedPartiality GeneratedOmegaQBS
local instance tpWeightCPO : OmegaCompletePartialOrder ℝ≥0∞ := scalarCPO
local instance tpLiftCPO (A : Type*) [OmegaCompletePartialOrder A] :
    OmegaCompletePartialOrder (WithBot A) := orderedWithBotCPO A
local instance tpCarrierCPO {A : Type*} [OmegaCompletePartialOrder A] (s : Set (ℝ → A)) :
    OmegaCompletePartialOrder (Carrier s) := carrierCPO s
local instance tpNormalizedCPO {A : Type*} [OmegaCompletePartialOrder A] (oA : OmegaQBS A) :
    OmegaCompletePartialOrder (NormalizedCarrier oA) := normalizedCPO oA

variable {X Y Z : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
  [OmegaCompletePartialOrder Z]

def constantArrow (oX : OmegaQBS X) (oY : OmegaQBS Y) (y : Y) : OmegaQBSHom oX oY where
  toHom := {
    toFun := fun _ => y
    monotone' := fun _ _ _ => le_rfl
    map_ωSup' := by
      intro c
      let d : Chain Y := ⟨fun _ => y, fun _ _ _ => le_rfl⟩
      change y = ωSup d
      exact le_antisymm (le_ωSup d 0) (ωSup_le d _ fun _ => le_rfl) }
  map_mem _ := oY.const y

def swapArrow (oX : OmegaQBS X) (oY : OmegaQBS Y) : OmegaQBSHom (oX.prod oY) (oY.prod oX) :=
  omegaQbsPair (omegaQbsSnd oX oY) (omegaQbsFst oX oY)

def leftSection (oX : OmegaQBS X) (oY : OmegaQBS Y) (x : X) :
    OmegaQBSHom oY (oX.prod oY) :=
  (omegaQbsCurryEquiv oX oY (oX.prod oY) (OmegaQBSHom.id _)).toHom x

def rightSection (oX : OmegaQBS X) (oY : OmegaQBS Y) (y : Y) :
    OmegaQBSHom oX (oX.prod oY) :=
  (swapArrow oY oX).comp (leftSection oY oX y)

variable (oX : OmegaQBS X) (oY : OmegaQBS Y)

/-- The test section is created by Cartesian closure before integration;
in particular its dependence on the parameter is genuinely admissible. -/
def strengthTest :
    OmegaQBSHom (oX.prod (Tests (oX.prod oY))) (Tests oY) :=
  let xw := oX.prod (Tests (oX.prod oY))
  let pr := omegaQbsFst xw oY
  let x := (omegaQbsFst oX (Tests (oX.prod oY))).comp pr
  let w := (omegaQbsSnd oX (Tests (oX.prod oY))).comp pr
  let y := omegaQbsSnd xw oY
  omegaQbsCurryEquiv xw oY scalar
    ((omegaQbsEval (oX.prod oY) scalar).comp (omegaQbsPair w (omegaQbsPair x y)))

def ambientStrength : OmegaQBSHom (oX.prod (J oY)) (J (oX.prod oY)) :=
  let xp := oX.prod (J oY)
  let pr := omegaQbsFst xp (Tests (oX.prod oY))
  let x := (omegaQbsFst oX (J oY)).comp pr
  let p := (omegaQbsSnd oX (J oY)).comp pr
  let w := omegaQbsSnd xp (Tests (oX.prod oY))
  omegaQbsCurryEquiv xp (Tests (oX.prod oY)) scalar
    ((omegaQbsEval (Tests oY) scalar).comp
      (omegaQbsPair p ((strengthTest oX oY).comp (omegaQbsPair x w))))

theorem ambientStrength_eq (x : X) (p : OmegaQBSHom (Tests oY) scalar) :
    (ambientStrength oX oY).toHom (x,p) = (jMap (leftSection oX oY x)).toHom p := by
  apply OmegaQBSHom.ext
  intro w
  apply congrArg p.toHom
  apply OmegaQBSHom.ext
  intro y
  rfl

/-- At seed level use the same partial pairing as the recursive generator;
the deterministic input is total, so the random source's failure is retained. -/
theorem strengthSeeds {a : ℝ → X} (ha : a ∈ oX.M)
    {b : ℝ → OmegaQBSHom (Tests oY) scalar} (hb : b ∈ statisticalSeeds oY) :
    (fun r => (ambientStrength oX oY).toHom (a r,b r)) ∈ statisticalSeeds (oX.prod oY) := by
  obtain ⟨u,hu,rfl⟩ := hb
  let v : ℝ → ℝ → WithBot (X × Y) := fun r t =>
    (PartialSemanticEP.liftPair oX oY).toHom ((a r : WithBot X),(u r).toHom t)
  have hv (φ ψ : ℝ → ℝ) (hφ : Measurable φ) (hψ : Measurable ψ) :
      (fun r => v (φ r) (ψ r)) ∈ (liftOrdered (oX.prod oY)).M := by
    have hx := (pureHom oX).map_mem (oX.reparam ha hφ)
    have hy := hu φ ψ hφ hψ
    exact (PartialSemanticEP.liftPair oX oY).map_mem ⟨hx,hy⟩
  refine ⟨randomizationPlotOfJoint (oX.prod oY) v hv,
    randomizationPlotOfJoint_mem (oX.prod oY) v hv,?_⟩
  funext r
  rw [ambientStrength_eq]
  have he : randomizationPlotOfJoint (oX.prod oY) v hv r =
      (rMap (leftSection oX oY (a r))).toHom (u r) := by
    apply OmegaQBSHom.ext
    intro t
    change v r t = (mapHom (leftSection oX oY (a r))).toHom ((u r).toHom t)
    unfold v
    rw [PartialSemanticEP.liftPair_eval]
    cases (u r).toHom t <;> rfl
  change _ = (expectationHom (oX.prod oY)).toHom (randomizationPlotOfJoint (oX.prod oY) v hv r)
  rw [he]
  exact (congrArg (fun f => f.toHom (u r)) (expectation_natural (leftSection oX oY (a r)))).symm

theorem strengthGenerated {a : ℝ → X} (ha : a ∈ oX.M)
    {b : ℝ → OmegaQBSHom (Tests oY) scalar} (hb : b ∈ generated (statisticalSeeds oY)) :
    (fun r => (ambientStrength oX oY).toHom (a r,b r)) ∈ generated (statisticalSeeds (oX.prod oY)) := by
  let W : Set (ℝ → OmegaQBSHom (Tests oY) scalar) := {b | (fun r =>
    (ambientStrength oX oY).toHom (a r,b r)) ∈ generated (statisticalSeeds (oX.prod oY))}
  have hW : SupClosed W := by
    intro c hm hc
    let d (r : ℝ) : Chain (X × OmegaQBSHom (Tests oY) scalar) :=
      ⟨fun n => (a r,c n r),fun i j hij => ⟨le_rfl,hm r hij⟩⟩
    have he (r : ℝ) : ωSup (d r) = (a r,ωSup (⟨fun n => c n r,hm r⟩ : Chain _)) := by
      apply Prod.ext
      · let z := (d r).map OrderHom.fst
        exact le_antisymm (ωSup_le z _ (fun _ => le_rfl)) (le_ωSup z 0)
      · rfl
    change (fun r => (ambientStrength oX oY).toHom
      (a r,ωSup (⟨fun n => c n r,hm r⟩ : Chain _))) ∈ generated (statisticalSeeds (oX.prod oY))
    simp_rw [← he]
    have h (r : ℝ) := (ambientStrength oX oY).toHom.map_ωSup' (d r)
    change (fun r => (ambientStrength oX oY).toHom.toFun (ωSup (d r))) ∈ generated (statisticalSeeds (oX.prod oY))
    simp_rw [h]
    exact (closed _).sup _ _ hc
  rw [statisticalPlot_density] at hb
  exact hb W hW (fun _ h => seed_mem (strengthSeeds oX oY ha h))

def statisticalStrength :
    OmegaQBSHom (oX.prod (statisticalSpace oY)) (statisticalSpace (oX.prod oY)) where
  toHom := {
    toFun := fun (x,p) => (statisticalMap (leftSection oX oY x)).toHom p
    monotone' := by
      intro a b h
      change (jMap (leftSection oX oY a.1)).toHom a.2.val ≤
        (jMap (leftSection oX oY b.1)).toHom b.2.val
      rw [← ambientStrength_eq, ← ambientStrength_eq]
      exact (ambientStrength oX oY).toHom.monotone ⟨h.1,h.2⟩
    map_ωSup' := by
      intro c
      apply Subtype.ext
      let f : (X × StatisticalCarrier oY) →o (X × OmegaQBSHom (Tests oY) scalar) :=
        ⟨fun a => (a.1,a.2.val),fun _ _ h => ⟨h.1,h.2⟩⟩
      have h := (ambientStrength oX oY).toHom.map_ωSup' (c.map f)
      change (jMap (leftSection oX oY (ωSup c).1)).toHom (ωSup c).2.val =
        ωSup (⟨fun n => (jMap (leftSection oX oY (c n).1)).toHom (c n).2.val, _⟩ :
          Chain (OmegaQBSHom (Tests (oX.prod oY)) scalar))
      change (ambientStrength oX oY).toHom (ωSup (c.map f)) = _ at h
      change (ambientStrength oX oY).toHom ((ωSup c).1,(ωSup c).2.val) = _ at h
      rw [ambientStrength_eq] at h
      refine h.trans (congrArg (fun d : Chain (OmegaQBSHom (Tests (oX.prod oY)) scalar) => ωSup d) ?_)
      apply Chain.ext
      funext n
      exact ambientStrength_eq oX oY (c n).1 (c n).2.val }
  map_mem {a} ha := by
    change (fun r => (jMap (leftSection oX oY (a r).1)).toHom (a r).2.val) ∈ generated (statisticalSeeds (oX.prod oY))
    simp_rw [← ambientStrength_eq]
    exact strengthGenerated oX oY ha.1 ha.2

def normalizedStrength :
    OmegaQBSHom (oX.prod (normalizedSpace oY)) (normalizedSpace (oX.prod oY)) :=
  let f := (statisticalStrength oX oY).comp (omegaQbsPair
    (omegaQbsFst oX (normalizedSpace oY))
    ((normalizedInclusion oY).comp (omegaQbsSnd oX (normalizedSpace oY))))
  { toHom := {
      toFun := fun a => ⟨f.toHom a,
        (jMap_preserves_mass (leftSection oX oY a.1) a.2.val.val).trans a.2.property⟩
      monotone' := fun _ _ h => f.toHom.monotone h
      map_ωSup' := by
        intro c
        apply Subtype.ext
        exact f.toHom.map_ωSup' c }
    map_mem h := f.map_mem h }

end CGB.GenerativeCausalDomain.RandomizedExpectation
