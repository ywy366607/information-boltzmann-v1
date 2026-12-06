import CGBAxioms.GenerativeCausalDomain.V5_RecursiveChangeCompatibility

/-! The type equation, normalized and unnormalized probability, partiality,
and change transport all use the same carriers and inverse morphisms. -/
noncomputable section
open OmegaCompletePartialOrder
open scoped ENNReal
namespace CGB.GenerativeCausalDomain.MixedRecursiveDomain
open OrderedPartiality RandomizedExpectation GeneratedOmegaQBS
local instance v5UnifiedLiftCPO (X : Type*) [OmegaCompletePartialOrder X] :
    OmegaCompletePartialOrder (WithBot X) := orderedWithBotCPO X
local instance v5UnifiedScalarCPO : OmegaCompletePartialOrder ℝ≥0∞ := scalarCPO
local instance v5UnifiedGeneratedCPO {A : Type*} [OmegaCompletePartialOrder A] (s : Set (ℝ → A)) :
    OmegaCompletePartialOrder (Carrier s) := carrierCPO s
local instance v5UnifiedNormalizedCPO {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :
    OmegaCompletePartialOrder (NormalizedCarrier oX) := normalizedCPO oX

universe u
variable (B : Obj.{u})

abbrev recursiveObj : Obj.{u} := ⟨Domain B, inferInstance, domainSpace B⟩
abbrev generatorObj : Obj.{u} := next B (recursiveObj B)

def foldEdit : SemanticEdit (generatorObj B) (recursiveObj B) :=
  (pureHom (domainSpace B)).comp (fold B)

def unfoldEdit : SemanticEdit (recursiveObj B) (generatorObj B) :=
  (pureHom (generatedDomainSpace B)).comp (unfoldDomain B)

theorem fold_unfold_edit :
    semanticEditCategory.compEdit (unfoldEdit B) (foldEdit B) =
      semanticEditCategory.idEdit (recursiveObj B) := by
  apply OmegaQBSHom.ext
  intro x
  have h := congrArg (fun f : OmegaQBSHom (domainSpace B) (domainSpace B) => f.toHom x)
    (fold_unfold B)
  exact congrArg (fun z : Domain B => (z : WithBot (Domain B))) h

theorem unfold_fold_edit :
    semanticEditCategory.compEdit (foldEdit B) (unfoldEdit B) =
      semanticEditCategory.idEdit (generatorObj B) := by
  apply OmegaQBSHom.ext
  intro x
  have h := congrArg (fun f : OmegaQBSHom (generatedDomainSpace B)
    (generatedDomainSpace B) => f.toHom x) (unfold_fold B)
  exact congrArg (pureHom (generatedDomainSpace B)).toHom h

theorem statistical_fold_unfold :
    (statisticalMap (fold B)).comp (statisticalMap (unfoldDomain B)) =
      OmegaQBSHom.id (statisticalSpace (domainSpace B)) := by
  rw [← statisticalMap_comp, fold_unfold, statisticalMap_id]

theorem statistical_unfold_fold :
    (statisticalMap (unfoldDomain B)).comp (statisticalMap (fold B)) =
      OmegaQBSHom.id (statisticalSpace (generatedDomainSpace B)) := by
  rw [← statisticalMap_comp, unfold_fold, statisticalMap_id]

theorem normalized_fold_unfold :
    (normalizedMap (fold B)).comp (normalizedMap (unfoldDomain B)) =
      OmegaQBSHom.id (normalizedSpace (domainSpace B)) := by
  rw [← normalizedMap_comp, fold_unfold, normalizedMap_id]

theorem normalized_unfold_fold :
    (normalizedMap (unfoldDomain B)).comp (normalizedMap (fold B)) =
      OmegaQBSHom.id (normalizedSpace (generatedDomainSpace B)) := by
  rw [← normalizedMap_comp, unfold_fold, normalizedMap_id]

/-- Folding a statistical computation after arbitrary V4 bind is the same as
folding its continuation before bind, on the very same statistical carrier. -/
theorem statistical_fold_bind {X : Type*} [OmegaCompletePartialOrder X] {oX : OmegaQBS X}
    (k : OmegaQBSHom oX (statisticalSpace (generatedDomainSpace B))) :
    (statisticalMap (fold B)).comp (statisticalExtend k) =
      statisticalExtend ((statisticalMap (fold B)).comp k) := by
  rw [statisticalMap_as_extend, statisticalExtend_assoc]

theorem normalized_fold_bind {X : Type*} [OmegaCompletePartialOrder X] {oX : OmegaQBS X}
    (k : OmegaQBSHom oX (normalizedSpace (generatedDomainSpace B))) :
    (normalizedMap (fold B)).comp (normalizedExtend k) =
      normalizedExtend ((normalizedMap (fold B)).comp k) := by
  rw [normalizedMap_as_extend, normalizedExtend_assoc]

theorem statistical_fold_partial :
    statisticalPartialMap (foldEdit B) = statisticalMap (fold B) :=
  statisticalPartialMap_total (fold B)

theorem statistical_unfold_partial :
    statisticalPartialMap (unfoldEdit B) = statisticalMap (unfoldDomain B) :=
  statisticalPartialMap_total (unfoldDomain B)

theorem actual_xor_change_survives_fold :
    ∃ x : WithBot (Domain (groundObj OmegaQBSChangeAction.discreteXor)),
      (recursiveGroundAction OmegaQBSChangeAction.discreteXor).toAction.act x true ≠ x :=
  recursiveGroundAction_nontrivial OmegaQBSChangeAction.discreteXor false true (by change true ≠ false; decide)

end CGB.GenerativeCausalDomain.MixedRecursiveDomain
