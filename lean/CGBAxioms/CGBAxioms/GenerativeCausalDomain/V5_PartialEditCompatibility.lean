import CGBAxioms.GenerativeCausalDomain.V5_ApproximationTower
import CGBAxioms.GenerativeCausalDomain.V1E_CrossTypeAndNonFlatChange

/-! V1E's abstract typed edits are instantiated by the exact ordered partial
arrows used by the recursive construction. Type-changing statistical
transport is the V4 operation, not a newly chosen edit semantics. -/
noncomputable section
open OmegaCompletePartialOrder
open scoped ENNReal
namespace CGB.GenerativeCausalDomain.MixedRecursiveDomain
open OrderedPartiality RandomizedExpectation GeneratedOmegaQBS
local instance v5EditLiftCPO (X : Type*) [OmegaCompletePartialOrder X] :
    OmegaCompletePartialOrder (WithBot X) := orderedWithBotCPO X
local instance v5EditScalarCPO : OmegaCompletePartialOrder ℝ≥0∞ := scalarCPO
local instance v5EditCarrierCPO {A : Type*} [OmegaCompletePartialOrder A] (s : Set (ℝ → A)) :
    OmegaCompletePartialOrder (Carrier s) := carrierCPO s

universe u
abbrev SemanticEdit (X Y : Obj.{u}) := OmegaQBSHom X.space (liftOrdered Y.space)

def editApply {X Y : Obj.{u}} (f : SemanticEdit X Y) (x : X.A)
    (hx : f.toHom x ≠ ⊥) : Y.A := (f.toHom x).unbot hx

@[simp] theorem editApply_coe {X Y : Obj.{u}} (f : SemanticEdit X Y) (x : X.A)
    (hx : f.toHom x ≠ ⊥) : (editApply f x hx : WithBot Y.A) = f.toHom x :=
  WithBot.coe_unbot _ _

def semanticEditCategory : TypedEditCategory Obj.{u} where
  Carrier X := X.A
  Edit := SemanticEdit
  Valid f x := f.toHom x ≠ ⊥
  idEdit X := pureHom X.space
  compEdit f g := (bindHom g).comp f
  apply := editApply
  valid_id X x := WithBot.coe_ne_bot
  apply_id X x := rfl
  valid_comp f g x h₁ h₂ := by
    change bindLift (f.toHom x) g.toHom ≠ ⊥
    rw [← editApply_coe f x h₁]
    exact h₂
  apply_comp f g x h₁ h₂ := by
    apply WithBot.coe_injective
    rw [editApply_coe, editApply_coe]
    change bindLift (f.toHom x) g.toHom = g.toHom (editApply f x h₁)
    rw [← editApply_coe f x h₁]
    rfl
  comp_id_left e := omegaKleisli_left e
  comp_id_right e := by
    rw [omegaKleisli_right]
    apply OmegaQBSHom.ext
    intro x
    rfl
  comp_assoc e₁ e₂ e₃ := by
    apply OmegaQBSHom.ext
    intro x
    exact bindLift_assoc (e₁.toHom x) e₂.toHom e₃.toHom

def statisticalObj (X : Obj.{u}) : Obj.{u} :=
  ⟨_, inferInstance, statisticalSpace X.space⟩

theorem statisticalPartialMap_id (X : Obj.{u}) :
    statisticalPartialMap (pureHom X.space) = OmegaQBSHom.id (statisticalSpace X.space) := by
  have he : (pureHom X.space).comp (OmegaQBSHom.id X.space) = pureHom X.space := by
    apply OmegaQBSHom.ext
    intro x
    rfl
  rw [← he, statisticalPartialMap_total, statisticalMap_id]

/-- V1E transport for every ordered partial cross-type ωQBS edit: use
Dirac on values; the lift into T is defined even when the original arrow
fails on part of its input. Undefined cases contribute zero mass. -/
def statisticalEditFunctor : TypedEditFunctor semanticEditCategory.{u} semanticEditCategory.{u} where
  mapObj := statisticalObj
  mapVal {X} := (statisticalUnit X.space).toHom
  mapEdit {X Y} f := (pureHom (statisticalObj Y).space).comp (statisticalPartialMap f)
  map_id X := by
    change (pureHom (statisticalObj X).space).comp (statisticalPartialMap (pureHom X.space)) = _
    rw [statisticalPartialMap_id X]
    apply OmegaQBSHom.ext
    intro p
    rfl
  map_comp {X Y Z} f g := by
    apply OmegaQBSHom.ext
    intro p
    have h := congrArg (fun k : OmegaQBSHom (statisticalObj X).space (statisticalObj Z).space =>
        (k.toHom p : WithBot (statisticalObj Z).A)) (statisticalPartialMap_comp f g)
    exact h
  map_valid f x h := WithBot.coe_ne_bot
  transport_law {X Y} f x hx := by
    change (statisticalUnit Y.space).toHom (editApply f x hx) =
      (statisticalPartialMap f).toHom ((statisticalUnit X.space).toHom x)
    have he := congrArg (fun k : OmegaQBSHom X.space (statisticalSpace Y.space) => k.toHom x)
      (statisticalExtend_left ((partialToStatistical Y.space).comp f))
    change (statisticalPartialMap f).toHom ((statisticalUnit X.space).toHom x) =
      (partialToStatistical Y.space).toHom (f.toHom x) at he
    rw [he, ← editApply_coe f x hx]
    rfl

/-- An arbitrary (possibly nonlinear) loss on posterior test expectation
pulls back through the original partial edit kernel. The two worlds may
be any pair of distributions, and no linearity of the loss is presumed. -/
theorem statistical_edit_loss_difference {X Y : Obj.{u}} (f : SemanticEdit X Y)
    (w : OmegaQBSHom Y.space scalar) (L : ℝ≥0∞ → ℝ)
    (p q : StatisticalCarrier X.space) :
    L (((statisticalPartialMap f).toHom q).val.toHom w) -
      L (((statisticalPartialMap f).toHom p).val.toHom w) =
      L (q.val.toHom ((ExpectationCarrier.testPull
        ((statisticalInclusion Y.space).comp ((partialToStatistical Y.space).comp f))).toHom w)) -
      L (p.val.toHom ((ExpectationCarrier.testPull
        ((statisticalInclusion Y.space).comp ((partialToStatistical Y.space).comp f))).toHom w)) := rfl

end CGB.GenerativeCausalDomain.MixedRecursiveDomain
