import CGBAxioms.GenerativeCausalDomain.V5_MixedGenerator
import CGBAxioms.GenerativeCausalDomain.V4_RecursiveLimitBridge

noncomputable section
open OmegaCompletePartialOrder
open scoped ENNReal
namespace CGB.GenerativeCausalDomain
namespace PartialSemanticEP
open OrderedPartiality RandomizedExpectation GeneratedOmegaQBS
local instance : OmegaCompletePartialOrder ℝ≥0∞ := scalarCPO
local instance (X : Type*) [OmegaCompletePartialOrder X] :
    OmegaCompletePartialOrder (WithBot X) := orderedWithBotCPO X
local instance {A : Type*} [OmegaCompletePartialOrder A] (s : Set (ℝ → A)) :
    OmegaCompletePartialOrder (Carrier s) := carrierCPO s

variable {X Y Z B : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
  [OmegaCompletePartialOrder Z] [OmegaCompletePartialOrder B]
  {oX : OmegaQBS X} {oY : OmegaQBS Y} {oZ : OmegaQBS Z}

theorem eq_of_e_eq {E F : PartialSemanticEP oX oY} (h : E.e = F.e) : E = F := by
  have h' : E.toLifted.e = F.toLifted.e := congrArg (fun f => mapHom f) h
  have hp : E.p = F.p := by
    apply OmegaQBSHom.ext
    intro y
    change E.toLifted.p.toHom (y : WithBot Y) = F.toLifted.p.toHom (y : WithBot Y)
    apply le_antisymm
    · apply (F.toLifted.adjunction _ _).mp
      rw [← h']
      exact E.toLifted.deflate _
    · apply (E.toLifted.adjunction _ _).mp
      rw [h']
      exact F.toLifted.deflate _
  cases E
  cases F
  cases h
  cases hp
  rfl

theorem total_eq_of_e_eq {E F : OmegaSemanticEP oX oY} (h : E.e = F.e) : E = F := by
  have hp : E.p = F.p := by
    apply OmegaQBSHom.ext
    intro y
    exact le_antisymm ((F.adjunction _ _).mp (h ▸ E.deflate y))
      ((E.adjunction _ _).mp (h.symm ▸ F.deflate y))
  cases E
  cases F
  cases h
  cases hp
  rfl

@[simp] theorem toLifted_id (oX : OmegaQBS X) :
    (id oX).toLifted = OmegaSemanticEP.id _ := by
  apply total_eq_of_e_eq
  exact mapHom_id oX

theorem toLifted_comp (F : PartialSemanticEP oY oZ) (E : PartialSemanticEP oX oY) :
    (F.comp E).toLifted = E.toLifted.comp F.toLifted := by
  apply total_eq_of_e_eq
  exact mapHom_comp F.e E.e

theorem statisticalMap_zero (f : OmegaQBSHom oX oY) :
    (statisticalMap f).toHom (statisticalZero oX) = statisticalZero oY := by
  rw [statisticalMap_as_extend, statisticalExtend_zero]

theorem statisticalExponential_e_eval (E : PartialSemanticEP oX oY)
    (f : OmegaQBSHom oX (statisticalSpace oX)) (y : Y) :
    (E.statisticalExponential.e.toHom f).toHom y =
      (statisticalMap E.e).toHom
        (WithBot.recBotCoe (C := fun _ => StatisticalCarrier oX) (statisticalZero oX)
          (fun x => f.toHom x) (E.p.toHom y)) := by
  change (statisticalMap E.e).toHom
    (((prePartial (statisticalSpace oX) (statisticalZero oX) (statisticalZero_le oX) E.p).toHom f).toHom y) = _
  rw [prePartial_eval]

theorem statisticalExponential_id_e (oX : OmegaQBS X) :
    (id oX).statisticalExponential.e = OmegaQBSHom.id _ := by
  apply OmegaQBSHom.ext
  intro f
  apply OmegaQBSHom.ext
  intro x
  rw [statisticalExponential_e_eval]
  change (statisticalMap (OmegaQBSHom.id oX)).toHom (f.toHom x) = f.toHom x
  rw [statisticalMap_id]
  rfl

theorem statisticalExponential_comp_e (F : PartialSemanticEP oY oZ) (E : PartialSemanticEP oX oY) :
    (F.comp E).statisticalExponential.e = F.statisticalExponential.e.comp E.statisticalExponential.e := by
  apply OmegaQBSHom.ext
  intro f
  apply OmegaQBSHom.ext
  intro z
  change ((F.comp E).statisticalExponential.e.toHom f).toHom z =
    (F.statisticalExponential.e.toHom (E.statisticalExponential.e.toHom f)).toHom z
  rw [statisticalExponential_e_eval, statisticalExponential_e_eval]
  change (statisticalMap (F.e.comp E.e)).toHom
      (WithBot.recBotCoe (C := fun _ => StatisticalCarrier oX) (statisticalZero oX)
        (fun x => f.toHom x) (bindLift (F.p.toHom z) E.p.toHom)) = _
  rw [statisticalMap_comp]
  generalize F.p.toHom z = a
  cases a with
  | bot =>
    change (statisticalMap F.e).toHom ((statisticalMap E.e).toHom (statisticalZero oX)) =
      (statisticalMap F.e).toHom (statisticalZero oY)
    rw [statisticalMap_zero E.e]
  | coe y =>
    change (statisticalMap F.e).toHom ((statisticalMap E.e).toHom
      (WithBot.recBotCoe (C := fun _ => StatisticalCarrier oX) (statisticalZero oX)
        (fun x => f.toHom x) (E.p.toHom y))) =
      (statisticalMap F.e).toHom ((E.statisticalExponential.e.toHom f).toHom y)
    rw [statisticalExponential_e_eval]

theorem generated_id (oB : OmegaQBS B) (oX : OmegaQBS X) :
    generatedEP oB (id oX) = id (generatedSpace oB oX) := by
  apply eq_of_e_eq
  apply OmegaQBSHom.ext
  rintro (b | (xy | f))
  · rfl
  · rfl
  · change Sum.inr (Sum.inr ((id oX).statisticalExponential.e.toHom f)) = Sum.inr (Sum.inr f)
    rw [statisticalExponential_id_e]
    rfl

theorem generated_comp (oB : OmegaQBS B) (F : PartialSemanticEP oY oZ) (E : PartialSemanticEP oX oY) :
    generatedEP oB (F.comp E) = (generatedEP oB F).comp (generatedEP oB E) := by
  apply eq_of_e_eq
  apply OmegaQBSHom.ext
  rintro (b | (xy | f))
  · rfl
  · rfl
  · change Sum.inr (Sum.inr ((F.comp E).statisticalExponential.e.toHom f)) =
      Sum.inr (Sum.inr ((F.statisticalExponential.e.comp E.statisticalExponential.e).toHom f))
    rw [statisticalExponential_comp_e]

end PartialSemanticEP
end CGB.GenerativeCausalDomain
