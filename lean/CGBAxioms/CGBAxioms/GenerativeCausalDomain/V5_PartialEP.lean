import CGBAxioms.GenerativeCausalDomain.V1C_OrderedPartiality
import CGBAxioms.GenerativeCausalDomain.V2_OrderedRecursionBridge

/-! Partial projection EP pairs. The empty initial stage lives in the original
unlifted category. An ordered lift is used only to encode failure of projection. -/
noncomputable section
namespace CGB.GenerativeCausalDomain
open OmegaCompletePartialOrder OrderedPartiality
local instance (X : Type*) [OmegaCompletePartialOrder X] :
    OmegaCompletePartialOrder (WithBot X) := orderedWithBotCPO X

/-- Total embedding and genuinely partial projection. The deflation is a
pointwise inequality in the ordered lift; defined projections retain order. -/
structure PartialSemanticEP {X Y : Type*} [OmegaCompletePartialOrder X]
    [OmegaCompletePartialOrder Y] (oX : OmegaQBS X) (oY : OmegaQBS Y) where
  e : OmegaQBSHom oX oY
  p : OmegaQBSHom oY (liftOrdered oX)
  retract : ∀ x, p.toHom (e.toHom x) = (x : WithBot X)
  deflate : ∀ y, (mapHom e).toHom (p.toHom y) ≤ (y : WithBot Y)

namespace PartialSemanticEP
variable {X Y Z : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    [OmegaCompletePartialOrder Z] {oX : OmegaQBS X} {oY : OmegaQBS Y} {oZ : OmegaQBS Z}

def id (oX : OmegaQBS X) : PartialSemanticEP oX oX where
  e := OmegaQBSHom.id oX
  p := pureHom oX
  retract _ := rfl
  deflate _ := le_rfl

def toLifted (E : PartialSemanticEP oX oY) :
    OmegaSemanticEP (liftOrdered oX) (liftOrdered oY) where
  e := mapHom E.e
  p := bindHom E.p
  retract := by
    intro a
    cases a using WithBot.recBotCoe with
    | bot => rfl
    | coe x => exact E.retract x
  deflate := by
    intro a
    cases a using WithBot.recBotCoe with
    | bot => exact le_rfl
    | coe y => exact E.deflate y

def comp (F : PartialSemanticEP oY oZ) (E : PartialSemanticEP oX oY) :
    PartialSemanticEP oX oZ where
  e := F.e.comp E.e
  p := (bindHom E.p).comp F.p
  retract x := by
    change bindLift (F.p.toHom (F.e.toHom (E.e.toHom x))) E.p.toHom = _
    rw [F.retract]
    exact E.retract x
  deflate z := by
    change (mapHom (F.e.comp E.e)).toHom (bindLift (F.p.toHom z) E.p.toHom) ≤ _
    generalize ha : F.p.toHom z = a
    cases a using WithBot.recBotCoe with
    | bot => exact bot_le
    | coe y =>
      have h : (F.e.toHom y : WithBot Z) ≤ (z : WithBot Z) := by
        simpa only [ha, mapHom_coe] using F.deflate z
      refine le_trans ?_ h
      have he := (mapHom F.e).toHom.monotone (E.deflate y)
      rw [mapHom_coe] at he
      change (mapHom (F.e.comp E.e)).toHom (E.p.toHom y) ≤ _
      generalize E.p.toHom y = b at he ⊢
      cases b using WithBot.recBotCoe with
      | bot => exact bot_le
      | coe x => exact he

def emptyQBS : QBS PEmpty.{u+1} where
  M := Set.univ
  const _ := Set.mem_univ _
  reparam _ _ := Set.mem_univ _
  glue _ _ := Set.mem_univ _

abbrev emptySpace := OmegaQBS.ofDiscrete emptyQBS

/-- The first approximation is literally empty, not a bottom constructor. -/
def fromEmpty (oY : OmegaQBS Y) : PartialSemanticEP emptySpace oY where
  e := {
    toHom := { toFun := fun x => PEmpty.elim x
               monotone' := fun x => PEmpty.elim x
               map_ωSup' := fun c => PEmpty.elim (c 0) }
    map_mem {a} _ := PEmpty.elim (a 0) }
  p := {
    toHom := { toFun := fun _ => ⊥
               monotone' := fun _ _ _ => le_rfl
               map_ωSup' := by
                 intro c
                 apply le_antisymm bot_le
                 apply ωSup_le
                 intro n
                 exact le_rfl }
    map_mem _ := (liftOrdered emptySpace).const ⊥ }
  retract x := PEmpty.elim x
  deflate _ := bot_le

end PartialSemanticEP
end CGB.GenerativeCausalDomain
