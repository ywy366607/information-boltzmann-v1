import CGBAxioms.GenerativeCausalDomain.V5_StatisticalExponential
import CGBAxioms.GenerativeCausalDomain.V5_Coproduct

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

variable {X X' Y Y' : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder X']
  [OmegaCompletePartialOrder Y] [OmegaCompletePartialOrder Y']
  {oX : OmegaQBS X} {oX' : OmegaQBS X'} {oY : OmegaQBS Y} {oY' : OmegaQBS Y'}

def ofTotal (E : OmegaSemanticEP oX oX') : PartialSemanticEP oX oX' where
  e := E.e
  p := (pureHom oX).comp E.p
  retract x := congrArg (fun y : X => (y : WithBot X)) (E.retract x)
  deflate x := WithBot.coe_le_coe.mpr (E.deflate x)

def sum (E : PartialSemanticEP oX oX') (F : PartialSemanticEP oY oY') :
    PartialSemanticEP (OmegaCoproduct.space oX oY) (OmegaCoproduct.space oX' oY') where
  e := OmegaCoproduct.copair oX oY
    ((OmegaCoproduct.inl oX' oY').comp E.e) ((OmegaCoproduct.inr oX' oY').comp F.e)
  p := OmegaCoproduct.copair oX' oY'
    ((mapHom (OmegaCoproduct.inl oX oY)).comp E.p)
    ((mapHom (OmegaCoproduct.inr oX oY)).comp F.p)
  retract := by
    rintro (x | y)
    · change (mapHom (OmegaCoproduct.inl oX oY)).toHom (E.p.toHom (E.e.toHom x)) = _
      rw [E.retract]
      rfl
    · change (mapHom (OmegaCoproduct.inr oX oY)).toHom (F.p.toHom (F.e.toHom y)) = _
      rw [F.retract]
      rfl
  deflate := by
    rintro (x | y)
    · change (mapHom (OmegaCoproduct.copair oX oY
        ((OmegaCoproduct.inl oX' oY').comp E.e) ((OmegaCoproduct.inr oX' oY').comp F.e))).toHom
        ((mapHom (OmegaCoproduct.inl oX oY)).toHom (E.p.toHom x)) ≤ ((Sum.inl x : X' ⊕ Y') : WithBot (X' ⊕ Y'))
      have h := E.deflate x
      generalize E.p.toHom x = a at h ⊢
      cases a with
      | bot => exact bot_le
      | coe u => exact WithBot.coe_le_coe.mpr (Sum.inl_le_inl_iff.mpr (WithBot.coe_le_coe.mp h))
    · change (mapHom (OmegaCoproduct.copair oX oY
        ((OmegaCoproduct.inl oX' oY').comp E.e) ((OmegaCoproduct.inr oX' oY').comp F.e))).toHom
        ((mapHom (OmegaCoproduct.inr oX oY)).toHom (F.p.toHom y)) ≤ ((Sum.inr y : X' ⊕ Y') : WithBot (X' ⊕ Y'))
      have h := F.deflate y
      generalize F.p.toHom y = a at h ⊢
      cases a with
      | bot => exact bot_le
      | coe u => exact WithBot.coe_le_coe.mpr (Sum.inr_le_inr_iff.mpr (WithBot.coe_le_coe.mp h))

private def liftPairZero (oX : OmegaQBS X) (oY : OmegaQBS Y) :
    OmegaQBSHom (liftOrdered oY) (liftOrdered (OmegaQBS.prod oX oY)) where
  toHom := { toFun := fun _ => ⊥
             monotone' := fun _ _ _ => le_rfl
             map_ωSup' := by
               intro c
               apply le_antisymm bot_le (ωSup_le _ _ (fun _ => le_rfl)) }
  map_mem _ := (liftOrdered (OmegaQBS.prod oX oY)).const ⊥

private def liftPairCurryY (oX : OmegaQBS X) (oY : OmegaQBS Y) :
    OmegaQBSHom oX (OmegaQBS.exp (liftOrdered oY) (liftOrdered (OmegaQBS.prod oX oY))) :=
  let oZ := liftOrdered (OmegaQBS.prod oX oY)
  let cur := OmegaQBS.omegaQbsCurryEquiv oX oY oZ (pureHom (OmegaQBS.prod oX oY))
  (prePartial oZ ⊥ (fun _ => bot_le) (OmegaQBSHom.id (liftOrdered oY))).comp cur

/-- Build the strict pair through two applications of the very same partial
precomposition used by the statistical exponential, not a second lift. -/
def liftPair (oX : OmegaQBS X) (oY : OmegaQBS Y) :
    OmegaQBSHom (OmegaQBS.prod (liftOrdered oX) (liftOrdered oY))
      (liftOrdered (OmegaQBS.prod oX oY)) :=
  let oZ := liftOrdered (OmegaQBS.prod oX oY)
  let curX := (prePartial (OmegaQBS.exp (liftOrdered oY) oZ) (liftPairZero oX oY)
    (fun _ _ => bot_le) (OmegaQBSHom.id (liftOrdered oX))).toHom (liftPairCurryY oX oY)
  (OmegaQBS.omegaQbsCurryEquiv (liftOrdered oX) (liftOrdered oY) oZ).symm curX

theorem liftPair_eval (oX : OmegaQBS X) (oY : OmegaQBS Y) (a : WithBot X) (b : WithBot Y) :
    (liftPair oX oY).toHom (a,b) =
      WithBot.recBotCoe (C := fun _ => WithBot (X × Y)) ⊥
        (fun x => WithBot.recBotCoe (C := fun _ => WithBot (X × Y)) ⊥
          (fun y => ((x,y) : X × Y)) b) a := by
  let oZ := liftOrdered (OmegaQBS.prod oX oY)
  change ((((prePartial (OmegaQBS.exp (liftOrdered oY) oZ) (liftPairZero oX oY)
    (fun _ _ => bot_le) (OmegaQBSHom.id (liftOrdered oX))).toHom (liftPairCurryY oX oY)).toHom a).toHom b) = _
  have hh := prePartial_eval (OmegaQBS.exp (liftOrdered oY) oZ) (liftPairZero oX oY)
    (fun _ _ => bot_le) (OmegaQBSHom.id (liftOrdered oX)) (liftPairCurryY oX oY) a
  refine (congrArg (fun h : OmegaQBSHom (liftOrdered oY) oZ => h.toHom b) hh).trans ?_
  change (WithBot.recBotCoe (C := fun _ => OmegaQBSHom (liftOrdered oY) oZ)
    (liftPairZero oX oY) (fun x => (liftPairCurryY oX oY).toHom x) a).toHom b = _
  cases a with
  | bot => rfl
  | coe x =>
    change ((prePartial oZ ⊥ (fun _ => bot_le) (OmegaQBSHom.id (liftOrdered oY))).toHom
      ((OmegaQBS.omegaQbsCurryEquiv oX oY oZ (pureHom (OmegaQBS.prod oX oY))).toHom x)).toHom b = _
    rw [prePartial_eval]
    rfl

def prod (E : PartialSemanticEP oX oX') (F : PartialSemanticEP oY oY') :
    PartialSemanticEP (OmegaQBS.prod oX oY) (OmegaQBS.prod oX' oY') where
  e := OmegaQBS.omegaQbsPair (E.e.comp (OmegaQBS.omegaQbsFst oX oY))
    (F.e.comp (OmegaQBS.omegaQbsSnd oX oY))
  p := (liftPair oX oY).comp (OmegaQBS.omegaQbsPair
    (E.p.comp (OmegaQBS.omegaQbsFst oX' oY')) (F.p.comp (OmegaQBS.omegaQbsSnd oX' oY')))
  retract := by
    intro (x,y)
    change (liftPair oX oY).toHom (E.p.toHom (E.e.toHom x), F.p.toHom (F.e.toHom y)) = _
    rw [E.retract, F.retract, liftPair_eval]
    rfl
  deflate := by
    intro (x,y)
    change (mapHom (OmegaQBS.omegaQbsPair (E.e.comp (OmegaQBS.omegaQbsFst oX oY))
      (F.e.comp (OmegaQBS.omegaQbsSnd oX oY)))).toHom
      ((liftPair oX oY).toHom (E.p.toHom x,F.p.toHom y)) ≤ ((x,y) : X' × Y')
    rw [liftPair_eval]
    have hx := E.deflate x
    have hy := F.deflate y
    generalize E.p.toHom x = a at hx ⊢
    generalize F.p.toHom y = b at hy ⊢
    cases a with
    | bot => exact bot_le
    | coe u =>
      cases b with
      | bot => exact bot_le
      | coe v => exact WithBot.coe_le_coe.mpr ⟨WithBot.coe_le_coe.mp hx, WithBot.coe_le_coe.mp hy⟩

section
variable {B : Type*} [OmegaCompletePartialOrder B]

/-- The carrier is literally the unlifted disjoint sum in the target equation. -/
def generatedSpace (oB : OmegaQBS B) (oX : OmegaQBS X) :=
  OmegaCoproduct.space oB (OmegaCoproduct.space (OmegaQBS.prod oX oX)
    (OmegaQBS.exp oX (statisticalSpace oX)))

/-- Mixed-variance generator acting on the same statistical, partial and
higher-order structures already defined in the previous stages. -/
def generatedEP (oB : OmegaQBS B) (E : PartialSemanticEP oX oX') :
    PartialSemanticEP (generatedSpace oB oX) (generatedSpace oB oX') :=
  sum (id oB) (sum (prod E E) (ofTotal E.statisticalExponential))

end
end PartialSemanticEP
end CGB.GenerativeCausalDomain
