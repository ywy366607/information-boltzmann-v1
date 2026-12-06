import CGBAxioms.GenerativeCausalDomain.V1C_OrderedPartiality

/-! New candidate (not yet compiled). Functorial ordered partiality and an
ωQBS-native embedding/projection construction for mixed-variance exponentials.
This is an ingredient of a recursive-type construction, NOT a solution of a
recursive domain equation or a probabilistic powerdomain construction. -/
noncomputable section
namespace CGB.GenerativeCausalDomain
open OmegaCompletePartialOrder

namespace OrderedPartiality
local instance (X : Type*) [OmegaCompletePartialOrder X] :
    OmegaCompletePartialOrder (WithBot X) := orderedWithBotCPO X

/-- Derived functorial action, not an additional axiom. -/
def mapHom {X Y : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    {oX : OmegaQBS X} {oY : OmegaQBS Y} (f : OmegaQBSHom oX oY) :
    OmegaQBSHom (liftOrdered oX) (liftOrdered oY) :=
  bindHom ((pureHom oY).comp f)

@[simp] theorem mapHom_bot {X Y : Type*} [OmegaCompletePartialOrder X]
    [OmegaCompletePartialOrder Y] {oX : OmegaQBS X} {oY : OmegaQBS Y}
    (f : OmegaQBSHom oX oY) : (mapHom f).toHom ⊥ = ⊥ := rfl

@[simp] theorem mapHom_coe {X Y : Type*} [OmegaCompletePartialOrder X]
    [OmegaCompletePartialOrder Y] {oX : OmegaQBS X} {oY : OmegaQBS Y}
    (f : OmegaQBSHom oX oY) (x : X) :
    (mapHom f).toHom (x : WithBot X) = (f.toHom x : WithBot Y) := rfl

 theorem mapHom_id {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :
    mapHom (OmegaQBSHom.id oX) = OmegaQBSHom.id (liftOrdered oX) := by
  apply OmegaQBSHom.ext
  intro p
  cases p <;> rfl

 theorem mapHom_comp {X Y Z : Type*} [OmegaCompletePartialOrder X]
    [OmegaCompletePartialOrder Y] [OmegaCompletePartialOrder Z]
    {oX : OmegaQBS X} {oY : OmegaQBS Y} {oZ : OmegaQBS Z}
    (g : OmegaQBSHom oY oZ) (f : OmegaQBSHom oX oY) :
    mapHom (g.comp f) = (mapHom g).comp (mapHom f) := by
  apply OmegaQBSHom.ext
  intro p
  cases p <;> rfl

 theorem mapHom_unit_natural {X Y : Type*} [OmegaCompletePartialOrder X]
    [OmegaCompletePartialOrder Y] {oX : OmegaQBS X} {oY : OmegaQBS Y}
    (f : OmegaQBSHom oX oY) :
    (mapHom f).comp (pureHom oX) = (pureHom oY).comp f := by
  apply OmegaQBSHom.ext
  intro x
  rfl

/-- Multiplication L(L X) → L X derived from Kleisli extension of identity. -/
def joinHom {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :
    OmegaQBSHom (liftOrdered (liftOrdered oX)) (liftOrdered oX) :=
  bindHom (OmegaQBSHom.id (liftOrdered oX))

 theorem joinHom_unit_outer {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :
    (joinHom oX).comp (pureHom (liftOrdered oX)) = OmegaQBSHom.id (liftOrdered oX) := by
  apply OmegaQBSHom.ext
  intro p
  rfl

 theorem joinHom_unit_inner {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :
    (joinHom oX).comp (mapHom (pureHom oX)) = OmegaQBSHom.id (liftOrdered oX) := by
  apply OmegaQBSHom.ext
  intro p
  cases p <;> rfl

 theorem joinHom_assoc {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :
    (joinHom oX).comp (joinHom (liftOrdered oX)) =
      (joinHom oX).comp (mapHom (joinHom oX)) := by
  apply OmegaQBSHom.ext
  intro p
  cases p <;> rfl

 theorem joinHom_natural {X Y : Type*} [OmegaCompletePartialOrder X]
    [OmegaCompletePartialOrder Y] {oX : OmegaQBS X} {oY : OmegaQBS Y}
    (f : OmegaQBSHom oX oY) :
    (mapHom f).comp (joinHom oX) = (joinHom oY).comp (mapHom (mapHom f)) := by
  apply OmegaQBSHom.ext
  intro p
  cases p <;> rfl
end OrderedPartiality

/-- Strengthen the existing order-only EPPair: the embedding and projection must
also preserve the random elements of the specified ωQBS objects. -/
structure OmegaSemanticEP {X Y : Type*} [OmegaCompletePartialOrder X]
    [OmegaCompletePartialOrder Y] (oX : OmegaQBS X) (oY : OmegaQBS Y) where
  e : OmegaQBSHom oX oY
  p : OmegaQBSHom oY oX
  retract : ∀ x, p.toHom (e.toHom x) = x
  deflate : ∀ y, e.toHom (p.toHom y) ≤ y

namespace OmegaSemanticEP

def forget {X Y : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    {oX : OmegaQBS X} {oY : OmegaQBS Y} (E : OmegaSemanticEP oX oY) : EPPair X Y where
  e := E.e.toHom
  p := E.p.toHom
  retract := E.retract
  deflate := E.deflate

/-- Identity and composition reuse the canonical ωQBS morphism composition. -/
def id {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :
    OmegaSemanticEP oX oX where
  e := OmegaQBSHom.id oX
  p := OmegaQBSHom.id oX
  retract _ := rfl
  deflate _ := le_rfl

def comp {X Y Z : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    [OmegaCompletePartialOrder Z] {oX : OmegaQBS X} {oY : OmegaQBS Y} {oZ : OmegaQBS Z}
    (E : OmegaSemanticEP oX oY) (F : OmegaSemanticEP oY oZ) : OmegaSemanticEP oX oZ where
  e := F.e.comp E.e
  p := E.p.comp F.p
  retract x := by
    change E.p.toHom (F.p.toHom (F.e.toHom (E.e.toHom x))) = x
    rw [F.retract, E.retract]
  deflate z := by
    change F.e.toHom (E.e.toHom (E.p.toHom (F.p.toHom z))) ≤ z
    exact le_trans (F.e.toHom.monotone (E.deflate _)) (F.deflate z)

/-- Product construction is the covariant counterpart to the exponential. -/
def prod {X X' Y Y' : Type*} [OmegaCompletePartialOrder X]
    [OmegaCompletePartialOrder X'] [OmegaCompletePartialOrder Y]
    [OmegaCompletePartialOrder Y'] {oX : OmegaQBS X} {oX' : OmegaQBS X'}
    {oY : OmegaQBS Y} {oY' : OmegaQBS Y'}
    (EX : OmegaSemanticEP oX oX') (EY : OmegaSemanticEP oY oY') :
    OmegaSemanticEP (OmegaQBS.prod oX oY) (OmegaQBS.prod oX' oY') where
  e := OmegaQBS.omegaQbsPair (EX.e.comp (OmegaQBS.omegaQbsFst oX oY))
      (EY.e.comp (OmegaQBS.omegaQbsSnd oX oY))
  p := OmegaQBS.omegaQbsPair (EX.p.comp (OmegaQBS.omegaQbsFst oX' oY'))
      (EY.p.comp (OmegaQBS.omegaQbsSnd oX' oY'))
  retract x := Prod.ext (EX.retract x.1) (EY.retract x.2)
  deflate y := ⟨EX.deflate y.1, EY.deflate y.2⟩

local instance (X : Type*) [OmegaCompletePartialOrder X] :
    OmegaCompletePartialOrder (WithBot X) := OrderedPartiality.orderedWithBotCPO X

def lift {X Y : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    {oX : OmegaQBS X} {oY : OmegaQBS Y} (E : OmegaSemanticEP oX oY) :
    OmegaSemanticEP (OrderedPartiality.liftOrdered oX) (OrderedPartiality.liftOrdered oY) where
  e := OrderedPartiality.mapHom E.e
  p := OrderedPartiality.mapHom E.p
  retract x := by
    cases x with
    | bot => rfl
    | coe x =>
        change ((E.p.toHom (E.e.toHom x) : X) : WithBot X) = (x : WithBot X)
        rw [E.retract]
  deflate y := by
    cases y with
    | bot => exact le_rfl
    | coe y =>
        change ((E.e.toHom (E.p.toHom y) : Y) : WithBot Y) ≤ (y : WithBot Y)
        exact WithBot.coe_le_coe.2 (E.deflate y)

/-- Pre/postcomposition is an admissible, ω-continuous transformation on
higher-order maps. This supplies the actual mixed-variance mechanism. -/
def sandwich {X X' Y Y' : Type*} [OmegaCompletePartialOrder X]
    [OmegaCompletePartialOrder X'] [OmegaCompletePartialOrder Y]
    [OmegaCompletePartialOrder Y'] {oX : OmegaQBS X} {oX' : OmegaQBS X'}
    {oY : OmegaQBS Y} {oY' : OmegaQBS Y'}
    (pre : OmegaQBSHom oX' oX) (post : OmegaQBSHom oY oY') :
    OmegaQBSHom (OmegaQBS.exp oX oY) (OmegaQBS.exp oX' oY') where
  toHom := {
    toFun := fun h => post.comp (h.comp pre)
    monotone' := by
      intro a b hab x
      exact post.toHom.monotone (hab (pre.toHom x))
    map_ωSup' := by
      intro c
      apply OmegaQBSHom.ext
      intro x
      let ch : Chain Y := ⟨fun n => (c n).toHom (pre.toHom x),
        fun i j hij => c.monotone hij (pre.toHom x)⟩
      change post.toHom.toFun (ωSup ch) = ωSup (ch.map post.toHom.toOrderHom)
      exact post.toHom.map_ωSup' ch }
  map_mem := by
    intro β hβ φ α hφ hα
    exact post.map_mem (hβ φ (fun r => pre.toHom (α r)) hφ (pre.map_mem hα))

/-- If X embeds in X' and Y in Y', the function space [X,Y] embeds in [X',Y'].
The input projection and output embedding occur in opposite positions. -/
def exp {X X' Y Y' : Type*} [OmegaCompletePartialOrder X]
    [OmegaCompletePartialOrder X'] [OmegaCompletePartialOrder Y]
    [OmegaCompletePartialOrder Y'] {oX : OmegaQBS X} {oX' : OmegaQBS X'}
    {oY : OmegaQBS Y} {oY' : OmegaQBS Y'}
    (EX : OmegaSemanticEP oX oX') (EY : OmegaSemanticEP oY oY') :
    OmegaSemanticEP (OmegaQBS.exp oX oY) (OmegaQBS.exp oX' oY') where
  e := sandwich EX.p EY.e
  p := sandwich EX.e EY.p
  retract f := by
    apply OmegaQBSHom.ext
    intro x
    change EY.p.toHom (EY.e.toHom (f.toHom (EX.p.toHom (EX.e.toHom x)))) = f.toHom x
    rw [EX.retract, EY.retract]
  deflate g := by
    intro x
    change EY.e.toHom (EY.p.toHom (g.toHom (EX.e.toHom (EX.p.toHom x)))) ≤ g.toHom x
    exact le_trans (EY.deflate _) (g.toHom.monotone (EX.deflate x))
end OmegaSemanticEP

/-- Least fixed points are monotone in the entire generator, not just in an
individual iterated value. -/
theorem omegaLfp_mono_generator {X : Type*} [OmegaCompletePartialOrder X] [OrderBot X]
    (oX : OmegaQBS X) {f g : OmegaQBSHom oX oX} (h : f ≤ g) :
    OmegaQBS.omegaQbs_lfp oX f ≤ OmegaQBS.omegaQbs_lfp oX g := by
  apply (OmegaQBS.omegaQbs_lfp_sound oX f).2.1
  exact le_trans (h _) (OmegaQBS.omegaQbs_lfp_sound oX g).1.le

end CGB.GenerativeCausalDomain
