import CGBAxioms.GenerativeCausalDomain.V5_MixedRecursiveSolution
import CGBAxioms.GenerativeCausalDomain.V5_PartialEditCompatibility

/-! A genuine ground change acts on the actual generated constructor, extends
strictly to partiality, and crosses the proved recursive fold/unfold with an
explicit V1E change derivative. -/
noncomputable section
open OmegaCompletePartialOrder
open scoped ENNReal
namespace CGB.GenerativeCausalDomain.MixedRecursiveDomain
open OrderedPartiality RandomizedExpectation GeneratedOmegaQBS PartialSemanticEP
local instance v5ChangeLiftCPO (X : Type*) [OmegaCompletePartialOrder X] :
    OmegaCompletePartialOrder (WithBot X) := orderedWithBotCPO X
local instance v5ChangeScalarCPO : OmegaCompletePartialOrder ℝ≥0∞ := scalarCPO
local instance v5ChangeCarrierCPO {A : Type*} [OmegaCompletePartialOrder A] (s : Set (ℝ → A)) :
    OmegaCompletePartialOrder (Carrier s) := carrierCPO s

universe u
variable {A Δ : Type u} [OmegaCompletePartialOrder A] [OmegaCompletePartialOrder Δ]

def groundObj (C : OmegaQBSChangeAction A Δ) : Obj.{u} :=
  ⟨A, inferInstance, C.oA⟩

abbrev Generated (X : Obj.{u}) :=
  A ⊕ ((X.A × X.A) ⊕ OmegaQBSHom X.space (statisticalSpace X.space))

/-- A supplied ground action acts nontrivially on ground constructors. The
product and function constructors are retained, not collapsed or removed. -/
def generatedGroundAction (C : OmegaQBSChangeAction A Δ) (X : Obj.{u}) :
    OmegaQBSChangeAction (Generated (A := A) X) Δ := by
  let R := OmegaCoproduct.space (OmegaQBS.prod X.space X.space)
    (OmegaQBS.exp X.space (statisticalSpace X.space))
  let F := generatedSpace C.oA X.space
  let l := OmegaCoproduct.inl C.oA R
  let r := OmegaCoproduct.inr C.oA R
  let f : Generated (A := A) X → Δ → Generated (A := A) X :=
    fun z d => Sum.elim (fun b => Sum.inl (C.toAction.act b d)) Sum.inr z
  refine {
    oA := F
    oΔ := C.oΔ
    toAction := {
      zero := C.toAction.zero
      comp := C.toAction.comp
      act := f
      act_zero := ?_
      act_comp := ?_
      zero_comp := C.toAction.zero_comp
      comp_zero := C.toAction.comp_zero
      comp_assoc := C.toAction.comp_assoc }
    actHom := (OmegaQBS.omegaQbsCurryEquiv F C.oΔ F).symm
      (OmegaCoproduct.copair C.oA R
        (OmegaQBS.omegaQbsCurryEquiv C.oA C.oΔ F (l.comp C.actHom))
        (OmegaQBS.omegaQbsCurryEquiv R C.oΔ F (r.comp (OmegaQBS.omegaQbsFst R C.oΔ))))
    actHom_eq := ?_ }
  · rintro (b | v)
    · exact congrArg Sum.inl (C.toAction.act_zero b)
    · rfl
  · rintro (b | v) δ₁ δ₂
    · exact congrArg Sum.inl (C.toAction.act_comp b δ₁ δ₂)
    · rfl
  · rintro (b | v) δ
    · exact congrArg Sum.inl (C.actHom_eq b δ)
    · rfl

/-- Keeping deltas unchanged, extend any ωQBS action to *ordered* partiality.
A failed state remains failed. This does not identify the V1E flat Part
construction with a lift of an ordered recursive carrier. -/
def liftOrderedAction (C : OmegaQBSChangeAction A Δ) :
    OmegaQBSChangeAction (WithBot A) Δ := by
  let L := liftOrdered C.oA
  let f : WithBot A → Δ → WithBot A :=
    fun a d => WithBot.recBotCoe ⊥ (fun x => (C.toAction.act x d : WithBot A)) a
  let turn := OmegaQBS.omegaQbsPair (OmegaQBS.omegaQbsSnd C.oΔ C.oA)
    (OmegaQBS.omegaQbsFst C.oΔ C.oA)
  let cur := OmegaQBS.omegaQbsCurryEquiv C.oΔ C.oA L
    ((pureHom C.oA).comp (C.actHom.comp turn))
  let alg := prePartial L ⊥ (fun _ => bot_le) (OmegaQBSHom.id L)
  let act := (OmegaQBS.omegaQbsCurryEquiv C.oΔ L L).symm (alg.comp cur)
  let turnBack := OmegaQBS.omegaQbsPair (OmegaQBS.omegaQbsSnd L C.oΔ)
    (OmegaQBS.omegaQbsFst L C.oΔ)
  refine {
    oA := L
    oΔ := C.oΔ
    toAction := {
      zero := C.toAction.zero
      comp := C.toAction.comp
      act := f
      act_zero := ?_
      act_comp := ?_
      zero_comp := C.toAction.zero_comp
      comp_zero := C.toAction.comp_zero
      comp_assoc := C.toAction.comp_assoc }
    actHom := act.comp turnBack
    actHom_eq := ?_ }
  · intro a
    cases a with
    | bot => rfl
    | coe x => exact congrArg (fun x' : A => (x' : WithBot A)) (C.toAction.act_zero x)
  · intro a d e
    cases a with
    | bot => rfl
    | coe x => exact congrArg (fun x' : A => (x' : WithBot A)) (C.toAction.act_comp x d e)
  · intro a d
    change ((prePartial L ⊥ (fun _ => bot_le) (OmegaQBSHom.id L)).toHom (cur.toHom d)).toHom a = f a d
    rw [prePartial_eval]
    cases a with
    | bot => rfl
    | coe x => exact congrArg (fun x' : A => (x' : WithBot A)) (C.actHom_eq x d)

variable {Y : Type u} [OmegaCompletePartialOrder Y]

/-- Transport an action with its full ordered and measurable structure along
the proved ωQBS isomorphism. No action is selected pointwise by choice. -/
def transportAction (C : OmegaQBSChangeAction A Δ) (oY : OmegaQBS Y)
    (f : OmegaQBSHom C.oA oY) (g : OmegaQBSHom oY C.oA)
    (hgf : g.comp f = OmegaQBSHom.id C.oA) (hfg : f.comp g = OmegaQBSHom.id oY) :
    OmegaQBSChangeAction Y Δ := by
  have hg (x : A) : g.toHom (f.toHom x) = x :=
    congrArg (fun e : OmegaQBSHom C.oA C.oA => e.toHom x) hgf
  have hf (y : Y) : f.toHom (g.toHom y) = y :=
    congrArg (fun e : OmegaQBSHom oY oY => e.toHom y) hfg
  let act (y : Y) (d : Δ) := f.toHom (C.toAction.act (g.toHom y) d)
  refine {
    oA := oY
    oΔ := C.oΔ
    toAction := {
      zero := C.toAction.zero
      comp := C.toAction.comp
      act := act
      act_zero := ?_
      act_comp := ?_
      zero_comp := C.toAction.zero_comp
      comp_zero := C.toAction.comp_zero
      comp_assoc := C.toAction.comp_assoc }
    actHom := f.comp (C.actHom.comp (OmegaQBS.omegaQbsPair
      (g.comp (OmegaQBS.omegaQbsFst oY C.oΔ)) (OmegaQBS.omegaQbsSnd oY C.oΔ)))
    actHom_eq := fun y d => congrArg f.toHom (C.actHom_eq (g.toHom y) d) }
  · intro y
    change f.toHom (C.toAction.act (g.toHom y) C.toAction.zero) = y
    rw [C.toAction.act_zero, hf]
  · intro y d e
    change f.toHom (C.toAction.act (g.toHom y) (C.toAction.comp d e)) =
      f.toHom (C.toAction.act (g.toHom (f.toHom (C.toAction.act (g.toHom y) d))) e)
    rw [hg, C.toAction.act_comp]

def transportedDeriv (C : OmegaQBSChangeAction A Δ) (oY : OmegaQBS Y)
    (f : OmegaQBSHom C.oA oY) (g : OmegaQBSHom oY C.oA)
    (hgf : g.comp f = OmegaQBSHom.id C.oA) (hfg : f.comp g = OmegaQBSHom.id oY) :
    OmegaQBSChangeDeriv C (transportAction C oY f g hgf hfg) f where
  dfHom := OmegaQBS.omegaQbsSnd C.oA C.oΔ
  deriv := {
    df := fun _ d => d
    map_zero _ := rfl
    map_comp _ _ _ := rfl
    change_law := by
      intro x d
      have h : g.toHom (f.toHom x) = x :=
        congrArg (fun e : OmegaQBSHom C.oA C.oA => e.toHom x) hgf
      change f.toHom (C.toAction.act x d) = f.toHom (C.toAction.act (g.toHom (f.toHom x)) d)
      rw [h] }
  dfHom_eq _ _ := rfl

def recursiveGroundAction (C : OmegaQBSChangeAction A Δ) :
    OmegaQBSChangeAction (WithBot (Domain (groundObj C))) Δ :=
  let B := groundObj C
  let X : Obj.{u} := ⟨Domain B, inferInstance, domainSpace B⟩
  let S := liftOrderedAction (generatedGroundAction C X)
  transportAction S (liftOrdered (domainSpace B)) (foldLift B) (unfoldLift B)
    (unfoldLift_foldLift B) (foldLift_unfoldLift B)

def foldChange (C : OmegaQBSChangeAction A Δ) :
    let B := groundObj C
    let X : Obj.{u} := ⟨Domain B, inferInstance, domainSpace B⟩
    OmegaQBSChangeDeriv (liftOrderedAction (generatedGroundAction C X))
      (recursiveGroundAction C) (foldLift B) :=
  transportedDeriv _ _ _ _ (unfoldLift_foldLift _) (foldLift_unfoldLift _)

theorem recursiveGroundAction_strict (C : OmegaQBSChangeAction A Δ) (d : Δ) :
    (recursiveGroundAction C).toAction.act ⊥ d = ⊥ := by
  let B := groundObj C
  let X : Obj.{u} := ⟨Domain B, inferInstance, domainSpace B⟩
  change (foldLift B).toHom
    ((liftOrderedAction (generatedGroundAction C X)).toAction.act ((unfoldLift B).toHom ⊥) d) = ⊥
  rw [unfoldLift_bot]
  exact foldLift_bot B

/-- Nonzero ground edits really change a value after folding into the same
recursive domain; this is not just abstract conjugation of a zero action. -/
theorem recursiveGroundAction_nontrivial (C : OmegaQBSChangeAction A Δ) (b : A) (d : Δ)
    (h : C.toAction.act b d ≠ b) :
    ∃ x : WithBot (Domain (groundObj C)), (recursiveGroundAction C).toAction.act x d ≠ x := by
  let B := groundObj C
  let X : Obj.{u} := ⟨Domain B, inferInstance, domainSpace B⟩
  let a : WithBot (Generated (A := A) X) := (Sum.inl b : Generated (A := A) X)
  refine ⟨(foldLift B).toHom a, ?_⟩
  intro he
  have hg : (unfoldLift B).toHom ((foldLift B).toHom a) = a :=
    congrArg (fun f : OmegaQBSHom (liftOrdered (generatedDomainSpace B))
      (liftOrdered (generatedDomainSpace B)) => f.toHom a) (unfoldLift_foldLift B)
  change (foldLift B).toHom
    ((liftOrderedAction (generatedGroundAction C X)).toAction.act
      ((unfoldLift B).toHom ((foldLift B).toHom a)) d) = (foldLift B).toHom a at he
  rw [hg] at he
  have hh := congrArg (unfoldLift B).toHom he
  have h' : Function.LeftInverse (unfoldLift B).toHom (foldLift B).toHom := fun z =>
    congrArg (fun f : OmegaQBSHom (liftOrdered (generatedDomainSpace B))
      (liftOrdered (generatedDomainSpace B)) => f.toHom z) (unfoldLift_foldLift B)
  change (foldLift B).toHom ((Sum.inl (C.toAction.act b d) : Generated (A := A) X) :
    WithBot (Generated (A := A) X)) = (foldLift B).toHom a at he
  exact h (Sum.inl.inj (WithBot.coe_injective (h'.injective he)))

/-- Ground change also lives directly on D, with no failure value in its
domain. The ordered lift below agrees with it on every defined input. -/
def unliftedGroundAction (C : OmegaQBSChangeAction A Δ) :
    OmegaQBSChangeAction (Domain (groundObj C)) Δ :=
  let B := groundObj C
  let X : Obj.{u} := ⟨Domain B, inferInstance, domainSpace B⟩
  transportAction (generatedGroundAction C X) (domainSpace B) (fold B) (unfoldDomain B)
    (unfold_fold B) (fold_unfold B)

def unliftedFoldChange (C : OmegaQBSChangeAction A Δ) :
    let B := groundObj C
    let X : Obj.{u} := ⟨Domain B, inferInstance, domainSpace B⟩
    OmegaQBSChangeDeriv (generatedGroundAction C X) (unliftedGroundAction C) (fold B) :=
  transportedDeriv _ _ _ _ (unfold_fold _) (fold_unfold _)

theorem recursiveGroundAction_lift_agrees (C : OmegaQBSChangeAction A Δ)
    (x : Domain (groundObj C)) (d : Δ) :
    (recursiveGroundAction C).toAction.act (x : WithBot (Domain (groundObj C))) d =
      ((unliftedGroundAction C).toAction.act x d : WithBot (Domain (groundObj C))) := by
  let B := groundObj C
  let X : Obj.{u} := ⟨Domain B, inferInstance, domainSpace B⟩
  let S := generatedGroundAction C X
  have hu : (unfoldLift B).toHom (x : WithBot (Domain B)) =
      some ((unfoldDomain B).toHom x) := by
    exact (restrictDefined_coe _ _ x).symm
  change (foldLift B).toHom ((liftOrderedAction S).toAction.act
    ((unfoldLift B).toHom (x : WithBot (Domain B))) d) =
    ((fold B).toHom (S.toAction.act ((unfoldDomain B).toHom x) d) : WithBot (Domain B))
  rw [hu]
  exact (restrictDefined_coe _ _ (S.toAction.act ((unfoldDomain B).toHom x) d)).symm

/-- Nonlinear credit along fold uses the exact V1E pullback, without any
linearity assumption on the loss or the ground change action. -/
theorem recursive_fold_exact_credit (C : OmegaQBSChangeAction A Δ)
    (L : WithBot (Domain (groundObj C)) → ℝ)
    (s : WithBot (Generated (A := A)
      (⟨Domain (groundObj C), inferInstance, domainSpace (groundObj C)⟩ : Obj.{u}))) (d : Δ) :
    let B := groundObj C
    let X : Obj.{u} := ⟨Domain B, inferInstance, domainSpace B⟩
    let V := fun e => L ((recursiveGroundAction C).toAction.act ((foldLift B).toHom s) e) -
      L ((foldLift B).toHom s)
    changePullback (foldChange C).deriv V s d =
      L ((foldLift B).toHom ((liftOrderedAction (generatedGroundAction C X)).toAction.act s d)) -
        L ((foldLift B).toHom s) :=
  changePullback_exact_loss_diff (foldChange C).deriv L s d

section Recursion
variable {P ΔP : Type*} [OmegaCompletePartialOrder P] [OmegaCompletePartialOrder ΔP]

/-- Freeze the parameter and iterate the actual semantic body. -/
def fixedParameterMap {S : Type*} [OmegaCompletePartialOrder S]
    (oP : OmegaQBS P) (oS : OmegaQBS S) (F : OmegaQBSHom (oP.prod oS) oS) (p : P) :
    OmegaQBSHom oS oS :=
  (OmegaQBS.omegaQbsCurryEquiv oP oS oS F).toHom p

/-- V1E coupled least-fixed-point propagation instantiated on L D, with
the change action derived from the concrete recursive fold. The operator
is arbitrary subject to the *existing* V1E derivative contract. L D is
used for recursion; the unlifted equation has not acquired a new branch. -/
theorem recursiveGround_lfp_change [OrderBot Δ]
    (C : OmegaQBSChangeAction A Δ) (CP : OmegaQBSChangeAction P ΔP)
    (F : OmegaQBSHom (CP.prod (recursiveGroundAction C)).oA (recursiveGroundAction C).oA)
    (dF : OmegaQBSChangeDeriv (CP.prod (recursiveGroundAction C)) (recursiveGroundAction C) F)
    (p : P) (d : ΔP) :
    let CX := recursiveGroundAction C
    let old := CX.oA.omegaQbs_lfp (fixedParameterMap CP.oA CX.oA F p)
    let new := CX.oA.omegaQbs_lfp (fixedParameterMap CP.oA CX.oA F (CP.toAction.act p d))
    ∃ δ : Δ, CX.toAction.act old δ = new ∧ (fun _ : ℝ => δ) ∈ CX.oΔ.M := by
  intro CX old new
  have h := omegaQbs_lfp_change_propagation CP CX (recursiveGroundAction_strict C ⊥) F dF p d
  dsimp only at h
  obtain ⟨_, h₁, h₂⟩ := h
  refine ⟨_, ?_, h₂⟩
  exact h₁

end Recursion

end CGB.GenerativeCausalDomain.MixedRecursiveDomain
