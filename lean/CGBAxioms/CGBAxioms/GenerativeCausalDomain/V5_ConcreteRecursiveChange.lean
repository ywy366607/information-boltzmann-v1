import CGBAxioms.GenerativeCausalDomain.V5_UnifiedSemantics

/-! Nonzero V1E change propagates through a two-stage recursive register
using values of the actual solved recursive domain. -/
noncomputable section
open OmegaCompletePartialOrder MeasureTheory
open scoped ENNReal
namespace CGB.GenerativeCausalDomain.MixedRecursiveDomain
open OrderedPartiality RandomizedExpectation
local instance v5ExampleScalarCPO : OmegaCompletePartialOrder ℝ≥0∞ := scalarCPO
local instance v5ExampleLiftCPO (X : Type*) [OmegaCompletePartialOrder X] :
    OmegaCompletePartialOrder (WithBot X) := orderedWithBotCPO X

/-- Increasing a base scalar by taking its maximum is a nonlinear, ordered
action with genuine zero change and a nonzero update 0 → 1. -/
def maxGroundAction : OmegaQBSChangeAction ℝ≥0∞ ℝ≥0∞ where
  oA := scalar
  oΔ := scalar
  toAction := {
    zero := 0
    comp := max
    act := max
    act_zero := fun x => max_eq_left zero_le
    act_comp := fun x a b => (max_assoc x a b).symm
    zero_comp := fun d => max_eq_right zero_le
    comp_zero := fun d => max_eq_left zero_le
    comp_assoc := fun a b c => max_assoc a b c }
  actHom := {
    toHom := {
      toFun := fun p => max p.1 p.2
      monotone' := fun _ _ h => max_le_max h.1 h.2
      map_ωSup' := by
        intro c
        let a := c.map OrderHom.fst
        let b := c.map OrderHom.snd
        let t : Chain ℝ≥0∞ := ⟨fun n => max (a n) (b n),fun i j h =>
          max_le_max (a.monotone h) (b.monotone h)⟩
        change max (ωSup a) (ωSup b) = ωSup t
        apply le_antisymm
        · apply max_le
          · exact ωSup_le a _ (fun n => (le_max_left (a n) (b n)).trans (le_ωSup t n))
          · exact ωSup_le b _ (fun n => (le_max_right (a n) (b n)).trans (le_ωSup t n))
        · exact ωSup_le t _ (fun n => max_le_max (le_ωSup a n) (le_ωSup b n)) }
    map_mem h := (show Measurable _ from h.1).max (show Measurable _ from h.2) }
  actHom_eq _ _ := rfl

abbrev maxBase := groundObj maxGroundAction
abbrev maxAction := recursiveGroundAction maxGroundAction
abbrev MaxValue := WithBot (Domain maxBase)
abbrev registerAction := maxAction.prod maxAction

def groundValue (x : ℝ≥0∞) : MaxValue :=
  (foldLift maxBase).toHom ((Sum.inl x : Generated (A := ℝ≥0∞) (recursiveObj maxBase)) :
    WithBot (Generated (A := ℝ≥0∞) (recursiveObj maxBase)))

theorem groundValue_injective : Function.Injective groundValue := by
  have h : Function.LeftInverse (unfoldLift maxBase).toHom (foldLift maxBase).toHom := fun x =>
    congrArg (fun f : OmegaQBSHom (liftOrdered (generatedDomainSpace maxBase))
      (liftOrdered (generatedDomainSpace maxBase)) => f.toHom x) (unfoldLift_foldLift maxBase)
  intro a b he
  exact Sum.inl.inj (WithBot.coe_injective (h.injective he))

theorem groundValue_change : maxAction.toAction.act (groundValue 0) 1 = groundValue 1 := by
  have h : maxAction.toAction.act (groundValue 0) 1 = groundValue (max 0 1) :=
    ((foldChange maxGroundAction).deriv.change_law
      ((Sum.inl 0 : Generated (A := ℝ≥0∞) (recursiveObj maxBase)) :
        WithBot (Generated (A := ℝ≥0∞) (recursiveObj maxBase))) 1).symm
  exact h.trans (congrArg groundValue (max_eq_right zero_le))

/-- One recursive iteration copies the input to the first register and the
old first register to the second. The delta follows exactly the same graph. -/
def registerStep :
    OmegaQBSHom (maxAction.prod registerAction).oA registerAction.oA :=
  let p := OmegaQBS.omegaQbsFst maxAction.oA registerAction.oA
  let q := OmegaQBS.omegaQbsSnd maxAction.oA registerAction.oA
  OmegaQBS.omegaQbsPair p ((OmegaQBS.omegaQbsFst maxAction.oA maxAction.oA).comp q)

def registerDerivative :
    OmegaQBSChangeDeriv (maxAction.prod registerAction) registerAction registerStep where
  dfHom :=
    let S := OmegaQBS.omegaQbsSnd (maxAction.prod registerAction).oA (maxAction.prod registerAction).oΔ
    let p := OmegaQBS.omegaQbsFst maxAction.oΔ registerAction.oΔ
    let q := OmegaQBS.omegaQbsSnd maxAction.oΔ registerAction.oΔ
    (OmegaQBS.omegaQbsPair p ((OmegaQBS.omegaQbsFst maxAction.oΔ maxAction.oΔ).comp q)).comp S
  deriv := {
    df := fun _ d => (d.1, d.2.1)
    map_zero _ := rfl
    change_law _ _ := rfl
    map_comp _ _ _ := rfl }
  dfHom_eq _ _ := rfl

theorem register_lfp (p : MaxValue) :
    registerAction.oA.omegaQbs_lfp
      (fixedParameterMap maxAction.oA registerAction.oA registerStep p) = (p,p) := by
  let f := fixedParameterMap maxAction.oA registerAction.oA registerStep p
  have h := (OmegaQBS.omegaQbs_lfp_sound registerAction.oA f).1
  change (p,(registerAction.oA.omegaQbs_lfp f).1) = registerAction.oA.omegaQbs_lfp f at h
  have h₁ := congrArg Prod.fst h
  have h₂ := congrArg Prod.snd h
  exact Prod.ext h₁.symm (h₁.trans h₂).symm

/-- A real nonzero V1E delta crosses the fold and changes even the second
register of the least fixed point. The witness is the coupled iteration's
delta, not a hand-chosen output replacement. -/
theorem two_step_nonzero_recursive_change :
    ∃ δ : ℝ≥0∞ × ℝ≥0∞,
      registerAction.toAction.act (groundValue 0,groundValue 0) δ =
        (groundValue 1,groundValue 1) ∧ δ.2 ≠ 0 ∧
        (fun _ : ℝ => δ) ∈ registerAction.oΔ.M := by
  have hbot : registerAction.toAction.act ⊥ ⊥ = ⊥ :=
    Prod.ext (recursiveGroundAction_strict maxGroundAction 0)
      (recursiveGroundAction_strict maxGroundAction 0)
  have h := omegaQbs_lfp_change_propagation maxAction registerAction hbot
    registerStep registerDerivative (groundValue 0) 1
  dsimp only at h
  obtain ⟨_, h₁, h₂⟩ := h
  change registerAction.toAction.act
    (registerAction.oA.omegaQbs_lfp (fixedParameterMap maxAction.oA registerAction.oA registerStep (groundValue 0))) _ =
    registerAction.oA.omegaQbs_lfp
      (fixedParameterMap maxAction.oA registerAction.oA registerStep
        (maxAction.toAction.act (groundValue 0) 1)) at h₁
  rw [groundValue_change, register_lfp, register_lfp] at h₁
  refine ⟨_, h₁, ?_, h₂⟩
  intro hn
  have he := congrArg Prod.snd h₁
  change maxAction.toAction.act (groundValue 0) _ = groundValue 1 at he
  rw [hn] at he
  change maxAction.toAction.act (groundValue 0) maxAction.toAction.zero = groundValue 1 at he
  rw [maxAction.toAction.act_zero] at he
  exact zero_ne_one (groundValue_injective he)

end CGB.GenerativeCausalDomain.MixedRecursiveDomain
