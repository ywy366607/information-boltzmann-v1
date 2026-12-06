import CGBAxioms.GenerativeCausalDomain.V5_DefinedLimit
import CGBAxioms.GenerativeCausalDomain.V5_GeneratorLaws

noncomputable section
open OmegaCompletePartialOrder
namespace CGB.GenerativeCausalDomain.MixedRecursiveDomain
open OrderedPartiality PartialSemanticEP
local instance (X : Type*) [OmegaCompletePartialOrder X] :
    OmegaCompletePartialOrder (WithBot X) := orderedWithBotCPO X

universe u
variable (B : Obj.{u})

theorem partialRefinement_lifted (i : ℕ) {j : ℕ} (h : i ≤ j) :
    (partialRefinement B i h).toLifted = refinement B i h := rfl

theorem refinement_shift {i j : ℕ} (h : i ≤ j) :
    partialRefinement B (i+1) (Nat.succ_le_succ h) =
      generatedEP B.space (partialRefinement B i h) := by
  induction h with
  | refl => rw [partialRefinement_refl, partialRefinement_refl, generated_id]; rfl
  | @step k h ih =>
    rw [show Nat.succ_le_succ (Nat.le_succ_of_le h) =
      Nat.le_succ_of_le (Nat.succ_le_succ h) from rfl,
      partialRefinement_succ B (i+1) (k+1) (Nat.succ_le_succ h),
      partialRefinement_succ B i k h, generated_comp, ih]
    rfl

theorem embedding_bot (n : ℕ) :
    (SemanticBilimit.embedding (presentation B) n).toHom (⊥ : WithBot (stage B n).A) = limitBot B := by
  ext j
  let h := Classical.choose_spec ((directed B).directed n j)
  change (refinement B j h.2).p.toHom ((refinement B n h.1).e.toHom ⊥) =
    (⊥ : WithBot (stage B j).A)
  rw [refinement_e_bot, refinement_p_bot]

theorem realize_stage_embed (n : ℕ) (a : WithBot (stage B n).A) :
    (realize B).toHom ((stageToDomain B n).toLifted.e.toHom a) =
      (SemanticBilimit.embedding (presentation B) n).toHom a := by
  cases a with
  | bot => exact (embedding_bot B n).symm
  | coe x => rfl

theorem realize_stage_project (n : ℕ) (d : WithBot (Domain B)) :
    (stageToDomain B n).toLifted.p.toHom d =
      (SemanticBilimit.projection (presentation B) n).toHom ((realize B).toHom d) := by
  cases d with
  | bot => rfl
  | coe x => rfl

def canonicalCone : SemanticBilimit.RecoveringCone (presentation B) (liftOrdered (domainSpace B)) where
  stage n := (stageToDomain B n).toLifted
  project_coherent h d := by
    change (refinement B _ h).p.toHom ((stageToDomain B _).toLifted.p.toHom d) =
      (stageToDomain B _).toLifted.p.toHom d
    rw [realize_stage_project, realize_stage_project]
    exact ((realize B).toHom d).compat h
  recover := by
    intro d z h
    apply (realize_le B).mp
    intro n
    have hle := (realize B).toHom.monotone (h n)
    have hle' : (SemanticBilimit.embedding (presentation B) n).toHom (((realize B).toHom d).val n)
        ≤ (realize B).toHom z := by
      calc
        _ = (SemanticBilimit.embedding (presentation B) n).toHom
            ((stageToDomain B n).toLifted.p.toHom d) :=
          congrArg (SemanticBilimit.embedding (presentation B) n).toHom
            (realize_stage_project B n d).symm
        _ = (realize B).toHom ((stageToDomain B n).toLifted.e.toHom
            ((stageToDomain B n).toLifted.p.toHom d)) :=
          (realize_stage_embed B n ((stageToDomain B n).toLifted.p.toHom d)).symm
        _ ≤ _ := hle
    have hp := (SemanticBilimit.projection (presentation B) n).toHom.monotone hle' 
    have hr := (SemanticBilimit.stageEP (presentation B) n).retract
      (((realize B).toHom d).val n)
    change (SemanticBilimit.projection (presentation B) n).toHom
      ((SemanticBilimit.embedding (presentation B) n).toHom (((realize B).toHom d).val n))
      = _ at hr
    change (SemanticBilimit.projection (presentation B) n).toHom
      ((SemanticBilimit.embedding (presentation B) n).toHom (((realize B).toHom d).val n))
      ≤ ((realize B).toHom z).val n at hp
    rw [hr] at hp
    exact hp

theorem total_eq_of_p_eq {X Y : Type*} [OmegaCompletePartialOrder X]
    [OmegaCompletePartialOrder Y] {oX : OmegaQBS X} {oY : OmegaQBS Y}
    {E F : OmegaSemanticEP oX oY} (h : E.p = F.p) : E = F := by
  apply total_eq_of_e_eq
  apply OmegaQBSHom.ext
  intro x
  apply le_antisymm
  · apply (E.adjunction _ _).mpr
    rw [h]
    exact (F.retract x).ge
  · apply (F.adjunction _ _).mpr
    rw [← h]
    exact (E.retract x).ge

theorem partial_eq_of_p_eq {X Y : Type*} [OmegaCompletePartialOrder X]
    [OmegaCompletePartialOrder Y] {oX : OmegaQBS X} {oY : OmegaQBS Y}
    {E F : PartialSemanticEP oX oY} (h : E.p = F.p) : E = F := by
  apply eq_of_e_eq
  have he : E.toLifted = F.toLifted := total_eq_of_p_eq (congrArg bindHom h)
  apply OmegaQBSHom.ext
  intro x
  exact WithBot.coe_injective
    (congrArg (fun A : OmegaSemanticEP (liftOrdered oX) (liftOrdered oY) =>
      A.e.toHom (x : WithBot X)) he)

theorem stage_coherence {i j : ℕ} (h : i ≤ j) :
    stageToDomain B i = (stageToDomain B j).comp (partialRefinement B i h) := by
  apply partial_eq_of_p_eq
  apply OmegaQBSHom.ext
  intro d
  have he := (canonicalCone B).project_coherent h (d : WithBot (Domain B))
  change (refinement B i h).p.toHom ((stageToDomain B j).p.toHom d) =
    (stageToDomain B i).p.toHom d at he
  rw [← partialRefinement_lifted] at he
  exact he.symm

end CGB.GenerativeCausalDomain.MixedRecursiveDomain
