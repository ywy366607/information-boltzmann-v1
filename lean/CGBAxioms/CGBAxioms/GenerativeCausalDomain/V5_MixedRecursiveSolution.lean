import CGBAxioms.GenerativeCausalDomain.V5_RecoveryCone
import CGBAxioms.GenerativeCausalDomain.V5_GeneratorRecovery
import CGBAxioms.GenerativeCausalDomain.V5_RestrictLift

noncomputable section
open OmegaCompletePartialOrder
open scoped ENNReal
namespace CGB.GenerativeCausalDomain.MixedRecursiveDomain
open OrderedPartiality PartialSemanticEP RandomizedExpectation GeneratedOmegaQBS
local instance : OmegaCompletePartialOrder ℝ≥0∞ := scalarCPO
local instance (X : Type*) [OmegaCompletePartialOrder X] :
    OmegaCompletePartialOrder (WithBot X) := orderedWithBotCPO X
local instance {A : Type*} [OmegaCompletePartialOrder A] (s : Set (ℝ → A)) :
    OmegaCompletePartialOrder (Carrier s) := carrierCPO s

universe u
variable (B : Obj.{u})

def shifted : DirectedEPSystem ℕ where
  directed i j := ⟨max i j, le_max_left i j, le_max_right i j⟩
  D n := (directed B).D (n+1)
  instCPO _ := inferInstance
  ep h := (directed B).ep (Nat.succ_le_succ h)
  ep_id n := (directed B).ep_id (n+1)
  ep_comp_e h h' := (directed B).ep_comp_e (Nat.succ_le_succ h) (Nat.succ_le_succ h')
  ep_comp_p h h' := (directed B).ep_comp_p (Nat.succ_le_succ h) (Nat.succ_le_succ h')

def shiftedPresentation : SemanticBilimit.Presentation (shifted B) where
  obj n := (presentation B).obj (n+1)
  e_mem h := (presentation B).e_mem (Nat.succ_le_succ h)
  p_mem h := (presentation B).p_mem (Nat.succ_le_succ h)

def shiftedBot : BilimitObj (shifted B) where
  val n := (⊥ : WithBot (stage B (n+1)).A)
  compat h := refinement_p_bot B (Nat.succ_le_succ h)

theorem stage_approx_mono {i j : ℕ} (h : i ≤ j) (d : WithBot (Domain B)) :
    (stageToDomain B i).toLifted.e.toHom ((stageToDomain B i).toLifted.p.toHom d) ≤
      (stageToDomain B j).toLifted.e.toHom ((stageToDomain B j).toLifted.p.toHom d) := by
  let C := canonicalCone B
  change (C.stage i).e.toHom ((C.stage i).p.toHom d) ≤
    (C.stage j).e.toHom ((C.stage j).p.toHom d)
  rw [C.embedding_coherent h, ← C.project_coherent h]
  exact (C.stage j).e.toHom.monotone (((directed B).ep h).deflate _)

def domainCone : SemanticBilimit.RecoveringCone (shiftedPresentation B) (liftOrdered (domainSpace B)) where
  stage n := (stageToDomain B (n+1)).toLifted
  project_coherent h := (canonicalCone B).project_coherent (Nat.succ_le_succ h)
  recover d z h := (canonicalCone B).recover d z (fun n =>
    (stage_approx_mono B (Nat.le_succ n) d).trans (h n))

abbrev generatedDomainSpace := generatedSpace B.space (domainSpace B)

def generatedStage (n : ℕ) : PartialSemanticEP (stage B (n+1)).space (generatedDomainSpace B) :=
  generatedEP B.space (stageToDomain B n)

theorem generatedStage_coherent {i j : ℕ} (h : i ≤ j) :
    generatedStage B i = (generatedStage B j).comp
      (partialRefinement B (i+1) (Nat.succ_le_succ h)) := by
  unfold generatedStage
  calc
    generatedEP B.space (stageToDomain B i) =
        generatedEP B.space ((stageToDomain B j).comp (partialRefinement B i h)) :=
      congrArg (generatedEP B.space) (stage_coherence B h)
    _ = _ := by rw [generated_comp, refinement_shift B h]; rfl

def truncateChain : Chain (OmegaQBSHom (domainSpace B) (liftOrdered (domainSpace B))) :=
  ⟨fun n => (stageToDomain B n).truncate, fun i j h d => stage_approx_mono B h (d : WithBot (Domain B))⟩

theorem truncateChain_sup : ωSup (truncateChain B) = pureHom (domainSpace B) := by
  apply OmegaQBSHom.ext
  intro d
  let c : Chain (WithBot (Domain B)) := ⟨fun n => ((truncateChain B) n).toHom d,
    fun i j h => (truncateChain B).monotone h d⟩
  change ωSup c = (d : WithBot (Domain B))
  apply le_antisymm
  · apply ωSup_le
    intro n
    exact (stageToDomain B n).deflate d
  · apply (canonicalCone B).recover
    intro n
    exact le_ωSup c n

def generatedCone : SemanticBilimit.RecoveringCone (shiftedPresentation B)
    (liftOrdered (generatedDomainSpace B)) where
  stage n := (generatedStage B n).toLifted
  project_coherent {i j} h x := by
    have he := congrArg PartialSemanticEP.toLifted (generatedStage_coherent B h)
    rw [toLifted_comp, partialRefinement_lifted] at he
    change (refinement B (i+1) (Nat.succ_le_succ h)).p.toHom
      ((generatedStage B j).toLifted.p.toHom x) = (generatedStage B i).toLifted.p.toHom x
    exact (congrArg (fun E : OmegaSemanticEP (liftOrdered (stage B (i+1)).space)
      (liftOrdered (generatedDomainSpace B)) => E.p.toHom x) he).symm
  recover w z h := generated_recovery B.space (stageToDomain B) (truncateChain B)
    (fun _ => rfl) (truncateChain_sup B) w z h

def foldLift : OmegaQBSHom (liftOrdered (generatedDomainSpace B)) (liftOrdered (domainSpace B)) :=
  (domainCone B).fromLimit.comp (generatedCone B).toLimit

def unfoldLift : OmegaQBSHom (liftOrdered (domainSpace B)) (liftOrdered (generatedDomainSpace B)) :=
  (generatedCone B).fromLimit.comp (domainCone B).toLimit

theorem foldLift_unfoldLift : (foldLift B).comp (unfoldLift B) =
    OmegaQBSHom.id (liftOrdered (domainSpace B)) := by
  apply OmegaQBSHom.ext
  intro d
  have h := congrArg (fun f : OmegaQBSHom (SemanticBilimit.space (shiftedPresentation B))
    (SemanticBilimit.space (shiftedPresentation B)) => f.toHom ((domainCone B).toLimit.toHom d))
    (generatedCone B).to_from
  change (generatedCone B).toLimit.toHom ((generatedCone B).fromLimit.toHom
    ((domainCone B).toLimit.toHom d)) = _ at h
  change (domainCone B).fromLimit.toHom ((generatedCone B).toLimit.toHom
    ((generatedCone B).fromLimit.toHom ((domainCone B).toLimit.toHom d))) = _
  rw [h]
  exact congrArg (fun f : OmegaQBSHom (liftOrdered (domainSpace B))
    (liftOrdered (domainSpace B)) => f.toHom d) (domainCone B).from_to

theorem unfoldLift_foldLift : (unfoldLift B).comp (foldLift B) =
    OmegaQBSHom.id (liftOrdered (generatedDomainSpace B)) := by
  apply OmegaQBSHom.ext
  intro d
  have h := congrArg (fun f : OmegaQBSHom (SemanticBilimit.space (shiftedPresentation B))
    (SemanticBilimit.space (shiftedPresentation B)) => f.toHom ((generatedCone B).toLimit.toHom d))
    (domainCone B).to_from
  change (domainCone B).toLimit.toHom ((domainCone B).fromLimit.toHom
    ((generatedCone B).toLimit.toHom d)) = _ at h
  change (generatedCone B).fromLimit.toHom ((domainCone B).toLimit.toHom
    ((domainCone B).fromLimit.toHom ((generatedCone B).toLimit.toHom d))) = _
  rw [h]
  exact congrArg (fun f : OmegaQBSHom (liftOrdered (generatedDomainSpace B))
    (liftOrdered (generatedDomainSpace B)) => f.toHom d) (generatedCone B).from_to

theorem foldLift_bot : (foldLift B).toHom ⊥ = ⊥ := by
  have h : (generatedCone B).toLimit.toHom ⊥ = shiftedBot B := by
    ext n
    rfl
  change (domainCone B).fromLimit.toHom ((generatedCone B).toLimit.toHom ⊥) = ⊥
  rw [h]
  change ωSup (⟨fun n => ((domainCone B).fromLimitChain n).toHom (shiftedBot B),
    fun i j hij => (domainCone B).fromLimitChain.monotone hij _⟩ : Chain (WithBot (Domain B))) = ⊥
  exact le_antisymm (ωSup_le _ _ (fun _ => le_rfl)) bot_le

theorem unfoldLift_bot : (unfoldLift B).toHom ⊥ = ⊥ := by
  have h : (domainCone B).toLimit.toHom ⊥ = shiftedBot B := by
    ext n
    rfl
  change (generatedCone B).fromLimit.toHom ((domainCone B).toLimit.toHom ⊥) = ⊥
  rw [h]
  change ωSup (⟨fun n => ((generatedCone B).fromLimitChain n).toHom (shiftedBot B),
    fun i j hij => (generatedCone B).fromLimitChain.monotone hij _⟩ : Chain (WithBot _)) = ⊥
  exact le_antisymm (ωSup_le _ _ (fun _ => le_rfl)) bot_le

/-- The fold and unfold on the unlifted equation, obtained by restricting
the strict isomorphisms, not by promoting failure to an extra constructor. -/
def fold : OmegaQBSHom (generatedDomainSpace B) (domainSpace B) :=
  restrictDefined (foldLift B) (preserves_defined_of_inverse _ _ (unfoldLift_foldLift B) (unfoldLift_bot B))

def unfoldDomain : OmegaQBSHom (domainSpace B) (generatedDomainSpace B) :=
  restrictDefined (unfoldLift B) (preserves_defined_of_inverse _ _ (foldLift_unfoldLift B) (foldLift_bot B))

theorem fold_unfold : (fold B).comp (unfoldDomain B) = OmegaQBSHom.id (domainSpace B) := by
  apply OmegaQBSHom.ext
  intro d
  apply WithBot.coe_injective
  change ((fold B).toHom ((unfoldDomain B).toHom d) : WithBot (Domain B)) = (d : WithBot (Domain B))
  unfold fold unfoldDomain
  rw [restrictDefined_coe, restrictDefined_coe]
  exact congrArg (fun f : OmegaQBSHom (liftOrdered (domainSpace B))
    (liftOrdered (domainSpace B)) => f.toHom (d : WithBot (Domain B))) (foldLift_unfoldLift B)

theorem unfold_fold : (unfoldDomain B).comp (fold B) = OmegaQBSHom.id (generatedDomainSpace B) := by
  apply OmegaQBSHom.ext
  intro d
  apply WithBot.coe_injective
  change ((unfoldDomain B).toHom ((fold B).toHom d) : WithBot (B.A ⊕ ((Domain B × Domain B) ⊕ OmegaQBSHom (domainSpace B) (statisticalSpace (domainSpace B))))) = _
  unfold fold unfoldDomain
  rw [restrictDefined_coe, restrictDefined_coe]
  exact congrArg (fun f : OmegaQBSHom (liftOrdered (generatedDomainSpace B))
    (liftOrdered (generatedDomainSpace B)) => f.toHom d) (unfoldLift_foldLift B)

/-- Actual existence on the given ωQBS B, using the existing statistical
carrier in the exponential and precisely three unlifted summands. -/
theorem mixed_recursive_solution :
    ∃ (D : Obj.{u}) (fold : OmegaQBSHom (generatedSpace B.space D.space) D.space)
      (unfoldD : OmegaQBSHom D.space (generatedSpace B.space D.space)),
      fold.comp unfoldD = OmegaQBSHom.id D.space ∧
      unfoldD.comp fold = OmegaQBSHom.id (generatedSpace B.space D.space) :=
  ⟨⟨Domain B, inferInstance, domainSpace B⟩, fold B, unfoldDomain B, fold_unfold B, unfold_fold B⟩

end CGB.GenerativeCausalDomain.MixedRecursiveDomain
