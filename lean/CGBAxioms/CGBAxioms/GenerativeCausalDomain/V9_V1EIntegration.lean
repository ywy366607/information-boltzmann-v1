import CGBAxioms.GenerativeCausalDomain.V8_Unified
import CGBAxioms.GenerativeCausalDomain.V9_Unified
import CGBAxioms.GenerativeCausalDomain.V5_ConcreteRecursiveChange

/-!
A V9 generator edit takes place at a fixed syntax judgment. Its observable
result in the common D may subsequently be transported across types using
the V1E edit category and V4's original partial statistical map. This does
not infer a cross-type source rewrite or a correspondence between interfaces.
-/
noncomputable section
open OmegaCompletePartialOrder
open scoped ENNReal BigOperators
namespace CGB.GenerativeCausalDomain.V9Integration
open MixedRecursiveDomain OrderedPartiality RandomizedExpectation GeneratedOmegaQBS
open V8Change V9StructuralEdit

local instance statLiftCPO (X : Type*) [OmegaCompletePartialOrder X] :
    OmegaCompletePartialOrder (WithBot X) := orderedWithBotCPO X
local instance statScalarCPO : OmegaCompletePartialOrder ℝ≥0∞ := scalarCPO
local instance statCarrierCPO {X : Type*} [OmegaCompletePartialOrder X] (s : Set (ℝ → X)) :
    OmegaCompletePartialOrder (Carrier s) := carrierCPO s

/-- An edited higher-order value is read by V1E's actual cross-type
D-to-generator arrow, revealing the fresh edited kernel, not a second D. -/
theorem structural_law_unfold_edit {t : Term Γ (.arr .int (.weighted a))} (d : Edit t)
    (code : Val a → Nat) (ρ : Env Γ) (dρ : DEnv Γ) (σ : Env Γ)
    (h : EnvValid ρ dρ σ) :
    (unfoldEdit V6.base).toHom (realizeLaw code (patch _ (eval t ρ) (propagate d ρ dρ))) =
      (pureHom (generatedDomainSpace V6.base)).toHom
        (.inr (.inr (V6.denotedKernel (lowerLaw code (eval (target d) σ))))) := by
  rw [realize_structural_law d code ρ dρ σ h]
  exact congrArg (pureHom (generatedDomainSpace V6.base)).toHom
    (V6.encodeClosure_unfold (lowerLaw code (eval (target d) σ)))

/-- Executing a structural edit then transporting the observed law across
types agrees with transport of fresh execution. Failures and weights use
V4's partial transport throughout, with no normalization. -/
theorem structural_call_cross_type {t : Term Γ (.arr .int (.weighted a))} (d : Edit t)
    (code : Val a → Nat) (ρ : Env Γ) (dρ : DEnv Γ) (σ : Env Γ)
    (h : EnvValid ρ dρ σ) (q : V6.Query) {Y Z : Obj}
    (f : SemanticEdit V6.body Y) (g : SemanticEdit Y Z) :
    (statisticalPartialMap (semanticEditCategory.compEdit f g)).toHom
      ((V6.denotedKernel (lowerLaw code (patch _ (eval t ρ) (propagate d ρ dρ)))).toHom
        (V6.embedNat (V6.encodeQuery q))) =
      (statisticalPartialMap g).toHom ((statisticalPartialMap f).toHom
        (V6.denotedRow (lowerLaw code (eval (target d) σ)) q)) := by
  rw [propagate_correct d ρ dρ σ h, V6.denotedKernel_call]
  change (statisticalPartialMap ((bindHom g).comp f)).toHom _ = _
  rw [statisticalPartialMap_comp]
  rfl

end CGB.GenerativeCausalDomain.V9Integration
