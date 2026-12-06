import CGBAxioms.GenerativeCausalDomain.V9_StructuralEdit
import CGBAxioms.GenerativeCausalDomain.V8_GenerativeChangeBridge

/-! A finite-code realization using the existing V6 construction into D.
The edit calculus keeps its result type. The observation encoder below is
not a cross-type edit or a transport for arbitrary elements of D. -/
open scoped ENNReal BigOperators
open OmegaCompletePartialOrder
namespace CGB.GenerativeCausalDomain.V9StructuralEdit
open V8Change MixedRecursiveDomain RandomizedExpectation GeneratedOmegaQBS

noncomputable section

local instance bridgeWeightCPO : OmegaCompletePartialOrder ℝ≥0∞ := scalarCPO
local instance bridgeCarrierCPO {A : Type*} [OmegaCompletePartialOrder A] (s : Set (ℝ → A)) :
    OmegaCompletePartialOrder (Carrier s) := carrierCPO s

theorem realize_structural_pair {t : Term Γ (.prod .int .int)} (d : Edit t)
    (ρ : Env Γ) (dρ : DEnv Γ) (σ : Env Γ) (h : EnvValid ρ dρ σ) :
    realizeIntPair (patch _ (eval t ρ) (propagate d ρ dρ)) =
      realizeIntPair (eval (target d) σ) :=
  congrArg realizeIntPair (propagate_correct d ρ dρ σ h)

theorem realize_structural_law {t : Term Γ (.arr .int (.weighted a))} (d : Edit t)
    (code : Val a → Nat) (ρ : Env Γ) (dρ : DEnv Γ) (σ : Env Γ) (h : EnvValid ρ dρ σ) :
    realizeLaw code (patch _ (eval t ρ) (propagate d ρ dρ)) =
      realizeLaw code (eval (target d) σ) :=
  congrArg (realizeLaw code) (propagate_correct d ρ dρ σ h)

/-- Every admissible V6 observation gives the expectation of the edited
program. This uses the original V6/V4 kernel rather than a replacement carrier. -/
theorem structural_call_expectation {t : Term Γ (.arr .int (.weighted a))} (d : Edit t)
    (code : Val a → Nat) (ρ : Env Γ) (dρ : DEnv Γ) (σ : Env Γ)
    (h : EnvValid ρ dρ σ) (q : V6.Query) (w : OmegaQBSHom V6.oD scalar) :
    ((V6.denotedKernel (lowerLaw code (patch _ (eval t ρ) (propagate d ρ dρ)))).toHom
      (V6.embedNat (V6.encodeQuery q))).val.toHom w =
      ∑ s : Seed, V6.massWeight (lowerLaw code (eval (target d) σ)) q s *
        w.toHom (V6.embedNat
          ((((lowerLaw code (eval (target d) σ)) q s).map V6.Outcome.value).getD 0)) := by
  rw [propagate_correct d ρ dρ σ h, V6.denotedKernel_call, V6.denotedRow_test]

end

def emptyEnv : Env [] := fun v => nomatch v
def emptyDEnv : DEnv [] := fun v => nomatch v

theorem emptyValid : EnvValid emptyEnv emptyDEnv emptyEnv := fun v => nomatch v

def fixedLoop : Term [] .int := .loop 2 (.lit 1) (.add (.var .here) (.lit 1))

def fixedLoopEdit : Edit fixedLoop := .loop (.literal 3) (.add .keep (.literal 2))

/-- The loop bound is unchanged, so the edit uses the step-by-step compiler
rather than the resize fallback. -/
theorem fixed_loop_edit_executes :
    eval fixedLoop emptyEnv = 3 ∧
    propagate fixedLoopEdit emptyEnv emptyDEnv = 4 ∧
    eval (target fixedLoopEdit) emptyEnv = 7 := by decide

def exampleLaw : Term [] (.arr .int (.weighted .int)) :=
  .lam (.ifZero (.lit 0) (.score 0 (.pure (.var .here)))
    (.score 3 (.pure (.loop 1 (.var .here) (.add (.var .here) (.lit 1))))))

/-- The body, guard outcome, iteration count, and loop update all change
without changing the type of the law. -/
def exampleEdit : Edit exampleLaw :=
  .lam (.branch (.literal 1) .keep
    (.score 3 (.pure (.resize 3 .keep (.add .keep (.literal 2))))))

theorem example_edits_live_call :
    eval exampleLaw emptyEnv 4 2 = (4,0) ∧
    patch (.weighted .int) (eval exampleLaw emptyEnv 4)
      (propagate exampleEdit emptyEnv emptyDEnv 4 1) 2 = (11,3) := by decide

theorem example_changes_v6_row :
    lowerLaw signedCode (eval exampleLaw emptyEnv) ⟨8,0⟩ 2 = none ∧
    lowerLaw signedCode
      (patch _ (eval exampleLaw emptyEnv) (propagate exampleEdit emptyEnv emptyDEnv))
      ⟨8,0⟩ 2 = some ⟨20,3⟩ := by decide

theorem example_changes_recursive_domain :
    realizeLaw signedCode (eval exampleLaw emptyEnv) ≠
      realizeLaw signedCode
        (patch _ (eval exampleLaw emptyEnv) (propagate exampleEdit emptyEnv emptyDEnv)) := by
  rw [realize_structural_law exampleEdit signedCode _ _ _ emptyValid]
  apply V6.observations_separate_closures ⟨8,0⟩
  rw [V6.observeMass_formula, V6.observeMass_formula]
  have ho (s : Seed) :
      (((lowerLaw signedCode (eval exampleLaw emptyEnv)) ⟨8,0⟩ s).map
        V6.Outcome.weight16).getD 0 = 0 := rfl
  have hn (s : Seed) :
      (((lowerLaw signedCode (eval (target exampleEdit) emptyEnv)) ⟨8,0⟩ s).map
        V6.Outcome.weight16).getD 0 = 3 := rfl
  simp_rw [ho, hn]
  norm_num [Fin.sum_univ_succ]

end CGB.GenerativeCausalDomain.V9StructuralEdit
