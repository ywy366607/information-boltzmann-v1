import CGBAxioms.GenerativeCausalDomain.V10_Grammar
import CGBAxioms.GenerativeCausalDomain.V9_V1EIntegration

/-! An induced law is genuine V8 program text and reaches the same V5 D and
V4 kernel as previous rounds. A registry miss is a partial arrow, not
guessed data. A zero result weight on a known port is a different case. -/
noncomputable section
open OmegaCompletePartialOrder
open scoped ENNReal BigOperators
namespace CGB.GenerativeCausalDomain.V10
open V8Change MixedRecursiveDomain OrderedPartiality RandomizedExpectation GeneratedOmegaQBS
local instance bridgeLift (X : Type*) [OmegaCompletePartialOrder X] :
    OmegaCompletePartialOrder (WithBot X) := orderedWithBotCPO X
local instance bridgeScalar : OmegaCompletePartialOrder ℝ≥0∞ := scalarCPO
local instance bridgeCarrier {A : Type*} [OmegaCompletePartialOrder A] (s : Set (ℝ → A)) :
    OmegaCompletePartialOrder (Carrier s) := carrierCPO s

abbrev LawTy := Ty.arr .int (.weighted .int)

def generatedLaw (base : Term (.int :: Γ) a) (p : Unary a .int)
    (fs : List (Feature (.int :: Γ))) (rows : List (Row (.int :: Γ))) : Term Γ LawTy :=
  .lam (inline (induce base p fs rows) (pack base fs))

theorem generatedLaw_run (base : Term (.int :: Γ) a) (p : Unary a .int)
    (fs : List (Feature (.int :: Γ))) (rows : List (Row (.int :: Γ)))
    (ρ : Env Γ) (x : Int) (s : Seed) :
    eval (generatedLaw base p fs rows) ρ x s =
      run (induce base p fs rows) (eval (pack base fs) (consEnv x ρ)) s :=
  congrFun (eval_call _ _ _) s

def objectLookupD (r : Registry Nat LawTy) :
    SemanticEdit V6.base V6.body :=
  V6.fromNat (liftOrdered V6.oD) (fun n =>
    match r n with
    | none => ⊥
    | some obj => ↑(realizeLaw signedCode obj.read))

theorem lookupD_absent (r : Registry Nat LawTy) (n : Nat) (h : r n = none) :
    (objectLookupD r).toHom n = ⊥ := by
  change (match r n with | none => (⊥ : WithBot V6.D) | some o => ↑(realizeLaw signedCode o.read)) = _
  rw [h]

theorem lookupD_install (r : Registry Nat LawTy) (n : Nat) (o : ObjectPort LawTy) :
    (objectLookupD (install r n o)).toHom n = ↑(realizeLaw signedCode o.read) := by
  change (match install r n o n with | none => (⊥ : WithBot V6.D) | some x => ↑(realizeLaw signedCode x.read)) = _
  simp [install]

theorem lookupD_install_other (r : Registry Nat LawTy) (n m : Nat) (o : ObjectPort LawTy)
    (h : m ≠ n) :
    (objectLookupD (install r n o)).toHom m = (objectLookupD r).toHom m := by
  have eq : install r n o m = r m := by simp [install,h]
  change (match install r n o m with | none => (⊥ : WithBot V6.D) | some x => ↑(realizeLaw signedCode x.read)) =
    (match r m with | none => (⊥ : WithBot V6.D) | some x => ↑(realizeLaw signedCode x.read))
  rw [eq]

def lawObject (t : Term Γ LawTy) (ρ : Env Γ) : ObjectPort LawTy :=
  ⟨Γ,LawTy,t,ρ,.var .here⟩

theorem synthesized_port_published_in_D (r : Registry Nat LawTy) (n : Nat)
    (base : Term (.int :: Γ) a) (p : Unary a .int) (fs : List (Feature (.int :: Γ)))
    (rows : List (Row (.int :: Γ))) (ρ : Env Γ) :
    (objectLookupD (install r n (lawObject (generatedLaw base p fs rows) ρ))).toHom n =
      ↑(realizeLaw signedCode (eval (generatedLaw base p fs rows) ρ)) :=
  lookupD_install r n _

theorem induced_call_expectation (base : Term (.int :: Γ) a) (p : Unary a .int)
    (fs : List (Feature (.int :: Γ))) (rows : List (Row (.int :: Γ)))
    (ρ : Env Γ) (q : V6.Query) (w : OmegaQBSHom V6.oD scalar) :
    ((V6.denotedKernel (lowerLaw signedCode (eval (generatedLaw base p fs rows) ρ))).toHom
      (V6.embedNat (V6.encodeQuery q))).val.toHom w =
      ∑ s : Seed, V6.massWeight (lowerLaw signedCode (eval (generatedLaw base p fs rows) ρ)) q s *
        w.toHom (V6.embedNat ((((lowerLaw signedCode (eval (generatedLaw base p fs rows) ρ)) q s).map
          V6.Outcome.value).getD 0)) := by
  rw [V6.denotedKernel_call,V6.denotedRow_test]

end CGB.GenerativeCausalDomain.V10
