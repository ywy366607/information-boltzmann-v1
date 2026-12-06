
import CGBAxioms.GenerativeCausalDomain.V8_GenerativeChange
import CGBAxioms.GenerativeCausalDomain.V6_ClosureDenotation

/-! Realization of generated first-class weighted laws in the existing V6
finite-code interface, hence via V5's actual exponential constructor into D
with the exact V4 statistical carrier. The four scenarios are held fixed
during a paired replay. This is not independent tensorial bind. -/
noncomputable section
open scoped ENNReal BigOperators
open OmegaCompletePartialOrder
namespace CGB.GenerativeCausalDomain.V8Change
open MixedRecursiveDomain RandomizedExpectation GeneratedOmegaQBS

local instance bridgeWeightCPO : OmegaCompletePartialOrder ℝ≥0∞ := scalarCPO
local instance bridgeCarrierCPO {A : Type*} [OmegaCompletePartialOrder A] (s : Set (ℝ → A)) :
    OmegaCompletePartialOrder (Carrier s) := carrierCPO s

def signedCode : Int → Nat
  | .ofNat n => 2*n
  | .negSucc n => 2*n+1

def signedDecode (n : Nat) : Int :=
  if n % 2 = 0 then Int.ofNat (n/2) else Int.negSucc (n/2)

@[simp] theorem signedDecode_code (x : Int) : signedDecode (signedCode x) = x := by
  cases x with
  | ofNat n =>
    have hm : (2*n) % 2 = 0 := by omega
    have hd : (2*n) / 2 = n := by omega
    simp [signedDecode,signedCode,hm,hd]
  | negSucc n =>
    have hm : (2*n+1) % 2 ≠ 0 := by omega
    have hd : (2*n+1) / 2 = n := by omega
    simp [signedDecode,signedCode,hm,hd]

def realizeGroundInt (x : Int) : V6.D := V6.embedNat (signedCode x)

def realizeIntPair (p : Val (.prod .int .int)) : V6.D :=
  (fold V6.base).toHom (.inr (.inl (realizeGroundInt p.1,realizeGroundInt p.2)))

/-- Actual unlifted product constructor, not an integer encoding of the
two-component value as one leaf. -/
theorem realizeIntPair_unfold (p : Val (.prod .int .int)) :
    (unfoldDomain V6.base).toHom (realizeIntPair p) =
      .inr (.inl (realizeGroundInt p.1,realizeGroundInt p.2)) :=
  congrArg (fun f : OmegaQBSHom (generatedDomainSpace V6.base) (generatedDomainSpace V6.base) =>
    f.toHom (.inr (.inl (realizeGroundInt p.1,realizeGroundInt p.2)))) (unfold_fold V6.base)

theorem realize_pair_change (t : Term Γ (.prod .int .int))
    (ρ : Env Γ) (dρ : DEnv Γ) (σ : Env Γ) (h : EnvValid ρ dρ σ) :
    realizeIntPair (patch _ (eval t ρ) (derive t ρ dρ)) =
      realizeIntPair (eval t σ) :=
  congrArg realizeIntPair (derive_correct t ρ dρ σ h)

/-- Representation boundary: a generator's observable result is explicitly
encoded as natural-number data; an integer argument is losslessly encoded in
the query's threshold field, with the other query field not used here.
A zero scenario weight is a failed row, never a renormalization. -/
def lowerLaw {a : Ty} (encodeResult : Val a → Nat)
    (f : Val (.arr .int (.weighted a))) : V6.Closure :=
  fun q s =>
    let p := f (signedDecode q.threshold) s
    if p.2 = 0 then none else some ⟨encodeResult p.1,p.2⟩

theorem lowerLaw_exact {a : Ty} (code : Val a → Nat)
    (f : Val (.arr .int (.weighted a))) (x : Int) (s : Seed) :
    lowerLaw code f ⟨signedCode x,0⟩ s =
      if (f x s).2 = 0 then none else some ⟨code (f x s).1,(f x s).2⟩ := by
  simp [lowerLaw]

def realizeLaw {a : Ty} (code : Val a → Nat) (f : Val (.arr .int (.weighted a))) : V6.D :=
  V6.encodeClosure (lowerLaw code f)

/-- Applying the synthesized discrete update realizes precisely the same
higher-order constructor as recompilation in the changed context. -/
theorem realize_compiled_change {a : Ty} (code : Val a → Nat)
    (t : Term Γ (.arr .int (.weighted a))) (ρ : Env Γ) (dρ : DEnv Γ) (σ : Env Γ)
    (h : EnvValid ρ dρ σ) :
    realizeLaw code (patch _ (eval t ρ) (derive t ρ dρ)) =
      realizeLaw code (eval t σ) :=
  congrArg (realizeLaw code) (derive_correct t ρ dρ σ h)

/-- Each call also keeps the exact V6 statistical denotation, for every
admissible observation, not just one sample or one selected test. -/
theorem compiled_call_expectation {a : Ty} (code : Val a → Nat)
    (t : Term Γ (.arr .int (.weighted a))) (ρ : Env Γ) (dρ : DEnv Γ) (σ : Env Γ)
    (h : EnvValid ρ dρ σ) (q : V6.Query) (w : OmegaQBSHom V6.oD scalar) :
    ((V6.denotedKernel (lowerLaw code (patch _ (eval t ρ) (derive t ρ dρ)))).toHom
      (V6.embedNat (V6.encodeQuery q))).val.toHom w =
      ∑ s : Seed, V6.massWeight (lowerLaw code (eval t σ)) q s *
        w.toHom (V6.embedNat
          ((((lowerLaw code (eval t σ)) q s).map V6.Outcome.value).getD 0)) := by
  rw [derive_correct t ρ dρ σ h,V6.denotedKernel_call,V6.denotedRow_test]

def switchLaw : Term testCtx (.arr .int (.weighted .int)) :=
  .lam (.ifZero (.var (.there .here)) (.score 0 (.pure (.lit 77)))
    (.bind (.score 3 (.draw (fun s => s.val))) (.pure (.add (.var .here)
      (.loop 2 (.var (.there .here)) (.add (.var .here)
        (.var (.there (.there (.there .here))))))))))

theorem context_update : EnvValid (testEnv 0) (testDelta 1) (testEnv 1) := by
  intro a v
  cases v with
  | here => rfl
  | there v => nomatch v

/-- An actually synthesized guard change, recursive accumulation, and a
weighted higher-order result. An old same-scenario call fails, while the
patched call returns encoded 6 with weight 3/16. -/
theorem concrete_guarded_delta :
    lowerLaw signedCode (eval switchLaw (testEnv 0)) ⟨4,0⟩ 2 = none ∧
    lowerLaw signedCode
      (patch _ (eval switchLaw (testEnv 0)) (derive switchLaw (testEnv 0) (testDelta 1)))
      ⟨4,0⟩ 2 = some ⟨12,3⟩ := by decide

/-- The effect in this example distinguishes actual closures in the solved
recursive domain, rather than merely two representations of one function. -/
theorem concrete_guarded_nonzero_in_D :
    realizeLaw signedCode (eval switchLaw (testEnv 0)) ≠
      realizeLaw signedCode
        (patch _ (eval switchLaw (testEnv 0)) (derive switchLaw (testEnv 0) (testDelta 1))) := by
  rw [realize_compiled_change signedCode switchLaw _ _ _ context_update]
  apply V6.observations_separate_closures ⟨4,0⟩
  rw [V6.observeMass_formula,V6.observeMass_formula]
  have h₀ (s : Seed) :
      (((lowerLaw signedCode (eval switchLaw (testEnv 0))) ⟨4,0⟩ s).map
        V6.Outcome.weight16).getD 0 = 0 := rfl
  have h₁ (s : Seed) :
      (((lowerLaw signedCode (eval switchLaw (testEnv 1))) ⟨4,0⟩ s).map
        V6.Outcome.weight16).getD 0 = 3 := rfl
  simp_rw [h₀,h₁]
  norm_num [Fin.sum_univ_succ]

end CGB.GenerativeCausalDomain.V8Change

