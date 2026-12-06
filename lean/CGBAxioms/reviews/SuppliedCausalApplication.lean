import CGBAxioms.GenerativeCausalDomain.V9_StructuralEdit

/-! A typed supplied port in the V8/V9 finite calculus. A proposed consequence
    can fill the port until real evidence supplies it. The continuation is
    shared by the two cases. This models evaluation, not world authorization. -/
namespace CGB.GenerativeCausalDomain.SuppliedCausalApplication
open V8Change V9StructuralEdit

def supply {Γ : List Ty} {a : Ty} (present : Term Γ .int)
    (forecast witness : Term Γ a) : Term Γ a :=
  .ifZero present forecast witness

theorem continue_from_witness {Γ : List Ty} {a b : Ty}
    (k : Term Γ (.arr a b)) (present : Term Γ .int)
    (forecast witness : Term Γ a) (ρ : Env Γ)
    (h : eval present ρ ≠ 0) :
    eval (Term.app k (supply present forecast witness)) ρ =
      eval (Term.app k witness) ρ := by
  simp [supply, eval, h]

theorem propagate_with_supplied_port {Γ : List Ty} {a b : Ty}
    (k : Term Γ (.arr a b)) (present : Term Γ .int)
    {forecast witness : Term Γ a} (d : Edit forecast)
    (ρ : Env Γ) (dρ : DEnv Γ) (σ : Env Γ) (h : EnvValid ρ dρ σ)
    (hasWitness : eval present σ ≠ 0) :
    patch b (eval (Term.app k (supply present forecast witness)) ρ)
      (propagate (t := Term.app k (supply present forecast witness))
        (Edit.app .keep (Edit.branch .keep d .keep)) ρ dρ) =
      eval (Term.app k witness) σ := by
  rw [propagate_correct _ _ _ _ h]
  simp [target, eval, hasWitness]

end CGB.GenerativeCausalDomain.SuppliedCausalApplication

#print axioms CGB.GenerativeCausalDomain.SuppliedCausalApplication.continue_from_witness
#print axioms CGB.GenerativeCausalDomain.SuppliedCausalApplication.propagate_with_supplied_port
