/-! Execution provenance supplies a distinction an outcome model cannot recover
    from the composed world transition alone. -/

namespace ActionCausalEvidence

structure Action where
  revision : Nat
  recipient : Nat
  expression : List Nat
  deriving DecidableEq

def eligible (evaluated dispatched : Action) : Prop :=
  evaluated = dispatched

theorem reroute_requires_fresh_evaluation (a b : Action)
    (changed : a.recipient ≠ b.recipient) : ¬ eligible a b := by
  intro sameAction
  exact changed (congrArg Action.recipient sameAction)

-- A faithful body in a world that flips the outcome and a rerouting body
-- in a faithful world give precisely the same observations for every proposal.
def run (dispatch world : Bool → Bool) (proposal : Bool) : Bool :=
  world (dispatch proposal)

theorem final_outcomes_agree (a : Bool) :
    run id Bool.not a = run Bool.not id a := rfl

theorem no_outcome_only_diagnosis :
    ¬ ∃ diagnose : Bool → Bool → Bool,
      (∀ a, diagnose a (run id Bool.not a) = false) ∧
      (∀ a, diagnose a (run Bool.not id a) = true) := by
  rintro ⟨diagnose, faithful, rerouted⟩
  have h : false = true :=
    (faithful false).symm.trans ((congrArg (diagnose false) (final_outcomes_agree false)).trans
      (rerouted false))
  cases h

theorem dispatch_witness_distinguishes (a : Bool) : id a ≠ Bool.not a := by
  cases a <;> decide

end ActionCausalEvidence
