/-!
The same transition can run on a copy of the body for a preview and on the
live body for a committed fact. An addressed receipt selects its issue
conditions independently of how many observations grew the journal meanwhile.
-/

namespace NativeBodyHistory

def run {S E : Type} (step : S → E → S) (state : S) (events : List E) : S :=
  events.foldl step state

theorem run_chunks {S E : Type} (step : S → E → S) (state : S) (left right : List E) :
    run step state (left ++ right) = run step (run step state left) right := by
  simp [run, List.foldl_append]

structure Issued (Id C : Type) where
  id : Id
  condition : C

def settlementCondition {Id C : Type} [DecidableEq Id]
    (tape : List (Issued Id C)) (address : Id) : Option C :=
  ((tape.find? (fun issue => issue.id = address)).map Issued.condition)

theorem receipt_after_unrelated_issues {Id C : Type} [DecidableEq Id]
    (issue : Issued Id C) (after : List (Issued Id C)) :
    settlementCondition (issue :: after) issue.id = some issue.condition := by
  simp [settlementCondition]

theorem unrelated_prefix_then_receipt {Id C : Type} [DecidableEq Id]
    (issue : Issued Id C) (before after : List (Issued Id C))
    (fresh : ∀ previous ∈ before, previous.id ≠ issue.id) :
    settlementCondition (before ++ issue :: after) issue.id = some issue.condition := by
  induction before with
  | nil => exact receipt_after_unrelated_issues issue after
  | cons earlier rest ih =>
      have different : earlier.id ≠ issue.id := fresh earlier (by simp)
      have restFresh : ∀ previous ∈ rest, previous.id ≠ issue.id :=
        fun previous member => fresh previous (by simp [member])
      simpa [settlementCondition, different] using ih restFresh

end NativeBodyHistory
