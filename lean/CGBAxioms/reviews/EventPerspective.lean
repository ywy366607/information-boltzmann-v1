import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Ring

namespace CGB.EventPerspective

/-- A witnessed event contributes a value only when its identity is requested. -/
def evidence {Id E : Type*} [DecidableEq Id] (wanted : List Id)
    (log : List (Id × E)) : List E :=
  (log.filter fun entry => entry.1 ∈ wanted).map Prod.snd

theorem evidence_append {Id E : Type*} [DecidableEq Id] (wanted : List Id)
    (left right : List (Id × E)) :
    evidence wanted (left ++ right) = evidence wanted left ++ evidence wanted right := by
  simp [evidence]

/-- Deleting intermediate events is exact for the selected endpoint computation
when those events contain no selected identities. This premise is causal only
when the selected evidence is sufficient for the query. -/
theorem unselected_gap {Id E Q : Type*} [DecidableEq Id]
    (evaluate : List E → Q) (wanted : List Id) (past gap arrival : List (Id × E))
    (irrelevant : evidence wanted gap = []) :
    evaluate (evidence wanted (past ++ gap ++ arrival)) =
      evaluate (evidence wanted (past ++ arrival)) := by
  simp [evidence_append, irrelevant]

/-- The issue-time prediction and the later observation share an event identity.
The discrepancy has the same two inputs from either vantage point. -/
structure Forecast (Id E : Type*) where
  target : Id
  prediction : E

def matchOutcome {Id E : Type*} [DecidableEq Id]
    (f : Forecast Id E) (actual : Id × E) : Option (E × E) :=
  if actual.1 = f.target then some (f.prediction, actual.2) else none

theorem recall_issued_prediction {Id E : Type*} [DecidableEq Id]
    (f : Forecast Id E) (actual : E) :
    matchOutcome f (f.target, actual) = some (f.prediction, actual) := by
  simp [matchOutcome]

theorem unrelated_event {Id E : Type*} [DecidableEq Id]
    (f : Forecast Id E) (actual : Id × E) (h : actual.1 ≠ f.target) :
    matchOutcome f actual = none := by
  simp [matchOutcome, h]

/-- A closed loop can refine the same evaluation as evidence arrives. -/
theorem successive_revision (issued first later : ℝ) :
    (first - issued) + (later - first) = later - issued := by ring

#print axioms unselected_gap
#print axioms recall_issued_prediction
#print axioms unrelated_event
#print axioms successive_revision

end CGB.EventPerspective
