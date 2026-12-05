import Mathlib.Data.Finset.Lattice.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-! Incremental credit for asynchronous, attributed evidence.

One instance of the potential is scoped to an issued action and to a versioned
ruler for eventual use. Evidence identities carry issue/observation clocks if
the ruler discounts them. A new benchmark or a different utility has its own
ruler. The algebra fixes the paid credit, not the path of optimizer steps. -/

namespace CGB.AsynchronousContactCredit

noncomputable section

variable {E : Type*} [DecidableEq E]

def covered (seen : Finset E) : List (Finset E) → Finset E
  | [] => seen
  | batch :: later => covered (seen ∪ batch) later

def increment (value : Finset E → ℝ) (seen batch : Finset E) : ℝ :=
  value (seen ∪ batch) - value seen

def payments (value : Finset E → ℝ) (seen : Finset E) : List (Finset E) → ℝ
  | [] => 0
  | batch :: later => increment value seen batch + payments value (seen ∪ batch) later

theorem replay_zero (value : Finset E → ℝ) (seen batch : Finset E) (h : batch ⊆ seen) :
    increment value seen batch = 0 := by
  simp [increment, Finset.union_eq_left.mpr h]

/-- Arbitrary nonlinear group valuation is allowed. Late evidence adds the
change in the total entitlement, with each evidence identity counted once. -/
theorem telescopes (value : Finset E → ℝ) (seen : Finset E) (batches : List (Finset E)) :
    payments value seen batches = value (covered seen batches) - value seen := by
  induction batches generalizing seen with
  | nil => simp [payments, covered]
  | cons b tail ih =>
    simp only [payments, covered, ih, increment]
    ring

/-- First entitlement subtracts the issue-time baseline, then future evidence
revises only the difference. Clipping can be embedded in value before differencing. -/
theorem baseline_once (value : Finset E → ℝ) (baseline : ℝ)
    (seen : Finset E) (batches : List (Finset E)) :
    value seen - baseline + payments value seen batches =
      value (covered seen batches) - baseline := by
  rw [telescopes]
  ring

theorem same_evidence_same_total (value : Finset E → ℝ) (seen : Finset E)
    (first second : List (Finset E)) (h : covered seen first = covered seen second) :
    payments value seen first = payments value seen second := by
  simp only [telescopes, h]

theorem add_out_of_order (value : Finset E → ℝ) (seen a b : Finset E) :
    payments value seen [a,b] = payments value seen [b,a] := by
  apply same_evidence_same_total
  simp [covered, Finset.union_assoc, Finset.union_comm a b]

/-- A previous partial payment on this ruler must be recognized before a late
joint witness is paid. This also allows a negative correction. -/
theorem reconcile_existing (paid newTarget : ℝ) :
    paid + (newTarget - paid) = newTarget := by
  ring


theorem first_and_later (target : Finset E → ℝ) (alreadyPaid : ℝ)
    (seen : Finset E) (batches : List (Finset E)) :
    alreadyPaid + (target seen - alreadyPaid) + payments target seen batches =
      target (covered seen batches) := by
  rw [reconcile_existing, telescopes]
  ring

theorem frozen_eligibility_credit (value : Finset E → ℝ) (seen : Finset E)
    (batches : List (Finset E)) (eligibility : ℝ) :
    payments (fun s => value s * eligibility) seen batches =
      (value (covered seen batches) - value seen) * eligibility := by
  rw [telescopes]
  ring

/-- Deleting both returns together generally differs from summing two
full-minus-single deletions. The difference is their interaction term. -/
theorem joint_deletion_interaction (full withoutA withoutB withoutBoth : ℝ) :
    (full-withoutA) + (full-withoutB) - (full-withoutBoth) =
      full - withoutA - withoutB + withoutBoth := by
  ring

theorem single_cuts_equal_joint_iff (full withoutA withoutB withoutBoth : ℝ) :
    (full-withoutA) + (full-withoutB) = full-withoutBoth ↔
      full - withoutA - withoutB + withoutBoth = 0 := by
  constructor <;> intro h <;> linarith

#print axioms replay_zero
#print axioms telescopes
#print axioms baseline_once
#print axioms same_evidence_same_total
#print axioms add_out_of_order
#print axioms reconcile_existing
#print axioms first_and_later
#print axioms frozen_eligibility_credit
#print axioms joint_deletion_interaction
#print axioms single_cuts_equal_joint_iff

end

end CGB.AsynchronousContactCredit
