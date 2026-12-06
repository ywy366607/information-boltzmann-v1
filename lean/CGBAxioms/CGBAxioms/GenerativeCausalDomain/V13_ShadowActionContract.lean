import CGBAxioms.GenerativeCausalDomain.V12_GoalDirectedTool

/-! A finite exact weight representation gives proposals, not authority.
The action gate is independent of the proposal's implementation. No live
body transport is asserted here. -/
namespace CGB.GenerativeCausalDomain.V13

def bitWeight (x : Bool) : Int := if x then 1 else -1
def bitValue (x : Bool) : Int := if x then 1 else 0

/-- Dot product of ±1 weights minus the number of set signature bits.
A width mismatch is rejected instead of padded. -/
def margin : List Bool → List Bool → Int
  | [], [] => 0
  | x :: xs, y :: ys => bitWeight x * bitValue y - bitValue x + margin xs ys
  | _, _ => -1

def matchUnit (signature input : List Bool) : Bool := decide (0 ≤ margin signature input)

theorem margin_nonpositive (xs ys : List Bool) : margin xs ys ≤ 0 := by
  induction xs generalizing ys with
  | nil => cases ys <;> simp [margin]
  | cons x xs ih =>
    cases ys with
    | nil => simp [margin]
    | cons y ys =>
      have h := ih ys
      cases x <;> cases y <;> simp [margin, bitWeight, bitValue] <;> omega

theorem weight_unit_exact (signature input : List Bool) :
    matchUnit signature input = true ↔ signature = input := by
  simp only [matchUnit, decide_eq_true_eq]
  induction signature generalizing input with
  | nil => cases input <;> simp [margin]
  | cons x xs ih =>
    cases input with
    | nil => simp [margin]
    | cons y ys =>
      have h := margin_nonpositive xs ys
      have eq := ih ys
      cases x <;> cases y <;> simp [margin, bitWeight, bitValue] at * <;> omega

inductive Kind
  | read
  | ask
  | answer
  deriving DecidableEq

structure Offer where
  key : Nat
  cost : Nat
  kind : Kind
  receipt : Nat
  deriving DecidableEq

structure Frame where
  version : Nat
  budget : Nat
  shadow : Bool
  offers : List Offer
  facts : List Nat

structure Proposal where
  snapshot : Nat
  offer : Offer

/-- This reference dispatch admits only to the shadow lane.
It never executes a question or an answer. -/
def shadowAdmit (frame : Frame) (p : Proposal) : Bool :=
  frame.shadow && decide (p.snapshot = frame.version) &&
    decide (p.offer ∈ frame.offers) && decide (p.offer.cost ≤ frame.budget) &&
      (if p.offer.kind = .answer then decide (p.offer.receipt ∈ frame.facts) else true)

theorem accepted_scope (frame : Frame) (p : Proposal) (h : shadowAdmit frame p = true) :
    frame.shadow = true ∧ p.snapshot = frame.version ∧ p.offer ∈ frame.offers ∧
      p.offer.cost ≤ frame.budget := by
  unfold shadowAdmit at h
  rcases Bool.and_eq_true_iff.mp h with ⟨pre,_⟩
  rcases Bool.and_eq_true_iff.mp pre with ⟨inner,hcost⟩
  rcases Bool.and_eq_true_iff.mp inner with ⟨first,hm⟩
  rcases Bool.and_eq_true_iff.mp first with ⟨hs,hv⟩
  exact ⟨hs,of_decide_eq_true hv,of_decide_eq_true hm,of_decide_eq_true hcost⟩

theorem accepted_answer_has_fact (frame : Frame) (p : Proposal)
    (h : shadowAdmit frame p = true) (a : p.offer.kind = .answer) :
    p.offer.receipt ∈ frame.facts := by
  unfold shadowAdmit at h
  have last := (Bool.and_eq_true_iff.mp h).2
  simpa [a] using last

theorem live_dispatch_is_disabled (frame : Frame) (p : Proposal)
    (h : frame.shadow = false) :
    shadowAdmit frame p = false := by simp [shadowAdmit,h]

end CGB.GenerativeCausalDomain.V13
