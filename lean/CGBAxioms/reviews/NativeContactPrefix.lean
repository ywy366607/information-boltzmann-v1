import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

namespace NativeContactPrefix

open scoped BigOperators

def mass {A : Type} (support : Finset A) (weight : A → ℝ) :=
  ∑ a ∈ support, weight a

/-- Along a prefix, the child conditional ratios telescope to the full path weight. -/
theorem path_mass (root child leaf : ℝ) (hr : root ≠ 0) (hc : child ≠ 0) :
    (child / root) * (leaf / child) = leaf / root := by
  field_simp

noncomputable def pathMass (parent : ℝ) : List ℝ → ℝ
  | [] => 1
  | child :: rest => (child / parent) * pathMass child rest

def terminalMass (parent : ℝ) : List ℝ → ℝ
  | [] => parent
  | child :: rest => terminalMass child rest

theorem path_mass_any_depth (parent : ℝ) (path : List ℝ) (hp : parent ≠ 0)
    (support : ∀ x ∈ path, x ≠ 0) :
    pathMass parent path = terminalMass parent path / parent := by
  induction path generalizing parent with
  | nil => simp [pathMass, terminalMass, hp]
  | cons child rest ih =>
    have hc := support child (by simp)
    have restSupport : ∀ x ∈ rest, x ≠ 0 :=
      fun x hx => support x (List.mem_cons_of_mem child hx)
    rw [pathMass, terminalMass, ih child hc restSupport]
    exact path_mass parent child (terminalMass child rest) hp hc

/-- At a branching node the conditional law sums to one when the children partition it. -/
theorem normalized {I : Type} (steps : Finset I) (child : I → ℝ) (parent : ℝ)
    (partition : (∑ i ∈ steps, child i) = parent) (positive : parent ≠ 0) :
    (∑ i ∈ steps, child i / parent) = 1 := by
  simp only [div_eq_mul_inv, ← Finset.sum_mul, partition, mul_inv_cancel₀ positive]

/-- Multiplicative revision on complete trajectories gives an exact finite update
to the local choice. The two factors are conditional mean revision multipliers. -/
theorem revision_ratio (parent child parent' child' : ℝ)
    (hp : parent ≠ 0) (hc : child ≠ 0) (hp' : parent' ≠ 0) :
    (child' / parent') / (child / parent) = (child' / child) / (parent' / parent) := by
  field_simp

theorem equal_mean_preserves_choice (parent child parent' child' : ℝ)
    (hp : parent ≠ 0) (hc : child ≠ 0) (hp' : parent' ≠ 0)
    (same : child' / child = parent' / parent) :
    child' / parent' = child / parent := by
  have h := revision_ratio parent child parent' child' hp hc hp'
  rw [same, div_self (div_ne_zero hp' hp)] at h
  exact (div_eq_one_iff_eq (div_ne_zero hc hp)).mp h

structure Contact (Identity Endpoint Expression Context : Type) where
  identity : Identity
  endpoint : Endpoint
  expression : Expression
  context : Context

def attributed {I R L C : Type} (offer sent : Contact I R L C)
    (receiptIdentity : I × R) : Prop :=
  offer = sent ∧ receiptIdentity = (sent.identity, sent.endpoint)

/-- A real receipt learns the endpoint and expression in the actual contact.
A different recipient or expression cannot reuse that offer's attribution. -/
theorem attributed_preserves_action {I R L C : Type} {offer sent : Contact I R L C}
    {receiptIdentity : I × R} (h : attributed offer sent receiptIdentity) :
    (receiptIdentity.2, sent.expression, sent.context) =
      (offer.endpoint, offer.expression, offer.context) := by
  rcases h with ⟨rfl, rfl⟩
  rfl

end NativeContactPrefix
