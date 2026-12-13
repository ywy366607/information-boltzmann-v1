import Mathlib.Basic.Real.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.Ring

/-! Separation by public terminal tests in finite marked programs. The action
alphabet is the fixed permitted menu and every branch label is public. The
carrier transports unnormalised mass. Its interpretation as a probability law
uses the usual nonnegativity and mass conservation, which the identities here
do not need. Terminal scores do not enter the transition or change the menu.
The score-replacement closure proved useful here is additional to GOB-13's
finite experimental planning menu. -/

namespace CGB.PublicEffectSeparation

open scoped BigOperators

universe u v w

variable {A : Type u} {M : Type v} {X : Type w}

/-- An unnormalised marked evolution and its known action costs. -/
structure Kernel (A : Type u) (M : Type v) (X : Type w) where
  advance : A → M → X → X
  mass : X → ℝ
  cost : A → ℝ

inductive Program (A : Type u) (M : Type v) where
  | leaf (score : ℝ)
  | act (action : A) (continuation : M → Program A M)

def value [Fintype M] (K : Kernel A M X) : Program A M → X → ℝ
  | .leaf score, x => score * K.mass x
  | .act a next, x =>
      -(K.cost a * K.mass x) + ∑ m, value K (next m) (K.advance a m x)

/-- A context singles out one leaf by following one distinguished public mark at
each action. The other branches are arbitrary fixed programs. -/
inductive LeafContext (A : Type u) (M : Type v) where
  | hole
  | act (action : A) (mark : M) (siblings : M → Program A M) (tail : LeafContext A M)

namespace LeafContext

def plug [DecidableEq M] (score : ℝ) : LeafContext A M → Program A M
  | .hole => .leaf score
  | .act a m side tail =>
      .act a fun seen => if seen = m then plug score tail else side seen

def word : LeafContext A M → List (A × M)
  | .hole => []
  | .act a m _ tail => (a, m) :: word tail

/-- Every finite action-mark word is selectable using its own public marks. -/
def ofWord : List (A × M) → LeafContext A M
  | [] => .hole
  | (a, m) :: tail => .act a m (fun _ => .leaf 0) (ofWord tail)

@[simp] theorem word_ofWord (w : List (A × M)) : (ofWord w).word = w := by
  induction w with
  | nil => rfl
  | cons p tail ih => rcases p with ⟨a, m⟩; simp [ofWord, word, ih]

end LeafContext

def stepWord (K : Kernel A M X) : List (A × M) → X → X
  | [], x => x
  | (a, m) :: tail, x => stepWord K tail (K.advance a m x)

def wordMass (K : Kernel A M X) (w : List (A × M)) (x : X) : ℝ :=
  K.mass (stepWord K w x)

/-- Replace a single terminal score. Costs and all other branches are
identical, so only the probability mass of that distinguished word is read. -/
theorem value_difference [Fintype M] [DecidableEq M] (K : Kernel A M X)
    (C : LeafContext A M) (high low : ℝ) (x : X) :
    value K (C.plug high) x - value K (C.plug low) x =
      (high - low) * wordMass K C.word x := by
  induction C generalizing x with
  | hole =>
    simp only [LeafContext.plug, LeafContext.word, value, wordMass, stepWord]
    ring
  | act a m side tail ih =>
    simp only [LeafContext.plug, value, add_sub_add_left_eq_sub]
    rw [← Finset.sum_sub_distrib]
    calc
      _ = ∑ seen : M, if seen = m then
          (high - low) * wordMass K tail.word (K.advance a m x) else 0 := by
        apply Finset.sum_congr rfl
        intro seen _
        by_cases h : seen = m
        · subst seen
          simpa using ih (K.advance a m x)
        · simp [h]
      _ = _ := by
        rw [Finset.sum_eq_single_of_mem m (Finset.mem_univ m)]
        · simp [LeafContext.word, wordMass, stepWord]
        · intro seen _ different
          simp [different]

/-- The two evaluations with unit and zero scores measure the word directly. -/
theorem wordMass_from_values [Fintype M] [DecidableEq M] (K : Kernel A M X)
    (w : List (A × M)) (x : X) :
    value K ((LeafContext.ofWord w).plug 1) x -
      value K ((LeafContext.ofWord w).plug 0) x = wordMass K w x := by
  simpa using value_difference K (LeafContext.ofWord w) 1 0 x

/-- A separating family suffices. Each word needs only the paired evaluations
of its unit-score and zero-score variants. -/
theorem wordMass_eq_of_equal_tests [Fintype M] [DecidableEq M]
    {Y : Type*} (K : Kernel A M X) (J : Kernel A M Y) (x : X) (y : Y)
    (same : ∀ w : List (A × M), ∀ score ∈ ({0, 1} : Finset ℝ),
      value K ((LeafContext.ofWord w).plug score) x =
      value J ((LeafContext.ofWord w).plug score) y) :
    ∀ w : List (A × M), wordMass K w x = wordMass J w y := by
  intro w
  rw [← wordMass_from_values K w, ← wordMass_from_values J w,
    same w 1 (by simp), same w 0 (by simp)]

end CGB.PublicEffectSeparation
