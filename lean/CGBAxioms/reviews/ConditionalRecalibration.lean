import Mathlib.Analysis.SpecialFunctions.Pow.Real

namespace CGB.ConditionalRecalibration

abbrev Window := ℕ × ℕ

def midpoint (w : Window) : ℕ := w.1 + (w.2 - w.1) / 2

def span (w : Window) : ℕ := w.2 - w.1

/-- The contact reports the predicate at the actual midpoint, not the target. -/
def step (w : Window) (atOrAfter : Bool) : Window :=
  if atOrAfter then (w.1, midpoint w) else (midpoint w + 1, w.2)

theorem step_contains (w : Window) (x : ℕ) (h : w.1 ≤ x ∧ x ≤ w.2)
    (_active : w.1 < w.2) :
    (step w (decide (x ≤ midpoint w))).1 ≤ x ∧ x ≤ (step w (decide (x ≤ midpoint w))).2 := by
  by_cases hx : x ≤ midpoint w
  · simpa [step, hx] using And.intro h.1 hx
  · simpa [step, hx] using And.intro (show midpoint w + 1 ≤ x by omega) h.2

theorem step_shrinks (w : Window) (answer : Bool) :
    2 * span (step w answer) ≤ span w := by
  cases w with
  | mk lo hi => cases answer <;> simp [span, step, midpoint] <;> omega

def life (x : ℕ) (start : Window) : ℕ → Window
  | 0 => start
  | n+1 => let w := life x start n
           if w.1 < w.2 then step w (decide (x ≤ midpoint w)) else w

theorem life_contains (w : Window) (x n : ℕ) (h : w.1 ≤ x ∧ x ≤ w.2) :
    (life x w n).1 ≤ x ∧ x ≤ (life x w n).2 := by
  induction n with
  | zero => exact h
  | succ n ih =>
    simp only [life]
    split
    · exact step_contains _ _ ih (by assumption)
    · exact ih

theorem cost_bound (w : Window) (x n : ℕ) :
    2^n * span (life x w n) ≤ span w := by
  induction n with
  | zero => simp [life]
  | succ n ih =>
    simp only [life]
    split
    next _ =>
      rw [pow_succ, Nat.mul_assoc]
      exact (Nat.mul_le_mul_left _ (step_shrinks _ _)).trans ih
    next h =>
      have hz : span (life x w n) = 0 := Nat.sub_eq_zero_of_le (Nat.le_of_not_gt h)
      simp [hz]

theorem exact_after_resolution (w : Window) (x n : ℕ)
    (h : w.1 ≤ x ∧ x ≤ w.2) (enough : span w < 2^n) : life x w n = (x, x) := by
  have hc := life_contains w x n h
  have hz : span (life x w n) = 0 := by
    by_contra hn
    have hp : 2^n ≤ 2^n * span (life x w n) := by
      simpa using Nat.mul_le_mul_left (2^n) (Nat.one_le_iff_ne_zero.mpr hn)
    exact (Nat.not_le_of_gt enough) (hp.trans (cost_bound w x n))
  have hh : (life x w n).2 ≤ (life x w n).1 := Nat.sub_eq_zero_iff_le.mp hz
  exact Prod.ext (by omega) (by omega)

/-- Same output on two fixed-scale observation laws implies the absolute-error lower bound.
This applies even if that fixed binary reading is repeated arbitrarily many times. -/
theorem same_readout_floor {α : Type} (read : ℝ → α) (decode : α → ℝ)
    {x y : ℝ} (h : read x = read y) :
    |x-y| ≤ |x-decode (read x)| + |y-decode (read y)| := by
  rw [← h, abs_sub_comm y]
  exact abs_sub_le x (decode (read x)) y

noncomputable def signedDigit (read : ℝ) : ℝ :=
  if 1/4 < read then 1 else if read < -(1/4) then -1 else 0

/-- A quarter-accurate coarse read suffices to keep the rescaled error bounded. -/
theorem signed_step (r read : ℝ) (hr : -1 ≤ r ∧ r ≤ 1)
    (hread : |read-r| ≤ 1/4) : |2*r - signedDigit read| ≤ 1 := by
  obtain ⟨rl, ru⟩ := hr
  obtain ⟨lo, hi⟩ := abs_le.mp hread
  unfold signedDigit
  split_ifs with hpos hneg <;> apply abs_le.mpr <;> constructor <;> linarith

end CGB.ConditionalRecalibration
