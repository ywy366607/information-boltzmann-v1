import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith

namespace MengLi.PricedReopening

-- a and b are the action advantages weighted by their receipt masses.
theorem receipt_value (a b : ℝ) :
    max 0 a + max 0 b - max 0 (a+b) =
      max 0 (min a (-b)) + max 0 (min b (-a)) := by
  by_cases ha : 0 ≤ a <;> by_cases hb : 0 ≤ b
  · simp [max_eq_right ha, max_eq_right hb, max_eq_right (add_nonneg ha hb),
      max_eq_left (le_trans (min_le_right _ _) (neg_nonpos.mpr hb)),
      max_eq_left (le_trans (min_le_right _ _) (neg_nonpos.mpr ha))]
  · have hb' := le_of_not_ge hb
    rw [max_eq_right ha, max_eq_left hb',
      max_eq_right (le_min ha (neg_nonneg.mpr hb')),
      max_eq_left (le_trans (min_le_left _ _) hb')]
    by_cases h : a ≤ -b
    · rw [min_eq_left h, max_eq_left (by linarith)]
      linarith
    · rw [min_eq_right (le_of_not_ge h), max_eq_right (by linarith)]
      linarith
  · have ha' := le_of_not_ge ha
    rw [max_eq_left ha', max_eq_right hb,
      max_eq_left (le_trans (min_le_left _ _) ha'),
      max_eq_right (le_min hb (neg_nonneg.mpr ha'))]
    by_cases h : b ≤ -a
    · rw [min_eq_left h, max_eq_left (by linarith)]
      linarith
    · rw [min_eq_right (le_of_not_ge h), max_eq_right (by linarith)]
      linarith
  · have ha' := le_of_not_ge ha
    have hb' := le_of_not_ge hb
    simp [max_eq_left ha', max_eq_left hb', max_eq_left (add_nonpos ha' hb'),
      max_eq_left (le_trans (min_le_left _ _) ha'),
      max_eq_left (le_trans (min_le_left _ _) hb')]

end MengLi.PricedReopening
