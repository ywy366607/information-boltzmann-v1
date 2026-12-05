import Mathlib.Analysis.SpecialFunctions.Pow.Real

/-! Perfect evidence for a body's own binary uncertainty. Values are later
body uses, not labels assigned to a question from outside. -/
namespace CGB.EndogenousQuestionValue

/-- In hypothesis 1 the first action wins by d, in hypothesis 2 the other
wins by e. Relative to always taking the first action, resolving the doubt
is worth at most the smaller of the two weighted wrong-action penalties. -/
theorem perfect_gain (w d e : ℝ) (cost : ℝ) :
    (1-w)*e - max 0 ((1-w)*e-w*d) - cost = min (w*d) ((1-w)*e) - cost := by
  by_cases h : w*d ≤ (1-w)*e
  · rw [min_eq_left h, max_eq_right (by linarith)]; ring
  · have h' := le_of_not_ge h
    rw [min_eq_right h', max_eq_left (by linarith)]; ring
end CGB.EndogenousQuestionValue
