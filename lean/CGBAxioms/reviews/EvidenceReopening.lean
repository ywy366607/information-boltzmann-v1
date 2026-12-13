import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith

namespace MengLi.EvidenceReopening

-- Ties choose fallback, so only disagreements between strict winners matter.
noncomputable def weight (p high low : ℝ) : ℝ :=
  if (0 < high) = (0 < low) then 0 else 4*p*(1-p)

theorem same_winner (p high low : ℝ) (h : (0 < high) = (0 < low)) :
    weight p high low = 0 := by simp [weight, h]

theorem bounded (p high low : ℝ) (hp : 0 ≤ p) (hp' : p ≤ 1) :
    0 ≤ weight p high low ∧ weight p high low ≤ 1 := by
  unfold weight
  split
  · exact ⟨le_refl _, zero_le_one⟩
  · exact ⟨mul_nonneg (mul_nonneg (by linarith) hp) (by linarith),
      by nlinarith [sq_nonneg (2*p-1)]⟩

theorem preserves_winner (margin w delta bound : ℝ)
    (hw : 0 ≤ w) (hw' : w ≤ 1) (hd : -bound ≤ delta) (hd' : delta ≤ bound)
    (h : bound < margin ∨ margin ≤ -bound) :
    (0 < margin + w*delta) ↔ 0 < margin := by
  have hb : 0 ≤ bound := by linarith
  have lo := mul_nonneg hw (show 0 ≤ delta + bound by linarith)
  have hi := mul_nonneg hw (show 0 ≤ bound - delta by linarith)
  have cap := mul_nonneg hb (show 0 ≤ 1-w by linarith)
  rcases h with h | h
  · have hm : 0 < margin := lt_of_le_of_lt hb h
    have hm' : 0 < margin + w*delta := by nlinarith
    simp [hm, hm']
  · have hm : ¬ 0 < margin := by linarith
    have hm' : ¬ 0 < margin + w*delta := by nlinarith
    simp [hm, hm']

theorem reopens (margin old new delta : ℝ) (h : margin + old*delta ≤ 0) :
    (0 < margin + new*delta ∧ margin + old*delta ≤ 0) ↔
      -(margin + old*delta) < (new-old)*delta := by
  constructor
  · rintro ⟨h', _⟩
    linarith
  · intro h'
    exact ⟨by linarith, h⟩

#print axioms same_winner
#print axioms bounded
#print axioms preserves_winner
#print axioms reopens

end MengLi.EvidenceReopening
