import Mathlib.LinearAlgebra.Matrix.GeneralLinearGroup.Defs

/-! Exact identification from an observable prefix/suffix block H and its
one-action shifts. R can be square matrices over a finite field; no commutation
or inverse of any learned action is assumed. A row of predictions for suffix
experiments is the latent state, so hidden-state labels are unnecessary. -/
namespace CGB.ObservableWordOperators
variable {R A : Type*} [Ring R]

def word (T : A → R) : List A → R
  | [] => 1
  | a :: rest => T a * word T rest

/-- Invert only the observed base block. L is the analysis-only matrix of
reachable prefix states; O is the analysis-only matrix of observable tests. -/
def recover (H : Rˣ) (shift : A → R) (a : A) : R := ↑(H⁻¹) * shift a

theorem recover_step (L O : Rˣ) (T : A → R) (a : A) :
    recover (L*O) (fun u => (L:R)*T u*(O:R)) a = ↑(O⁻¹)*T a*(O:R) := by
  simp [recover, mul_assoc]

/-- Every held-out ordering uses exactly the SAME fitted shifts. -/
theorem recover_unseen_order (L O : Rˣ) (T : A → R) (w : List A) :
    word (recover (L*O) (fun u => (L:R)*T u*(O:R))) w =
      ↑(O⁻¹)*word T w*(O:R) := by
  induction w with
  | nil => simp [word]
  | cons a w ih => simp only [word, recover_step, ih]; simp [mul_assoc]

/-- In the normalized two-state world, the first failed scalar prediction
    simultaneously witnesses a reachable row and an observable column. -/
theorem probe_innovation {K : Type*} [Field K] (a b : Matrix (Fin 2) (Fin 2) K) :
    (a*b) 0 0 - a 0 0 * b 0 0 = a 0 1 * b 1 0 := by
  simp [Matrix.mul_apply, Fin.sum_univ_two]

/-- All ordered pairs suffice: failure to find an innovation means the
    second direction is globally unreachable OR globally invisible. -/
theorem pair_search_complete {K : Type*} [Field K] (T : A → Matrix (Fin 2) (Fin 2) K) :
    (∀ a b, (T a * T b) 0 0 = T a 0 0 * T b 0 0) ↔
      (∀ a, T a 0 1 = 0) ∨ (∀ b, T b 1 0 = 0) := by
  constructor
  · intro h
    by_cases hu : ∀ a, T a 0 1 = 0
    · exact Or.inl hu
    · push Not at hu
      obtain ⟨a, ha⟩ := hu
      right; intro b
      have eq := probe_innovation (T a) (T b)
      rw [h, sub_self] at eq
      exact (mul_eq_zero.mp eq.symm).resolve_left ha
  · intro h a b
    have eq := probe_innovation (T a) (T b)
    rcases h with hu | hv
    · simpa [hu, sub_eq_zero] using eq
    · simpa [hv, sub_eq_zero] using eq

#print axioms recover_unseen_order
end CGB.ObservableWordOperators
