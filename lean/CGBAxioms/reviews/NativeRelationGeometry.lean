import Mathlib.Algebra.Order.Star.Real
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
Native relation feature geometry. `weight` instantiates sqrt(positive diagonal
relevance / latent width) divided by the saved positive role RMS. No projection
to four coefficients or per-example unit normalization occurs in this map.
The result concerns encoded coordinates; adequacy of the upstream encoder and
coverage of future target directions remain the existing observability and
spectral premises. These lemmas make no learning-rate or power-law claim.
-/
namespace CGB.NativeRelationGeometry

variable {I : Type*}

def diagonalRead (weight x : I → ℝ) : I → ℝ := fun i => weight i * x i

theorem diagonal_read_injective (weight : I → ℝ) (hw : ∀ i, weight i ≠ 0) :
    Function.Injective (diagonalRead weight) := by
  intro x y h
  funext i
  have hi := congrFun h i
  exact mul_left_cancel₀ (hw i) hi

def roleRead (weight : Bool → I → ℝ) (center source action : I → ℝ) : Bool → I → ℝ :=
  fun b i => weight b i * (if b then action i - source i else source i - center i)

theorem role_read_injective (weight : Bool → I → ℝ) (hw : ∀ b i, weight b i ≠ 0)
    (center s a s' a' : I → ℝ) (h : roleRead weight center s a = roleRead weight center s' a') :
    s = s' ∧ a = a' := by
  have hs : s = s' := by
    funext i
    have hi := congrFun (congrFun h false) i
    simp only [roleRead, Bool.false_eq_true, ↓reduceIte] at hi
    have he := mul_left_cancel₀ (hw false i) hi
    linarith
  refine ⟨hs, ?_⟩
  funext i
  have hi := congrFun (congrFun h true) i
  simp only [roleRead, ↓reduceIte] at hi
  have he := mul_left_cancel₀ (hw true i) hi
  rw [hs] at he
  linarith

theorem same_context_action_difference (weight : Bool → I → ℝ)
    (center s a b : I → ℝ) (i : I) :
    roleRead weight center s a true i - roleRead weight center s b true i =
      weight true i * (a i - b i) := by
  simp only [roleRead, ↓reduceIte]
  ring

theorem null_action_exact_zero (weight : Bool → I → ℝ) (center s : I → ℝ) (i : I) :
    roleRead weight center s s true i = 0 := by
  simp [roleRead]

theorem action_magnitude_preserved (weight : Bool → I → ℝ)
    (center s delta : I → ℝ) (r : ℝ) (i : I) :
    roleRead weight center s (fun j => s j + r * delta j) true i =
      r * roleRead weight center s (fun j => s j + delta j) true i := by
  simp only [roleRead, ↓reduceIte]
  ring

end CGB.NativeRelationGeometry
