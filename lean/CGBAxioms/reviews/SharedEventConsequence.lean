import Mathlib.Algebra.Order.Star.Real
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.Ring

/-!
Shared latent transition reuse and the existing addressed-action map.

`rollout` instantiates repeated next_boundary_encoded with observed action
displacements. It takes no final target. The numerical implementation admits
only exactly connected observed prefixes, within the inherited replay budget.

`back` is the actual downstream cotangent at the address projection; `key` is
the frozen sent address vector. A nonzero upstream cotangent and address give
a nonzero weight gradient even when that weight starts at zero. The derivative
of the bounded residual map at zero is the identity (and the positive action
scale can be absorbed into `back`). This theorem does not assume that every
world response supplies such a cotangent. Numerical production checks cover
the full nonlinear graph and executed Adam step separately.
-/

namespace CGB.SharedEventConsequence

def rollout {Z U : Type*} (step : Z → U → Z) (z : Z) (changes : List U) : Z :=
  changes.foldl step z

theorem rollout_append {Z U : Type*} (step : Z → U → Z) (z : Z) (a b : List U) :
    rollout step z (a ++ b) = rollout step (rollout step z a) b := by
  simp [rollout, List.foldl_append]

theorem rollout_uses_shared_step {Z U : Type*} (f g : Z → U → Z)
    (h : ∀ z u, f z u = g z u) (z : Z) (changes : List U) :
    rollout f z changes = rollout g z changes := by
  have hfg : f = g := funext (fun z => funext (h z))
  rw [hfg]

def addressGradient {I J : Type*} (back : I → ℝ) (key : J → ℝ) : I → J → ℝ :=
  fun i j => back i * key j

theorem address_gradient_nonzero {I J : Type*} (back : I → ℝ) (key : J → ℝ)
    (hb : back ≠ 0) (hk : key ≠ 0) : addressGradient back key ≠ 0 := by
  have eb : ∃ i, back i ≠ 0 := by
    by_contra h
    apply hb
    funext i
    exact not_ne_iff.mp (not_exists.mp h i)
  have ek : ∃ j, key j ≠ 0 := by
    by_contra h
    apply hk
    funext j
    exact not_ne_iff.mp (not_exists.mp h j)
  obtain ⟨i, hi⟩ := eb
  obtain ⟨j, hj⟩ := ek
  intro h
  have hz : back i * key j = 0 := congrFun (congrFun h i) j
  exact mul_ne_zero hi hj hz

theorem gradient_reads_the_frozen_address {I J : Type*} [Fintype J]
    (back : I → ℝ) (key : J → ℝ) (i : I) :
    ∑ j, addressGradient back key i j * key j = back i * ∑ j, key j ^ 2 := by
  simp only [addressGradient, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro j _
  ring

end CGB.SharedEventConsequence
