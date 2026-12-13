import Mathlib

/-! V19.11: a representation-independent erasure/edit duality.
This file is a proof draft: the authoring container has no Lean toolchain.
The theorem hypotheses describe an exact encoding, not arbitrary neural dynamics. -/
namespace MengLi.V1911

variable {X I A : Type*} [Fintype I]

noncomputable def differences (enc : X → I → A) (x y : X) : Finset I := by
  classical
  exact Finset.univ.filter (fun i => enc x i ≠ enc y i)

/-- The unerased coordinates uniquely identify the source. -/
def Robust (enc : X → I → A) (k : ℕ) : Prop :=
  ∀ (x y : X) (D : Finset I), D.card ≤ k →
    (∀ i : I, i ∉ D → enc x i = enc y i) → x = y

theorem mem_differences (enc : X → I → A) (x y : X) (i : I) :
    i ∈ differences enc x y ↔ enc x i ≠ enc y i := by
  classical
  simp [differences]

/-- Exact recovery after arbitrary k erasures is equivalent to a distance floor. -/
theorem robust_iff_distance (enc : X → I → A) (k : ℕ) :
    Robust enc k ↔ ∀ x y : X, x ≠ y → k < (differences enc x y).card := by
  classical
  constructor
  · intro h x y hxy
    by_contra hn
    have hc : (differences enc x y).card ≤ k := Nat.le_of_not_gt hn
    apply hxy
    apply h x y (differences enc x y) hc
    intro i hi
    by_contra hne
    exact hi ((mem_differences enc x y i).2 hne)
  · intro h x y D hc hsame
    by_contra hxy
    have hs : differences enc x y ⊆ D := by
      intro i hi
      by_contra hn
      exact ((mem_differences enc x y i).1 hi) (hsame i hn)
    exact (not_lt_of_ge (le_trans (Finset.card_le_card hs) hc)) (h x y hxy)

/-- Every nontrivial source edit changes at least k+1 encoded coordinates. -/
theorem edit_floor (enc : X → I → A) (k : ℕ) (h : Robust enc k)
    (x y : X) (hxy : x ≠ y) : k + 1 ≤ (differences enc x y).card := by
  have hh := (robust_iff_distance enc k).1 h x y hxy
  omega

/-- If some unequal sources differ in at most k encoded coordinates, k-erasure
    robustness is impossible. -/
theorem cheap_edit_blocks_robustness (enc : X → I → A) (k : ℕ)
    (x y : X) (hxy : x ≠ y) (hc : (differences enc x y).card ≤ k) :
    ¬ Robust enc k := by
  intro h
  exact (not_lt_of_ge hc) ((robust_iff_distance enc k).1 h x y hxy)

/-- Re-encoding without new distinctions cannot separate indistinguishable states. -/
theorem internal_no_new_distinction {S T : Type*} (encode : X → S)
    (generate : S → T) (x y : X) (h : encode x = encode y) :
    generate (encode x) = generate (encode y) := by
  exact congrArg generate h

/-- A finite-life capacity bound, assuming the count of surviving births is
    already bounded by B*L. The physical counting premise is explicit. -/
theorem birth_capacity_bound (n live B L : ℕ) (h : live ≤ B * L)
    (hn : B * L < n) : ¬ n ≤ live := by
  omega

/-- Local edits cannot affect a coordinate that only depends on an unchanged view. -/
theorem unchanged_view_unchanged_output {V : Type*} (view : X → V)
    (loc : V → A) (x y : X) (h : view x = view y) :
    loc (view x) = loc (view y) := by
  exact congrArg loc h

#print axioms robust_iff_distance
#print axioms edit_floor
#print axioms cheap_edit_blocks_robustness
#print axioms internal_no_new_distinction
#print axioms birth_capacity_bound
#print axioms unchanged_view_unchanged_output
end MengLi.V1911
