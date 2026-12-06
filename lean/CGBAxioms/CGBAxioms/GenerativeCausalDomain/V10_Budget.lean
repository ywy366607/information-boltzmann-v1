import CGBAxioms.GenerativeCausalDomain.V10_Grammar

/-! Never construct candidates whose accrued nonnegative cost already
exceeds the cap. This preserves completeness within that cap. -/
namespace CGB.GenerativeCausalDomain.V10
open V8Change

def bounded (cost : X → Nat) : List X → Nat → List (List X)
  | [], _ => [[]]
  | x :: xs, cap => bounded cost xs cap ++
    (if cost x ≤ cap then (bounded cost xs (cap - cost x)).map (x :: ·) else [])

theorem bounded_spec (cost : X → Nat) (catalogue fs : List X) (cap : Nat) :
    fs ∈ bounded cost catalogue cap ↔ List.Sublist fs catalogue ∧ (fs.map cost).sum ≤ cap := by
  induction catalogue generalizing fs cap with
  | nil => cases fs <;> simp [bounded]
  | cons x xs ih =>
    constructor
    · intro h
      simp only [bounded,List.mem_append] at h
      rcases h with h | h
      · exact ⟨(ih _ _ |>.mp h).1.cons x,(ih _ _ |>.mp h).2⟩
      · by_cases H : cost x ≤ cap
        · rw [if_pos H] at h
          rcases List.mem_map.mp h with ⟨t,ht,rfl⟩
          have Ht := (ih t _).mp ht
          exact ⟨Ht.1.cons_cons x,by simp only [List.map_cons,List.sum_cons]; omega⟩
        · simp [H] at h
    · rintro ⟨h,hc⟩
      simp only [bounded,List.mem_append]
      cases h with
      | cons _ ht => exact Or.inl ((ih _ _).mpr ⟨ht,hc⟩)
      | cons_cons _ ht =>
        right
        simp only [List.map_cons,List.sum_cons] at hc
        have H : cost x ≤ cap := by omega
        rw [if_pos H]
        exact List.mem_map.mpr ⟨_,(ih _ _).mpr ⟨ht,by omega⟩,rfl⟩

def inventBounded (base : Term Γ a) (p : Unary a .int) (evidence : List (Contrast Γ))
    (catalogue : List (Feature Γ)) (cap : Nat) :=
  cheapest bill ((bounded Feature.cost catalogue cap).filter (covers base p evidence))

theorem inventBounded_success {base : Term Γ a} {p : Unary a .int}
    {ev : List (Contrast Γ)} {cat fs : List (Feature Γ)} {cap : Nat}
    (h : inventBounded base p ev cat cap = some fs) :
    List.Sublist fs cat ∧ bill fs ≤ cap ∧ covers base p ev fs = true ∧
      ∀ gs, List.Sublist gs cat → bill gs ≤ cap → covers base p ev gs = true → bill fs ≤ bill gs := by
  have H := cheapest_spec bill ((bounded Feature.cost cat cap).filter (covers base p ev))
  unfold inventBounded at h
  rw [h] at H
  have M := List.mem_filter.mp H.1
  have B := (bounded_spec Feature.cost cat fs cap).mp M.1
  exact ⟨B.1,B.2,M.2,fun gs sub c cv =>
    H.2 gs (List.mem_filter.mpr ⟨(bounded_spec Feature.cost cat gs cap).mpr ⟨sub,c⟩,cv⟩)⟩

theorem inventBounded_defer_iff (base : Term Γ a) (p : Unary a .int)
    (ev : List (Contrast Γ)) (cat : List (Feature Γ)) (cap : Nat) :
    inventBounded base p ev cat cap = none ↔
      ¬ ∃ fs, List.Sublist fs cat ∧ bill fs ≤ cap ∧ covers base p ev fs = true := by
  constructor
  · intro hn ⟨fs,hs,hb,hc⟩
    have H := cheapest_spec bill ((bounded Feature.cost cat cap).filter (covers base p ev))
    unfold inventBounded at hn
    rw [hn] at H
    have hm : fs ∈ (bounded Feature.cost cat cap).filter (covers base p ev) :=
      List.mem_filter.mpr ⟨(bounded_spec Feature.cost cat fs cap).mpr ⟨hs,hb⟩,hc⟩
    simp [H] at hm
  · intro h
    cases hx : inventBounded base p ev cat cap with
    | none => rfl
    | some fs =>
      obtain ⟨a,b,c,_⟩ := inventBounded_success hx
      exact (h ⟨fs,a,b,c⟩).elim

end CGB.GenerativeCausalDomain.V10
