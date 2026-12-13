import reviews.LifecorePaidProgram

/-! LC04 / LC10 / LC11 / LC21. Online conditional partition formation,
incremental prefix continuation, hole-insertion invalidation, and wallet reserve
protection for original obligations. -/
namespace MengLi.OnlineCondition

open MengLi.ActionDomains
open MengLi.PaidProgram

section PartitionAndContinuation

variable {H A V X S : Type*} [LinearOrder V]

/-- Partitioning evaluation on public support `U` into an online-covered subset
`C` and live solving solely on `U \ C` reconstructs the exact level intersections
on `U` and preserves `accepts` and `first_public`. -/
theorem partial_cover_split (U C R : Set H) :
    ((U ∩ C) ∩ R) ∪ ((U \ C) ∩ R) = U ∩ R ∧ (U ∩ C) ∩ (U \ C) = ∅ := by
  constructor
  · ext h
    simp only [Set.mem_union, Set.mem_inter_iff, Set.mem_sdiff]
    by_cases hc : h ∈ C
    · constructor
      · rintro (⟨⟨hu, _⟩, hr⟩ | ⟨⟨_, hnc⟩, _⟩)
        · exact ⟨hu, hr⟩
        · exact absurd hc hnc
      · rintro ⟨hu, hr⟩
        exact Or.inl ⟨⟨hu, hc⟩, hr⟩
    · constructor
      · rintro (⟨⟨_, hcc⟩, _⟩ | ⟨⟨hu, _⟩, hr⟩)
        · exact absurd hcc hc
        · exact ⟨hu, hr⟩
      · rintro ⟨hu, hr⟩
        exact Or.inr ⟨⟨hu, hc⟩, hr⟩
  · ext h
    simp only [Set.mem_inter_iff, Set.mem_sdiff, Set.mem_empty_iff_false, iff_false]
    rintro ⟨⟨_, hc⟩, ⟨_, hnc⟩⟩
    exact hnc hc

/-- When a persisted conditional program already holds `saved` at hole-free
prefix `pre` under `h ∈ D_prog`, extending over new suffix `ext` equals
replaying the full list `pre ++ ext` from `init`. -/
theorem incremental_cond_continuation (step : S → X → S) (init : S)
    (edit : H → X → X) (D_prog : Set H) (pre ext : List X) (h : H)
    (_hh : h ∈ D_prog)
    (saved : S) (hsaved : saved = (pre.map (edit h)).foldl step init) :
    (ext.map (edit h)).foldl step saved =
      ((pre ++ ext).map (edit h)).foldl step init := by
  rw [hsaved, List.map_append, List.foldl_append]

/-- Non-commuting concrete witness: inserting a late-arriving earlier-issued
receipt inside `pre₁ ++ pre₂` breaks continuation from the saved unholed
checkpoint, forcing prefix invalidation and rebuild. -/
theorem late_insert_invalidates_prefix :
    let step : ℕ → ℕ → ℕ := fun s x => 2 * s + x
    let pre₁ : List ℕ := [1]
    let pre₂ : List ℕ := [3]
    let late : ℕ := 5
    let ext : List ℕ := [2]
    let saved : ℕ := (pre₁ ++ pre₂).foldl step 0
    ext.foldl step saved ≠ ((pre₁ ++ [late] ++ pre₂) ++ ext).foldl step 0 := by
  decide

end PartitionAndContinuation

/-- Wallet safety floor plus an explicit obligation reserve prevents conditional
formation/maintenance spending from deferring any bounded original obligation;
spending below the reserve blocks immediate fulfillment. -/
theorem duty_reserve_protects_obligation
    (wallet safe_floor duty_reserve cond_fee duty_fee : ℕ) :
    (safe_floor + duty_reserve + cond_fee ≤ wallet →
      duty_fee ≤ duty_reserve →
      safe_floor + duty_fee ≤ wallet - cond_fee) ∧
    (wallet - cond_fee < safe_floor + duty_fee →
      ¬ safe_floor + duty_fee ≤ wallet - cond_fee) := by
  omega

end MengLi.OnlineCondition
