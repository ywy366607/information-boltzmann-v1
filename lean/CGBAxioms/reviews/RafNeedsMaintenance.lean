import Mathlib

/-! # A self-sustaining catalytic set needs new-to-old catalysis

Products are learned from experience (food) alone; a product `y` catalyses the formation of `x` when
`cat y x`. A set `S` of products is a RAF (with food-only reactants and no catalyst supplied by the
world) when every member has a catalyst inside `S`.

If every catalysis edge points forward in time (`cat y x → age y < age x`: only older products make
newer ones cheaper), then the only RAF is empty. So a non-empty self-sustaining set must contain an
edge where a newer product makes an older one cheaper to form again: new knowledge maintaining old
(insight #95). Used for the maximal-RAF readout (insight #108, ledger 12-22 night). -/

namespace MengLi.RafNeedsMaintenance

variable {α : Type*}

/-- `S` is a RAF of the catalysis relation `cat` (food-only reactants, no world catalysts). -/
def IsRaf (cat : α → α → Prop) (S : Finset α) : Prop :=
  ∀ x ∈ S, ∃ y ∈ S, cat y x

/-- With purely forward-in-time catalysis, every RAF is empty. -/
theorem raf_empty_of_forward (cat : α → α → Prop) (age : α → ℕ)
    (forward : ∀ x y, cat y x → age y < age x) (S : Finset α) (h : IsRaf cat S) : S = ∅ := by
  by_contra hne
  obtain ⟨x, hx, hmin⟩ := S.exists_min_image age (Finset.nonempty_iff_ne_empty.mpr hne)
  obtain ⟨y, hy, hyx⟩ := h x hx
  exact absurd (forward x y hyx) (not_lt.mpr (hmin y hy))

/-- Contrapositive, in the strict form the readout needs: when no product catalyses its own formation
and no two products share an age, a non-empty RAF contains an edge from a strictly newer product to an
older one. (Body review 12-22: without these two hypotheses a single self-loop satisfies the weaker
statement.) Single catalysts only; AND-catalysis is not covered. -/
theorem raf_has_newer_to_older_edge (cat : α → α → Prop) (age : α → ℕ) (S : Finset α)
    (irrefl : ∀ x, ¬ cat x x) (distinct : Set.InjOn age S)
    (h : IsRaf cat S) (hne : S.Nonempty) : ∃ x ∈ S, ∃ y ∈ S, cat y x ∧ age x < age y := by
  obtain ⟨x, hx, hmin⟩ := S.exists_min_image age hne
  obtain ⟨y, hy, hyx⟩ := h x hx
  have hne' : y ≠ x := fun e => irrefl x (e ▸ hyx)
  have hle := hmin y hy
  have hage : age x ≠ age y := fun e => hne' (distinct hy hx e.symm)
  exact ⟨x, hx, y, hy, hyx, lt_of_le_of_ne hle hage⟩

end MengLi.RafNeedsMaintenance
