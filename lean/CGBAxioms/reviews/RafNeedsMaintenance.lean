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

/-- Contrapositive: a non-empty RAF contains a catalysis edge from a product that is not older. -/
theorem raf_has_backward_edge (cat : α → α → Prop) (age : α → ℕ) (S : Finset α)
    (h : IsRaf cat S) (hne : S.Nonempty) : ∃ x ∈ S, ∃ y ∈ S, cat y x ∧ age x ≤ age y := by
  obtain ⟨x, hx, hmin⟩ := S.exists_min_image age hne
  obtain ⟨y, hy, hyx⟩ := h x hx
  exact ⟨x, hx, y, hy, hyx, hmin y hy⟩

end MengLi.RafNeedsMaintenance
