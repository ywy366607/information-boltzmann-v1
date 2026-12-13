import Mathlib.Data.Finset.Card
import Mathlib.Data.Fintype.Basic

/-! A cut in a public history. A program includes its choices after future marks.
    Costs, legal edits and all protected observations belong in the same relation. -/
namespace MengLi.PaidContinuation

open scoped Classical
variable {H P Q I A : Type*}

/-- A single program serves the whole set. Only the admissible public
    continuation may branch, never the selection at the cut. -/
def Common (ok : H → P → Prop) (U : Set H) : Prop :=
  ∃ p, ∀ h ∈ U, ok h p

/-- A carrier reports a public signal. The decisions on unreachable signals
    have no obligations. -/
def Works (ok : H → P → Prop) (signal : H → A) : Prop :=
  ∃ choose : A → P, ∀ h, ok h (choose (signal h))

theorem works_iff (ok : H → P → Prop) (s : H → A) :
    Works ok s ↔ ∀ a, Common ok {h | s h = a} := by
  constructor
  · rintro ⟨f, hf⟩ a
    refine ⟨f a, fun h ha => ?_⟩
    change s h = a at ha
    exact ha ▸ hf h
  · intro covers
    exact ⟨fun a => (covers a).choose, fun h => (covers (s h)).choose_spec h rfl⟩

/-- The comparison is uniform over possible losses of information.
    The replacing program can depend on the program, not on the lost entry. -/
theorem inclusion_iff (old : H → P → Prop) (new : H → Q → Prop) :
    (∀ U, Common old U → Common new U) ↔
    ∀ p, ∃ q, ∀ h, old h p → new h q := by
  constructor
  · exact fun sub p => sub {h | old h p} ⟨p, fun _ h => h⟩
  · rintro sim U ⟨p, hp⟩
    obtain ⟨q, hq⟩ := sim p
    exact ⟨q, fun h hh => hq h (hp h hh)⟩

/-- An explicit test class is complete for simulation. Forget precisely U,
    and retain all other public entries separately. -/
noncomputable def forget (U : Set H) (h : H) : Option H :=
  if h ∈ U then none else some h

theorem universal_test (old : H → P → Prop) (new : H → Q → Prop)
    (each : ∀ h, ∃ p, old h p) :
    (∀ U : Set H, Works old (forget U) → Works new (forget U)) ↔
    (∀ U, Common old U → Common new U) := by
  constructor
  · rintro test U ⟨p, hp⟩
    have ho : Works old (forget U) := by
      refine ⟨fun a => Option.elim a p (fun h => (each h).choose), fun h => ?_⟩
      by_cases hh : h ∈ U
      · simpa [forget, hh] using hp h hh
      · simpa [forget, hh] using (each h).choose_spec
    obtain ⟨f, hf⟩ := test U ho
    refine ⟨f none, fun h hh => ?_⟩
    simpa [forget, hh] using hf h
  · exact fun sub U hw => (works_iff new _).2 fun a =>
      sub _ ((works_iff old _).1 hw a)

variable [Fintype I]
noncomputable def spread (E : H → I → A) (U : Set H) : Finset I :=
  Finset.univ.filter fun i => ∃ x ∈ U, ∃ y ∈ U, E x i ≠ E y i

noncomputable def damaged (E : H → I → A) (D : Finset I) (x : H) (i : I) : Option A :=
  if i ∈ D then none else some (E x i)

theorem indistinguishable_iff (E : H → I → A) (U : Set H) (D : Finset I) :
    (∀ x ∈ U, ∀ y ∈ U, damaged E D x = damaged E D y) ↔ spread E U ⊆ D := by
  constructor
  · intro eq i hi
    obtain ⟨x,hx,y,hy,ne⟩ := (Finset.mem_filter.mp hi).2
    by_contra hd
    exact ne (by simpa [damaged, hd] using congrFun (eq x hx y hy) i)
  · intro sub x hx y hy
    funext i
    by_cases hd : i ∈ D
    · simp [damaged, hd]
    have e : E x i = E y i := by
      by_contra ne
      exact hd (sub (Finset.mem_filter.mpr ⟨Finset.mem_univ _, x,hx,y,hy,ne⟩))
    simp [damaged, hd, e]

/-- The recovery program is chosen after the erasure pattern is observed.
    No finite bound on the size of H or the set of plans is needed. -/
theorem erasure_iff [Nonempty P] (ok : H → P → Prop) (E : H → I → A) (k : ℕ) :
    (∀ D : Finset I, D.card ≤ k → Works ok (damaged E D)) ↔
    (∀ U, (spread E U).card ≤ k → Common ok U) := by
  constructor
  · intro can U hc
    obtain ⟨f, hf⟩ := can (spread E U) hc
    by_cases hu : U.Nonempty
    · obtain ⟨x,hx⟩ := hu
      refine ⟨f (damaged E (spread E U) x), fun y hy => ?_⟩
      rw [((indistinguishable_iff E U _).2 (fun _ hi => hi)) x hx y hy]
      exact hf y
    · exact ⟨Classical.arbitrary P, fun y hy => False.elim (hu ⟨y,hy⟩)⟩
  · intro rule D hD
    refine (works_iff ok _).2 fun a => rule _ (le_trans (Finset.card_le_card ?_) hD)
    rw [← indistinguishable_iff]
    intro x hx y hy
    exact Eq.trans hx (Eq.symm hy)

/-- If every edit from the same centre touches only the same at-most-k
    coordinates, the whole edit family must admit a common continuation.
    Distinct edits may individually be cheap when their supports differ. -/
theorem shared_edit_budget [Nonempty P] (ok : H → P → Prop) (E : H → I → A) (k : ℕ)
    (safe : ∀ D : Finset I, D.card ≤ k → Works ok (damaged E D))
    (U : Set H) (centre : I → A) (D : Finset I) (small : D.card ≤ k)
    (locality : ∀ h ∈ U, ∀ i ∉ D, E h i = centre i) :
    Common ok U := by
  refine (erasure_iff ok E k).mp safe U (le_trans (Finset.card_le_card ?_) small)
  intro i hi
  obtain ⟨x,hx,y,hy,ne⟩ := (Finset.mem_filter.mp hi).2
  by_contra hd
  exact ne ((locality x hx i hd).trans (locality y hy i hd).symm)

/-- V19.11 is the case whose only permitted program is the exact answer. -/
theorem exact_pair [Nonempty H] (E : H → I → A) (k : ℕ) :
    (∀ U, (spread E U).card ≤ k → Common (fun h p => h = p) U) ↔
    (∀ x y, x ≠ y → k < (Finset.univ.filter fun i => E x i ≠ E y i).card) := by
  constructor
  · intro h x y ne
    apply Nat.lt_of_not_ge
    intro small
    have sub : spread E {x,y} ⊆ Finset.univ.filter (fun i => E x i ≠ E y i) := by
      intro i hi
      obtain ⟨u,hu,v,hv,hn⟩ := (Finset.mem_filter.mp hi).2
      refine Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩
      simp only [Set.mem_insert_iff, Set.mem_singleton_iff] at hu hv
      rcases hu with rfl|rfl <;> rcases hv with rfl|rfl <;> first | exact hn | exact Ne.symm hn | exact False.elim (hn rfl)
    obtain ⟨p,hp⟩ := h {x,y} (le_trans (Finset.card_le_card sub) small)
    exact ne ((hp x (by simp)).trans (hp y (by simp)).symm)
  · intro h U small
    by_cases hu : U.Nonempty
    · obtain ⟨x,hx⟩ := hu
      refine ⟨x, fun y hy => ?_⟩
      by_contra ne
      apply (Nat.not_lt_of_ge small)
      apply lt_of_lt_of_le (h y x ne) (Finset.card_le_card ?_)
      exact fun i hi => Finset.mem_filter.mpr ⟨Finset.mem_univ _, y,hy,x,hx,(Finset.mem_filter.mp hi).2⟩
    · exact ⟨Classical.arbitrary H, fun y hy => False.elim (hu ⟨y,hy⟩)⟩

end MengLi.PaidContinuation
