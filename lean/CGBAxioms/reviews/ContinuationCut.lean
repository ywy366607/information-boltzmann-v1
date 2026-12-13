import reviews.PaidContinuation

/-! A realized choice may consume a distinction before the next memory cut.
    H contains public input only. A is an immediate choice, P a public continuation
    that can branch on later marks. The relation includes the cost and legal
    effects of the entire pair. No implicit read-back of the choice is available. -/
namespace MengLi.PaidContinuation

variable {H A P Z : Type*} (ok : H → A → P → Prop)

/-- Both the action and its continuation are selected from what survived. -/
def delayed (h : H) (ap : A × P) := ok h ap.1 ap.2

/-- The action is selected while the public input is still available. -/
def issued (h : H) (p : P) := ∃ a, ok h a p

theorem issued_iff (s : H → Z) :
    Works (issued ok) s ↔ ∃ act : H → A, ∃ tail : Z → P,
      ∀ h, ok h (act h) (tail (s h)) := by
  constructor
  · rintro ⟨tail, legal⟩
    exact ⟨fun h => (legal h).choose, tail, fun h => (legal h).choose_spec⟩
  · rintro ⟨act, tail, legal⟩
    exact ⟨tail, fun h => ⟨act h, legal h⟩⟩

theorem move_earlier (s : H → Z) (late : Works (delayed ok) s) :
    Works (issued ok) s := by
  obtain ⟨choose, h⟩ := late
  exact ⟨fun z => (choose z).2, fun x => ⟨(choose (s x)).1, h x⟩⟩

/-- Refining the retained signal by the action restores the delayed program. -/
theorem keep_choice (s : H → Z) (early : Works (issued ok) s) :
    ∃ act : H → A, Works (delayed ok) (fun h => (act h, s h)) := by
  obtain ⟨act, tail, h⟩ := (issued_iff ok s).mp early
  exact ⟨act, fun z => (z.1, tail z.2), h⟩

/-- When can every early solution survive moving the cut to before the action?
    A replacement tail is allowed, but the whole earlier success set must be
    handled by one pair. This uses the inherited public-program inclusion lemma. -/
theorem move_later_iff :
    (∀ U, Common (issued ok) U → Common (delayed ok) U) ↔
    ∀ p, ∃ ap : A × P, ∀ h, (∃ a, ok h a p) → ok h ap.1 ap.2 :=
  inclusion_iff (issued ok) (delayed ok)

/-- A lower bound for both cuts. If each entrance forces its own answer,
    that answer must be readable from any successful signal. -/
theorem forced_read {B D : Type*} (rel : H → B → Prop)
    (read : B → D) (answer : H → D)
    (forces : ∀ h b, rel h b → read b = answer h)
    (s : H → Z) (works : Works rel s) :
    ∃ decode : Z → D, ∀ h, decode (s h) = answer h := by
  obtain ⟨choose, legal⟩ := works
  exact ⟨fun z => read (choose z), fun h => forces h _ (legal h)⟩

end MengLi.PaidContinuation
