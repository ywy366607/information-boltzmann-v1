import Std

/-!
A two-cut specialization of PublicContinuationCover.cover_iff_online and
the polarity of LifecoreUnifiedReduction.upCont. Predicate form to use Lean
core alone. X is visible at issue. Only a retained index K and the later
observation E are visible at resumption. A can include silence or an entire
public interaction. No control over the other party is assumed.

A failed contact must occur as a marked outcome. An empty transition is
illegal. Source-dependent preconditions, charges, deadlines, and effect
on future rights belong to the step and successor. A fixed realization
budget is assumed here, not a cost-free online search or a statistical model.
-/
namespace MengLi.LanguageUse

variable {H X A E Y P K : Type}

structure Contact (H X A E Y P : Type) where
  live : H → Prop
  see : H → X
  step : H → A → E → Y → Prop
  good : Y → P → Prop

variable (c : Contact H X A E Y P)

/-- A continuation is a response to public marks only. This checks a
    proposed issue in every still possible world at its visible source. -/
def works (x : X) (a : A) (tail : E → P) : Prop :=
  ∀ h, c.live h → c.see h = x →
    (∃ e y, c.step h a e y) ∧
    ∀ e y, c.step h a e y → c.good y (tail e)

/-- The same tail can be reached by different actions at different sources. -/
def serves (tail : E → P) (x : X) : Prop := ∃ a, works c x a tail

def realizes (issue : X → A) (keep : X → K) (resume : K → E → P) : Prop :=
  ∀ x, works c x (issue x) (resume (keep x))

/-- K private labels suffice exactly when K public response programs
    cover the issue contexts after quantifying over legal first moves.
    The cover need not be a partition. Classical choice is not an algorithm. -/
theorem implementation_iff_cover :
    (∃ (issue : X → A) (keep : X → K) (resume : K → E → P),
      realizes c issue keep resume) ↔
    ∃ menu : K → E → P, ∀ x, ∃ k, serves c (menu k) x := by
  constructor
  · rintro ⟨issue, keep, resume, valid⟩
    exact ⟨resume, fun x => ⟨keep x, issue x, valid x⟩⟩
  · rintro ⟨menu, cover⟩
    let keep := fun x => Classical.choose (cover x)
    have chooseIssue (x : X) : ∃ a, works c x a (menu (keep x)) :=
      Classical.choose_spec (cover x)
    exact ⟨fun x => Classical.choose (chooseIssue x), keep, menu,
      fun x => Classical.choose_spec (chooseIssue x)⟩

/-- Exact obstruction for a proposed merger under a fixed issue rule.
    A different policy for each hidden successor is not a public solution. -/
theorem fixed_issue_iff (issue : X → A) (keep : X → K) :
    (∃ resume, realizes c issue keep resume) ↔
    (∀ h, c.live h → ∃ e y, c.step h (issue (c.see h)) e y) ∧
    ∀ k e, ∃ p, ∀ h, c.live h → keep (c.see h) = k →
      ∀ y, c.step h (issue (c.see h)) e y → c.good y p := by
  constructor
  · rintro ⟨resume, valid⟩
    refine ⟨fun h hl => (valid (c.see h) h hl rfl).1, ?_⟩
    intro k e
    refine ⟨resume k e, ?_⟩
    intro h hl hk y hy
    rw [← hk]
    exact (valid (c.see h) h hl rfl).2 e y hy
  · rintro ⟨live, common⟩
    refine ⟨fun k e => Classical.choose (common k e), ?_⟩
    intro x h hl hx
    subst x
    exact ⟨live h hl, fun e y hy =>
      Classical.choose_spec (common (keep (c.see h)) e) h hl rfl y hy⟩

/-- A new use can force private separation even after rephrasing.
    The premise covers every available first move, not just the observed one. -/
theorem forced_distinction {x x' : X}
    (split : ∀ t, serves c t x → ¬ serves c t x')
    {issue : X → A} {keep : X → K} {resume : K → E → P}
    (v : realizes c issue keep resume) : keep x ≠ keep x' := by
  intro eq
  have hx := v x
  rw [eq] at hx
  exact split (resume (keep x')) ⟨issue x, hx⟩ ⟨issue x', v x'⟩

/-- A real interaction can discharge a private distinction. For instance
    the receiver may now return a usable mark, or the joint obligation
    may have changed. There need not be any decoding of the old source. -/
theorem release_iff :
    (∃ (issue : X → A) (resume : Unit → E → P),
      realizes c issue (fun _ => ()) resume) ↔
    ∃ t, ∀ x, serves c t x := by
  constructor
  · rintro ⟨issue, resume, v⟩
    exact ⟨resume (), fun x => ⟨issue x, v x⟩⟩
  · rintro ⟨t, cover⟩
    exact ⟨fun x => Classical.choose (cover x), fun _ => t,
      fun x => Classical.choose_spec (cover x)⟩

/-- An additional expression or method may replace the old implementation
    entirely. Compare only at a common public boundary and interpretation of
    E and P. If every new use can still be realized in the old system, the
    new system cannot lower the number of required private labels. -/
theorem transfer_cover {H' A' : Type} (d : Contact H' X A' E Y P)
    (simulate : ∀ t x, serves d t x → serves c t x)
    (solved : ∃ (issue : X → A') (keep : X → K) (resume : K → E → P),
      realizes d issue keep resume) :
    ∃ (issue : X → A) (keep : X → K) (resume : K → E → P),
      realizes c issue keep resume := by
  obtain ⟨menu, cover⟩ := (implementation_iff_cover d).mp solved
  apply (implementation_iff_cover c).mpr
  refine ⟨menu, ?_⟩
  intro x
  obtain ⟨k, ok⟩ := cover x
  exact ⟨k, simulate _ _ ok⟩

/-- Stronger, pinpoint the actual new use in *every* successful realization
    at this bound. Introducing a new spelling alone cannot explain the gain. -/
theorem gain_requires_used_difference {H' A' : Type} (d : Contact H' X A' E Y P)
    (oldImpossible : ¬ ∃ (issue : X → A) (keep : X → K) (resume : K → E → P),
      realizes c issue keep resume)
    {issue : X → A'} {keep : X → K} {resume : K → E → P}
    (success : realizes d issue keep resume) :
    ∃ x, works d x (issue x) (resume (keep x)) ∧ ¬ serves c (resume (keep x)) x := by
  apply Classical.byContradiction
  intro none
  apply oldImpossible
  apply (implementation_iff_cover c).mpr
  refine ⟨resume, fun x => ⟨keep x, ?_⟩⟩
  exact Classical.byContradiction fun miss => none ⟨x, success x, miss⟩

/-- The relevant counterexample is a whole family of alternatives: every
    candidate public suffix fails in some still possible successor. -/
theorem obstruction {issue : X → A} {keep : X → K}
    (live : ∀ h, c.live h → ∃ e y, c.step h (issue (c.see h)) e y) :
    (¬ ∃ resume, realizes c issue keep resume) ↔
    ∃ k e, ∀ p, ∃ h y, c.live h ∧ keep (c.see h) = k ∧
      c.step h (issue (c.see h)) e y ∧ ¬ c.good y p := by
  rw [fixed_issue_iff, and_iff_right live]
  constructor
  · intro no
    apply Classical.byContradiction
    intro none
    apply no
    intro k e
    apply Classical.byContradiction
    intro bad
    apply none
    refine ⟨k, e, fun p => ?_⟩
    apply Classical.byContradiction
    intro missing
    exact bad ⟨p, fun h hl hk y hy =>
      Classical.byContradiction fun fail => missing ⟨h, y, hl, hk, hy, fail⟩⟩
  · rintro ⟨k, e, all⟩ ok
    obtain ⟨p, valid⟩ := ok k e
    obtain ⟨h, y, hl, hk, step, bad⟩ := all p
    exact bad (valid h hl hk y step)

end MengLi.LanguageUse
