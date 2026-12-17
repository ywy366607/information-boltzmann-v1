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

/- A replayable, deterministic test is a specialization, not an assumption
   about dialogue. A context returns the SAME problem on a narrower support.
   No choice of spelling, tokenizer, cost or history identifier is built in. -/
namespace Distinction

variable {World Form : Type} (holds : Form → World → Prop)

def after (live : World → Prop) (uses : Form → Prop) (w : World) : Prop :=
  live w ∧ ∀ f, uses f → holds f w

def singlesOut (live : World → Prop) (uses : Form → Prop) (w : World) : Prop :=
  after holds live uses w ∧ ∀ v, after holds live uses v → v = w

theorem residual (live : World → Prop) (left right : Form → Prop) :
    after holds live (fun f => left f ∨ right f) =
    after holds (after holds live left) right := by
  funext w
  apply propext
  constructor
  · rintro ⟨ok, both⟩
    exact ⟨⟨ok, fun f h => both f (.inl h)⟩, fun f h => both f (.inr h)⟩
  · rintro ⟨⟨ok, l⟩, r⟩
    exact ⟨ok, fun f h => h.elim (l f) (r f)⟩

/-- In the read-only instrument, the response on the full domain determines
    the transformation on *every* residual domain. Spelling is not an input
    to the equality test. This fails for general state-changing contacts. -/
theorem sameEffect {live : World → Prop} {u v : Form → Prop} :
    after holds live u = after holds live v ↔
    ∀ left : Form → Prop,
      after holds (after holds live left) u = after holds (after holds live left) v := by
  have swap (a b : Form → Prop) :
      after holds (after holds live a) b = after holds (after holds live b) a := by
    rw [← residual, ← residual]
    simp only [or_comm]
  constructor
  · intro eq left
    rw [swap left u, swap left v, eq]
  · intro all
    have empty : after holds live (fun _ => False) = live := by
      funext w
      simp [after]
    simpa only [empty] using all (fun _ => False)

theorem method (live : World → Prop) (left right : Form → Prop) (w : World) :
    singlesOut holds live (fun f => left f ∨ right f) w ↔
    singlesOut holds (after holds live left) right w := by
  unfold singlesOut
  rw [residual]

/-- An indispensable part leaves an actual rival when removed. Any
    successful substitute must separate that rival, regardless of form. -/
theorem missingPart {live : World → Prop} {left right : Form → Prop} {w : World}
    (ok : singlesOut holds live (fun f => left f ∨ right f) w)
    (need : ¬ singlesOut holds live left w) :
    ∃ v, v ≠ w ∧ after holds live left v ∧
      ∀ alt : Form → Prop, singlesOut holds (after holds live left) alt w →
        ∃ f, alt f ∧ holds f w ∧ ¬ holds f v := by
  have kept := ((method holds live left right w).mp ok).1.1
  have rival : ∃ v, v ≠ w ∧ after holds live left v := by
    apply Classical.byContradiction
    intro none
    exact need ⟨kept, fun v hv =>
      Classical.byContradiction fun diff => none ⟨v, diff, hv⟩⟩
  obtain ⟨v, diff, hv⟩ := rival
  refine ⟨v, diff, hv, ?_⟩
  intro alt wins
  apply Classical.byContradiction
  intro none
  exact diff (wins.2 v ⟨hv, fun f hf =>
    Classical.byContradiction fun miss => none ⟨f, hf, wins.1.2 f hf, miss⟩⟩)

/-- Counterexamples can be inherited by weaker tests under domain growth.
    Uniqueness, in contrast, needs revalidation. -/
theorem witnessesPersist {old new : World → Prop} {strong weak : Form}
    (growth : ∀ w, old w → new w)
    (factor : ∀ w, holds strong w → holds weak w)
    (two : ∃ u v, u ≠ v ∧ old u ∧ old v ∧ holds strong u ∧ holds strong v) :
    ∃ u v, u ≠ v ∧ new u ∧ new v ∧ holds weak u ∧ holds weak v := by
  obtain ⟨u, v, h, a, b, x, y⟩ := two
  exact ⟨u, v, h, growth u a, growth v b, factor u x, factor v y⟩

end Distinction

/- A latent coordinate is a readout on a public history/belief, not a
   spelling. Queries may include interventions, costs and revision probes.
   If the family is closed under prefixing one more public action, every
   such action acts on the image of the coordinates, with no syntax test.
   Failed, illegal and pending continuations must have explicit readings. -/
namespace FutureRead

variable {State Act Test Value : Type}
variable (read : State → Test → Value) (run : Act → State → State)

def carrier := {z : Test → Value // ∃ s, read s = z}

def encode (s : State) : carrier read := ⟨read s, s, rfl⟩

variable (prefixTest : Act → Test → Test)
variable (consistent : ∀ a s q, read (run a s) q = read s (prefixTest a q))

include consistent in
theorem closed (a : Act) (z : carrier read) :
    ∃ s, read s = fun q => z.val (prefixTest a q) := by
  obtain ⟨s, h⟩ := z.property
  exact ⟨run a s, funext fun q => (consistent a s q).trans (congrFun h _)⟩

def act (a : Act) (z : carrier read) : carrier read :=
  ⟨fun q => z.val (prefixTest a q), closed read run prefixTest consistent a z⟩

theorem descends (a : Act) (s : State) :
    act read run prefixTest consistent a (encode read s) = encode read (run a s) := by
  apply Subtype.ext
  exact funext fun q => (consistent a s q).symm

/-- Two expressions can share the transformation precisely when all their
    pulled-back readings agree, even if their surface forms differ. -/
theorem share_iff (a b : Act) :
    act read run prefixTest consistent a = act read run prefixTest consistent b ↔
    ∀ s q, read (run a s) q = read (run b s) q := by
  constructor
  · intro eq s q
    have h := congrFun eq (encode read s)
    rw [descends, descends] at h
    exact congrFun (congrArg Subtype.val h) q
  · intro same
    funext z
    obtain ⟨s, h⟩ := z.property
    rw [show z = encode read s from Subtype.ext h.symm, descends, descends]
    exact Subtype.ext (funext (same s))

end FutureRead

end MengLi.LanguageUse
