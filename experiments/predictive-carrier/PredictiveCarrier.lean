/- A representation lemma for finite certified projections. Completeness of
   test selection and arithmetic are separate from the simulation theorem. -/
namespace PredictiveCarrier

universe u v w x y
structure Realization (S : Type u) (A : Type v) (O : Type w) (Z : Type x) where
  step : A → S → S
  observe : S → O
  encode : S → Z
  evolve : A → Z → Z
  read : Z → O
  validStep : ∀ a s, encode (step a s) = evolve a (encode s)
  validRead : ∀ s, observe s = read (encode s)

def run {S : Type u} {A : Type v} (step : A → S → S) (s : S) : List A → S
  | [] => s
  | a :: rest => run step (step a s) rest

theorem commute_run {S : Type u} {A : Type v} {O : Type w} {Z : Type x}
    (r : Realization S A O Z) (s : S) (history : List A) :
    r.encode (run r.step s history) = run r.evolve (r.encode s) history := by
  induction history generalizing s with
  | nil => rfl
  | cons a rest ih =>
    simp only [run, ih, r.validStep]

theorem commute_read {S : Type u} {A : Type v} {O : Type w} {Z : Type x}
    (r : Realization S A O Z) (s : S) (history : List A) :
    r.observe (run r.step s history) = r.read (run r.evolve (r.encode s) history) := by
  rw [r.validRead, commute_run r s history]

/-- A new test is recoverable on the old chart exactly when it does not
    split a fiber; only the forward (falsifier) direction is needed below. -/
theorem changed_read_cannot_descend {S : Type u} {Z : Type x} {O : Type w}
    (q : S → Z) (probe : S → O) {s t : S} (same : q s = q t)
    (different : probe s ≠ probe t) :
    ¬ ∃ dec : Z → O, ∀ x, dec (q x) = probe x := by
  intro ⟨dec, h⟩
  apply different
  rw [← h s, ← h t, same]

/-- A real edit crossing from one chart to another requires its own
    commutative square; sharing a version ID is not such a square. -/
theorem commute_across_edit {S : Type u} {A : Type v} {O : Type w}
    {Z : Type x} {W : Type y} (old : Realization S A O Z)
    (new : Realization S A O W) (edit : S → S) (migrate : Z → W)
    (h : ∀ s, new.encode (edit s) = migrate (old.encode s))
    (s : S) (before after : List A) :
    new.observe (run new.step (edit (run old.step s before)) after) =
    new.read (run new.evolve (migrate (run old.evolve (old.encode s) before)) after) := by
  rw [commute_read new, h, commute_run old]


/-- Equality means indistinguishability under *all* admitted continuation
    tests, including any evidence/edit commands in the alphabet. -/
def Future {S : Type u} {A : Type v} {O : Type w}
    (step : A → S → S) (observe : S → O) : Setoid S where
  r s t := ∀ history, observe (run step s history) = observe (run step t history)
  iseqv := ⟨fun _ _ => rfl, fun h w => (h w).symm, fun h g w => (h w).trans (g w)⟩

def quotientRealization {S : Type u} {A : Type v} {O : Type w}
    (step : A → S → S) (observe : S → O) :
    Realization S A O (Quotient (Future step observe)) where
  step := step
  observe := observe
  encode := Quotient.mk (Future step observe)
  evolve := fun a => Quotient.lift (fun s => Quotient.mk (Future step observe) (step a s))
    (fun _ _ h => Quotient.sound (fun w => h (a :: w)))
  read := Quotient.lift observe (fun _ _ h => h [])
  validStep := fun _ _ => rfl
  validRead := fun _ => rfl

/-- Any exact finite chart can merge only future-indistinguishable states.
    Combined with quotientRealization, this gives the coarsest exact
    behavioral identification, not an algorithm for an infinite D. -/
theorem same_code_implies_same_future {S : Type u} {A : Type v} {O : Type w} {Z : Type x}
    (r : Realization S A O Z) {s t : S} (h : r.encode s = r.encode t) :
    (Future r.step r.observe).r s t := by
  intro history
  rw [commute_read r s history, commute_read r t history, h]

/-- An exact universal carrier with exhaustively enumerable codes cannot
    realize every Boolean observable table of the unrestricted domain. -/
theorem no_universal_exact_table {Code : Type u} (enumerate : Nat → Code)
    (covers : ∀ c, ∃ n, enumerate n = c) (read : Code → Nat → Bool) :
    ¬ ∀ table : Nat → Bool, ∃ c, ∀ k, read c k = table k := by
  intro all
  obtain ⟨c, hc⟩ := all (fun n => !(read (enumerate n) n))
  obtain ⟨n, hn⟩ := covers c
  have h := hc n
  rw [hn] at h
  cases v : read c n <;> simp [v] at h

end PredictiveCarrier
