import Mathlib.Data.Set.Basic

/-! A public continuation cover is the cell form of an online machine.
A cell is a set of public entrances consistent with one memory index. Cells
may overlap. Only actual initial entrances may initialize the machine, and
each later update reads just its current index and the new public mark.
The result works for any index type, including a finite one. -/

namespace CGB.PublicContinuationCover

universe u v w z
variable {H : Type u} {A : Type v} {Y : Type w} {K : Type z}

/-- At each cell, one action works for every member. For each public mark,
one new cell covers all possible successors of that action in this cell. -/
structure Cover (K : Type z) (initial : Set H) (good : H → A → Prop)
    (step : H → A → Y → H → Prop) where
  cell : K → Set H
  initial_covered : ∀ h ∈ initial, ∃ k, h ∈ cell k
  closed : ∀ k, ∃ a, (∀ h ∈ cell k, good h a) ∧
    ∀ y, ∃ k', ∀ h ∈ cell k, ∀ h', step h a y h' → h' ∈ cell k'

structure Online (A : Type v) (Y : Type w) (K : Type z) (initial : Set H) where
  encode : {h : H // h ∈ initial} → K
  act : K → A
  update : K → Y → K

/-- A pair is reached from an initial entrance by any possible sequence of
public marks and successors. This definition places no admissibility
assumption on the actual action chosen by the machine. -/
inductive Reachable {initial : Set H} (machine : Online A Y K initial)
    (step : H → A → Y → H → Prop) : H → K → Prop
  | start (h : {h : H // h ∈ initial}) :
      Reachable machine step h.1 (machine.encode h)
  | next {h : H} {k : K} {y : Y} {h' : H} :
      Reachable machine step h k →
      step h (machine.act k) y h' →
      Reachable machine step h' (machine.update k y)

variable {initial : Set H} {good : H → A → Prop} {step : H → A → Y → H → Prop}

/-- A cover supplies a fixed action and observation update for each index. -/
noncomputable def Cover.online (cover : Cover K initial good step) :
    Online A Y K initial where
  encode h := Classical.choose (cover.initial_covered h.1 h.2)
  act k := Classical.choose (cover.closed k)
  update k y := Classical.choose ((Classical.choose_spec (cover.closed k)).2 y)

theorem Cover.reachable_mem (cover : Cover K initial good step)
    {h : H} {k : K} (hr : Reachable cover.online step h k) :
    h ∈ cover.cell k := by
  induction hr with
  | start h =>
    exact Classical.choose_spec (cover.initial_covered h.1 h.2)
  | @next h k y h' _ moved ih =>
    exact Classical.choose_spec ((Classical.choose_spec (cover.closed k)).2 y)
      h ih h' moved

theorem Cover.reachable_good (cover : Cover K initial good step)
    {h : H} {k : K} (hr : Reachable cover.online step h k) :
    good h (cover.online.act k) :=
  (Classical.choose_spec (cover.closed k)).1 h (cover.reachable_mem hr)

/-- The converse takes exactly the reachable pairs as its cells, so it
places no new requirement on entrances the machine never reaches. -/
def Online.cover (machine : Online A Y K initial)
    (safe : ∀ h k, Reachable machine step h k → good h (machine.act k)) :
    Cover K initial good step where
  cell k := {h | Reachable machine step h k}
  initial_covered h hh := ⟨machine.encode ⟨h, hh⟩, Reachable.start ⟨h, hh⟩⟩
  closed k :=
    ⟨machine.act k, fun h hr => safe h k hr,
      fun y => ⟨machine.update k y, fun _ hr _ moved => Reachable.next hr moved⟩⟩

/-- The existence of a common, successor-closed continuation cover is
equivalent to online admissibility with the same number of memory indices. -/
theorem cover_iff_online :
    Nonempty (Cover K initial good step) ↔
      ∃ machine : Online A Y K initial,
        ∀ h k, Reachable machine step h k → good h (machine.act k) := by
  constructor
  · rintro ⟨cover⟩
    exact ⟨cover.online, fun _ _ hr => cover.reachable_good hr⟩
  · rintro ⟨machine, safe⟩
    exact ⟨machine.cover safe⟩

/-- A check on a finite-memory policy extends to all of its legal runs.
    Neither this predicate nor the reachability above uses an oracle for
    the next observation. -/
def Run (m : Online A Y K initial) (step : H → A → Y → H → Prop)
    (x : ℕ → H) (s : ℕ → K) : Prop :=
  Reachable m step (x 0) (s 0) ∧
    ∀ n, ∃ y, step (x n) (m.act (s n)) y (x (n+1)) ∧ s (n+1) = m.update (s n) y

variable {m : Online A Y K initial} {x : ℕ → H} {s : ℕ → K}

theorem Run.reached (run : Run m step x s) (n : ℕ) :
    Reachable m step (x n) (s n) := by
  induction n with
  | zero => exact run.1
  | succ n ih =>
    obtain ⟨y, he, hm⟩ := run.2 n
    rw [hm]
    exact Reachable.next ih he

/-- Local rank descent away from the target guarantees a return from every
    date on every infinite execution. On finite graphs we separately check
    that the selected move always has a successor. -/
theorem visits (run : Run m step x s) (T : Set H) (rank : H → K → ℕ)
    (drop : ∀ h k, Reachable m step h k → h ∉ T →
      ∀ y h', step h (m.act k) y h' → rank h' (m.update k y) < rank h k)
    (n : ℕ) : ∃ j ≥ n, x j ∈ T := by
  by_contra hn
  have bound (i : ℕ) : rank (x (n+i)) (s (n+i)) + i ≤ rank (x n) (s n) := by
    induction i with
    | zero => simp
    | succ i ih =>
      have out : x (n+i) ∉ T := fun inT => hn ⟨n+i, Nat.le_add_right n i, inT⟩
      obtain ⟨y, he, hu⟩ := run.2 (n+i)
      have dec := drop _ _ (run.reached (n+i)) out y _ he
      rw [← hu] at dec
      change rank (x (n+i+1)) (s (n+i+1)) + (i+1) ≤ _
      omega
  have := bound (rank (x n) (s n) + 1)
  omega

/-- A one-use bridge. If all successors after paying are in the base region
    and the policy stays there without further payment, no run pays twice. -/
theorem at_most_once (run : Run m step x s) (base : Set H) (pays : H → A → Prop)
    (closed : ∀ h k, Reachable m step h k → h ∈ base → ¬ pays h (m.act k))
    (into : ∀ h k, Reachable m step h k → h ∈ base ∨ pays h (m.act k) →
      ∀ y h', step h (m.act k) y h' → h' ∈ base)
    (i j : ℕ) (lt : i < j) (paid : pays (x i) (m.act (s i))) :
    ¬ pays (x j) (m.act (s j)) := by
  apply closed _ _ (run.reached j)
  induction j, lt using Nat.le_induction with
  | base =>
    obtain ⟨y, he, _⟩ := run.2 i
    exact into _ _ (run.reached i) (Or.inr paid) y _ he
  | succ j _ prev =>
    obtain ⟨y, he, _⟩ := run.2 j
    exact into _ _ (run.reached j) (Or.inl prev) y _ he

end CGB.PublicContinuationCover
