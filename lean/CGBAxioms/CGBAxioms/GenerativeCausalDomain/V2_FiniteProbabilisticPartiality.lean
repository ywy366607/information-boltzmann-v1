import CGBAxioms.GenerativeCausalDomain.V1C_OrderedPartiality
import Mathlib.Data.Fintype.Option

/-! Candidate: one joint finite probability/partiality effect, using the existing
NoiseDist and finiteBind. `none` is non-completion, not an ordinary successful
value. This is a finite-carrier Kleisli model, not the general ωQBS powerdomain. -/
noncomputable section
open scoped BigOperators
namespace CGB.GenerativeCausalDomain

namespace FiniteProbPartial

abbrev Dist (X : Type*) [Fintype X] := NoiseDist (Option X)

/-- Keep failure mass in the distribution rather than renormalizing it away. -/
def pure {X : Type*} [Fintype X] [DecidableEq X] (x : X) : Dist X :=
  NoiseDist.dirac (some x)

def fail (X : Type*) [Fintype X] [DecidableEq X] : Dist X := NoiseDist.dirac none

def extend {X Y : Type*} [Fintype X] [Fintype Y] [DecidableEq Y]
    (f : X → Dist Y) : Option X → Dist Y
  | none => fail Y
  | some x => f x

def bind {X Y : Type*} [Fintype X] [Fintype Y] [DecidableEq Y]
    (p : Dist X) (f : X → Dist Y) : Dist Y := p.finiteBind (extend f)

theorem ext_prob {X : Type*} [Fintype X] {p q : NoiseDist X}
    (h : ∀ x, p.prob x = q.prob x) : p = q := by
  cases p with
  | mk p hp hs =>
    cases q with
    | mk q hq ht =>
      have he : p = q := funext h
      subst q
      rfl

 theorem bind_pure_left {X Y : Type*} [Fintype X] [Fintype Y]
    [DecidableEq X] [DecidableEq Y] (x : X) (f : X → Dist Y) : bind (pure x) f = f x := by
  apply ext_prob
  intro y
  exact NoiseDist.finiteBind_dirac_prob (some x) (extend f) y

 theorem bind_fail_left {X Y : Type*} [Fintype X] [Fintype Y]
    [DecidableEq X] [DecidableEq Y] (f : X → Dist Y) : bind (fail X) f = fail Y := by
  apply ext_prob
  intro y
  exact NoiseDist.finiteBind_dirac_prob (none : Option X) (extend f) y

 theorem bind_pure_right {X : Type*} [Fintype X] [DecidableEq X] (p : Dist X) : bind p pure = p := by
  have he : extend (@pure X _ _) = (NoiseDist.dirac : Option X → NoiseDist (Option X)) := by
    funext x
    cases x <;> rfl
  apply ext_prob
  intro y
  unfold bind
  rw [he]
  exact NoiseDist.finiteBind_return_prob p y

 theorem bind_assoc {X Y Z : Type*} [Fintype X] [Fintype Y] [Fintype Z]
    [DecidableEq Y] [DecidableEq Z]
    (p : Dist X) (f : X → Dist Y) (g : Y → Dist Z) :
    bind (bind p f) g = bind p (fun x => bind (f x) g) := by
  have he : (fun a => (extend f a).finiteBind (extend g)) = extend (fun x => bind (f x) g) := by
    funext a
    cases a with
    | none => exact bind_fail_left g
    | some x => rfl
  apply ext_prob
  intro z
  unfold bind
  rw [NoiseDist.finiteBind_assoc_prob]
  -- Keep the RHS in the same `bind` spelling as the function equality.
  change (p.finiteBind (fun a => (extend f a).finiteBind (extend g))).prob z =
    (p.finiteBind (extend (fun x => bind (f x) g))).prob z
  rw [he]

/-- Probability of successful completion is not silently reset to one. -/
def successMass {X : Type*} [Fintype X] (p : Dist X) : ℝ := 1 - p.prob none

 theorem failure_nondecreasing {X Y : Type*} [Fintype X] [Fintype Y] [DecidableEq Y]
    (p : Dist X) (f : X → Dist Y) : p.prob none ≤ (bind p f).prob none := by
  change p.prob none ≤ ∑ a : Option X, p.prob a * (extend f a).prob none
  have h : p.prob none * (extend f none).prob none ≤
      ∑ a : Option X, p.prob a * (extend f a).prob none :=
    Finset.single_le_sum
    (fun a _ => mul_nonneg (p.nonneg a) ((extend f a).nonneg none))
    (Finset.mem_univ (none : Option X))
  simpa [extend, fail, NoiseDist.dirac] using h

 theorem success_nongrowing {X Y : Type*} [Fintype X] [Fintype Y] [DecidableEq Y]
    (p : Dist X) (f : X → Dist Y) : successMass (bind p f) ≤ successMass p := by
  unfold successMass
  linarith [failure_nondecreasing p f]

/-- An actual success probability is the corresponding mass on `some y`.
Do not normalize until explicitly conditioning on completion. -/
def successWeight {X : Type*} [Fintype X] (p : Dist X) (x : X) : ℝ := p.prob (some x)

end FiniteProbPartial
end CGB.GenerativeCausalDomain
