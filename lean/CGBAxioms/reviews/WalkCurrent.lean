import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.LinearAlgebra.LinearIndependent.Basic
import Mathlib.Tactic.Abel

/-! An additive representation of the edge counts of a directed, marked walk.
The edge type includes any marks to be counted. A reference path is supplied
as a signed count vector. No assumption about order-sensitive readouts or
the existence of a suitable directed reference tree is built into the result. -/

namespace CGB.WalkCurrent

open scoped BigOperators

universe u v w
variable {E : Type u} {V : Type v}

/-- The direction and mark are part of the edge identity. -/
inductive Walk (src dst : E → V) : V → V → Type (max u v) where
  | nil (x : V) : Walk src dst x x
  | cons (e : E) {z : V} :
      Walk src dst (dst e) z → Walk src dst (src e) z

variable {src dst : E → V} {x y z : V}

def Walk.append : {x y z : V} → Walk src dst x y → Walk src dst y z → Walk src dst x z
  | _, _, _, .nil _, tail => tail
  | _, _, _, .cons e head, tail => .cons e (head.append tail)

/-- An occurrence of one marked edge adds one to its coordinate. -/
def single {A : Type*} [DecidableEq A] (a : A) : A → ℤ :=
  fun b => if b = a then 1 else 0

variable [DecidableEq E]

def Walk.count : {x y : V} → Walk src dst x y → E → ℤ
  | _, _, .nil _ => 0
  | _, _, .cons e tail => single e + tail.count

/-- Difference between taking the new edge and taking the new reference path. -/
def chord (src dst : E → V) (P : V → E → ℤ) (e : E) : E → ℤ :=
  P (src e) + single e - P (dst e)

def residual (P : V → E → ℤ) (x : V) (f : E → ℤ) : E → ℤ :=
  f - P x

theorem residual_step (P : V → E → ℤ) (f : E → ℤ) (e : E) :
    residual P (dst e) (f + single e) =
      residual P (src e) f + chord src dst P e := by
  unfold residual chord
  abel

/-- On a forward tree edge the new reference path exactly extends the old one. -/
theorem chord_eq_zero_of_tree_step (P : V → E → ℤ) (e : E)
    (hP : P (dst e) = P (src e) + single e) : chord src dst P e = 0 := by
  simp [chord, hP]

def Walk.sumChords (P : V → E → ℤ) : {x y : V} → Walk src dst x y → E → ℤ
  | _, _, .nil _ => 0
  | _, _, .cons e tail => chord src dst P e + tail.sumChords P

/-- Only the endpoint reference paths survive telescoping along a legal walk. -/
theorem Walk.count_add_reference (P : V → E → ℤ) (p : Walk src dst x y) :
    p.count + P x = P y + p.sumChords P := by
  induction p with
  | nil a => simp [Walk.count, Walk.sumChords]
  | cons e tail ih =>
    simp only [Walk.count, Walk.sumChords, chord]
    calc
      single e + tail.count + P (src e) =
          (tail.count + P (dst e)) + (P (src e) + single e - P (dst e)) := by abel
      _ = _ := by rw [ih]; abel

theorem Walk.reconstruct_count (P : V → E → ℤ) (p : Walk src dst x y)
    (hroot : P x = 0) : p.count = P y + p.sumChords P := by
  simpa [hroot] using p.count_add_reference P

theorem Walk.count_append (p : Walk src dst x y) (tail : Walk src dst y z) :
    (p.append tail).count = p.count + tail.count := by
  induction p with
  | nil a => simp [Walk.append, Walk.count]
  | cons e head ih =>
    simp only [Walk.append, Walk.count, ih, add_assoc]

/-- Any count-dependent readout sees the same statistic. -/
theorem Walk.read_reconstructed {A : Type w} (read : (E → ℤ) → A)
    (P : V → E → ℤ) (p : Walk src dst x y) (hroot : P x = 0) :
    read (P y + p.sumChords P) = read p.count := by
  rw [← p.reconstruct_count P hroot]

/-- An identical legal update to both representations preserves every count readout. -/
theorem Walk.read_after_append {A : Type w} (read : (E → ℤ) → A)
    (P : V → E → ℤ) (p : Walk src dst x y) (hroot : P x = 0)
    (tail : Walk src dst y z) :
    read (P y + p.sumChords P + tail.count) = read (p.append tail).count := by
  rw [← p.reconstruct_count P hroot, Walk.count_append]

/-- If the reference paths are supported on tree edges, a chord has its own
unit coordinate among all off-tree edges. -/
theorem chord_private_coordinate (P : V → E → ℤ) (isTree : E → Prop)
    (hP : ∀ v e, ¬ isTree e → P v e = 0) (e k : E) (hk : ¬ isTree k) :
    chord src dst P e k = single e k := by
  simp [chord, hP _ _ hk]

/-- A finite linear combination of off-tree chords has its coefficient in
the corresponding private coordinate, hence the chords are independent. -/
theorem linearIndependent_chords (P : V → E → ℤ) (isTree : E → Prop)
    (hP : ∀ v e, ¬ isTree e → P v e = 0) :
    LinearIndependent ℤ (fun e : {e // ¬ isTree e} => chord src dst P e.1) := by
  classical
  rw [linearIndependent_iff']
  intro s c hsum j hj
  have hv : (∑ i ∈ s, c i • chord src dst P i.1 j.1) = 0 := by
    simpa only [Finset.sum_apply, Pi.smul_apply, Pi.zero_apply] using congrFun hsum j.1
  rw [Finset.sum_eq_single_of_mem j hj] at hv
  · simpa [chord_private_coordinate P isTree hP j.1 j.1 j.2, single , zsmul_eq_mul] using hv
  · intro i _ hne
    have hval : j.1 ≠ i.1 := fun he => hne (Subtype.ext he.symm)
    simp [chord_private_coordinate P isTree hP i.1 j.1 j.2, single, hval]

section Incidence

variable [Fintype E] [DecidableEq V]

/-- Arrival minus departure at each vertex. -/
def divergence (src dst : E → V) (f : E → ℤ) : V → ℤ :=
  fun v => ∑ e, f e * (single (dst e) v - single (src e) v)

omit [DecidableEq E] in
theorem divergence_add (f g : E → ℤ) :
    divergence src dst (f + g) = divergence src dst f + divergence src dst g := by
  ext v
  simp [divergence, add_mul, Finset.sum_add_distrib]

omit [DecidableEq E] in
theorem divergence_sub (f g : E → ℤ) :
    divergence src dst (f - g) = divergence src dst f - divergence src dst g := by
  ext v
  simp [divergence, sub_mul, Finset.sum_sub_distrib]

theorem divergence_single (e : E) :
    divergence src dst (single e) = single (dst e) - single (src e) := by
  ext v
  simp [divergence, single, ite_mul]

theorem Walk.divergence_count (p : Walk src dst x y) :
    divergence src dst p.count = single y - single x := by
  induction p with
  | nil a =>
    ext v
    simp [Walk.count, divergence]
  | cons e tail ih =>
    simp only [Walk.count, divergence_add, divergence_single, ih]
    abel

/-- A reference path with the usual endpoints turns each chord into a
signed circulation. -/
theorem divergence_chord_eq_zero (P : V → E → ℤ) (root : V)
    (hP : ∀ v, divergence src dst (P v) = single v - single root) (e : E) :
    divergence src dst (chord src dst P e) = 0 := by
  simp only [chord, divergence_sub, divergence_add, divergence_single, hP]
  abel

end Incidence

end CGB.WalkCurrent
