import Mathlib.Data.Fintype.Card
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Finset.Card
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Lean.Elab.Tactic.Omega

/-! These theorems concern explicit finite cost models, not V8 wall-time. -/
namespace CGB.GenerativeCausalDomain.V9.ChangeCost
open scoped BigOperators

section Replay
variable {I V : Type} [DecidableEq I]

/-- A store event changes at most one physical cell. -/
def store (state : I → V) (event : I × V) : I → V :=
  fun i => if i = event.1 then event.2 else state i

/-- Flat, manifest output: no lazy, aliased, or bulk writes. -/
def run (state : I → V) : List (I × V) → I → V
  | [] => state
  | event :: tail => run (store state event) tail

theorem run_eq_initial_of_not_written (state : I → V)
    (trace : List (I × V)) (i : I)
    (absent : i ∉ trace.map Prod.fst) :
    run state trace i = state i := by
  induction trace generalizing state with
  | nil => rfl
  | cons event tail ih =>
    simp only [List.map_cons, List.mem_cons, not_or] at absent
    rw [run, ih (store state event) absent.2]
    simp [store, absent.1]

theorem changed_mem_writes (state : I → V) (trace : List (I × V))
    (i : I) (changed : run state trace i ≠ state i) :
    i ∈ trace.map Prod.fst := by
  by_contra h
  exact changed (run_eq_initial_of_not_written state trace i h)

/-- Count distinct actual changes, not merely potentially affected cells. -/
theorem changed_cells_lower_bound (state : I → V) (trace : List (I × V))
    (changed : Finset I) (cert : ∀ i ∈ changed, run state trace i ≠ state i) :
    changed.card ≤ trace.length := by
  calc
    changed.card ≤ (trace.map Prod.fst).toFinset.card :=
      Finset.card_le_card (fun i hi => List.mem_toFinset.mpr
        (changed_mem_writes state trace i (cert i hi)))
    _ ≤ (trace.map Prod.fst).length := List.toFinset_card_le _
    _ = trace.length := by simp

/-- After writing the specified locations once, each touched cell contains
its requested value. Unlisted cells are unchanged by the previous lemma. -/
theorem run_mapped_writes (state next : I → V) (indices : List I) (i : I)
    (listed : i ∈ indices) :
    run state (indices.map fun j => (j, next j)) i = next i := by
  induction indices generalizing state with
  | nil => simp at listed
  | cons j js ih =>
    simp only [List.mem_cons] at listed
    simp only [List.map_cons, run]
    by_cases later : i ∈ js
    · exact ih (store state (j, next j)) later
    · rw [run_eq_initial_of_not_written]
      · rcases listed with h | h
        · simp [store, h]
        · exact (later h).elim
      · simpa only [List.map_map, Function.comp_def, List.map_id'] using later

end Replay

/-- The flat broadcast baseline really can attain the unit-store bound. -/
theorem flat_broadcast_attains (n : Nat) :
    ∃ trace : List (Fin n × Bool), trace.length = n ∧
      run (fun _ => false) trace = (fun _ => true) := by
  refine ⟨(List.finRange n).map (fun i => (i, true)), by simp, ?_⟩
  funext i
  exact run_mapped_writes (fun _ => false) (fun _ => true) (List.finRange n) i (by simp)

/-- One input bit changes every cell. The fresh baseline charges one store
per cell, with index/value supply free in this unit-store model. -/
theorem no_strict_gain_for_flat_broadcast (n : Nat)
    (trace : List (Fin n × Bool)) (otherCharges : Nat)
    (correct : run (fun _ => false) trace = (fun _ => true)) :
    ¬ trace.length + otherCharges < n := by
  have lower := changed_cells_lower_bound (fun _ => false) trace
    (Finset.univ : Finset (Fin n)) (by
      intro i _
      rw [correct]
      exact Bool.noConfusion)
  simp only [Finset.card_univ, Fintype.card_fin] at lower
  omega

section Cached
variable {I V : Type} [DecidableEq I]

/-- Omitted indices really are unchanged. False positives are allowed. -/
def Certified (affected : Finset I) (old next : I → V) : Prop :=
  ∀ i, i ∉ affected → old i = next i

/-- Extensional spec of patching, not a constant-time indexing claim. -/
def patch (affected : Finset I) (old evalNext : I → V) : I → V :=
  fun i => if i ∈ affected then evalNext i else old i

theorem patch_correct (affected : Finset I) (old next : I → V)
    (cert : Certified affected old next) : patch affected old next = next := by
  funext i
  by_cases h : i ∈ affected
  · simp [patch, h]
  · simpa [patch, h] using cert i h

omit [DecidableEq I] in
/-- Derive a conservative footprint from verified noninterference of each
output's dependency set and an observed source edit. -/
theorem affected_of_dependencies {K : Type} [DecidableEq K]
    (allOutputs : Finset I) (complete : ∀ i, i ∈ allOutputs)
    (dependencies : I → Finset K) (sourceChanges : Finset K)
    (oldInput newInput : K → V) (evaluate : (K → V) → I → V)
    (changes : ∀ k, k ∉ sourceChanges → oldInput k = newInput k)
    (depends : ∀ i, (∀ k ∈ dependencies i, oldInput k = newInput k) →
      evaluate oldInput i = evaluate newInput i) :
    Certified
      (allOutputs.filter fun i => (dependencies i ∩ sourceChanges).Nonempty)
      (evaluate oldInput) (evaluate newInput) := by
  intro i absent
  apply depends
  intro k hk
  apply changes
  intro inChanged
  exact absent (Finset.mem_filter.mpr ⟨complete i, k, Finset.mem_inter.mpr ⟨hk, inChanged⟩⟩)

/-- The cache patch can be realized by a concrete trace with exactly one
explicit write per affected location. Search and evaluation costs remain
separate charges in the ledger below. -/
theorem certified_patch_trace (affected : Finset I) (old next : I → V)
    (cert : Certified affected old next) :
    ∃ trace : List (I × V), trace.length = affected.card ∧ run old trace = next := by
  refine ⟨affected.toList.map (fun i => (i, next i)), by simp, ?_⟩
  funext i
  by_cases h : i ∈ affected
  · exact run_mapped_writes old next affected.toList i (by simpa using h)
  · rw [run_eq_initial_of_not_written]
    · exact cert i h
    · simpa only [List.map_map, Function.comp_def, List.map_id', Finset.mem_toList] using h

variable [Fintype I]

/-- Charges are in one specified scalar budget; space is billed, not
identified with time. Setup must be counted here or explicitly amortized.
Only identical shared charges may cancel between the two sides. -/
structure Overhead where
  buildTrace : Nat
  findAffected : Nat
  validate : Nat
  invalidate : Nat
  patchWrites : Nat
  reuseReads : Nat
  retainedMemoryBill : Nat
  outputDifference : Nat

def Overhead.total (o : Overhead) : Nat :=
  o.buildTrace + o.findAffected + o.validate + o.invalidate +
    o.patchWrites + o.reuseReads + o.retainedMemoryBill + o.outputDifference

def freshWork (w : I → Nat) : Nat := ∑ i, w i

def cachedWork (affected : Finset I) (w : I → Nat) (o : Overhead) : Nat :=
  (∑ i ∈ affected, w i) + o.total

def reuseWork (affected : Finset I) (w : I → Nat) : Nat :=
  ∑ i ∈ Finset.univ \ affected, w i

theorem fresh_work_partition (affected : Finset I) (w : I → Nat) :
    freshWork w = reuseWork affected w + ∑ i ∈ affected, w i := by
  exact (Finset.sum_sdiff (Finset.subset_univ affected)).symm

theorem strict_gain_iff (affected : Finset I) (w : I → Nat) (o : Overhead) :
    cachedWork affected w o < freshWork w ↔ o.total < reuseWork affected w := by
  rw [fresh_work_partition affected w]
  unfold cachedWork
  omega

/-- Correctness and exact break-even criterion for a certified footprint;
no guarantee that discovering the footprint is cheap. -/
theorem certified_strict_gain (affected : Finset I) (old next : I → V)
    (cert : Certified affected old next) (w : I → Nat) (o : Overhead)
    (pays : o.total < reuseWork affected w) :
    patch affected old next = next ∧ cachedWork affected w o < freshWork w :=
  ⟨patch_correct affected old next cert, (strict_gain_iff affected w o).2 pays⟩

end Cached

/-- One touched output in a small illustrative budget, with all eight
incremental charges nonzero. This is a proof in the stated cost model,
not a benchmark measurement. -/
example : cachedWork ({0} : Finset (Fin 4)) (fun _ => 10)
    ⟨1, 1, 1, 1, 1, 1, 1, 1⟩ < freshWork (fun _ : Fin 4 => 10) := by
  decide

#print axioms flat_broadcast_attains
#print axioms certified_patch_trace
#print axioms changed_cells_lower_bound
#print axioms no_strict_gain_for_flat_broadcast
#print axioms affected_of_dependencies
#print axioms certified_strict_gain

end CGB.GenerativeCausalDomain.V9.ChangeCost
