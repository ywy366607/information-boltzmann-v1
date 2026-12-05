import reviews.NativeRelationGeometry
import reviews.CausalOperatorLearning

/-! A resource ceiling is independent of lifetime population size. Existing
cells and their null read embed by zero padding; signed read evidence admits
additional candidates. These are geometry/work statements, not a proof of
external semantic sufficiency or power-law escape. -/
noncomputable section
open scoped BigOperators
namespace CGB.WorkspaceExpansion
variable {I J : Type*} [Fintype I] [Fintype J]

def extend (x : I → ℝ) : I ⊕ J → ℝ := Sum.elim x (fun _ => 0)

theorem retained_cell (x : I → ℝ) (i : I) : extend (J:=J) x (.inl i) = x i := rfl

theorem new_cell_zero (x : I → ℝ) (j : J) : extend x (.inr j) = 0 := rfl

theorem state_energy_preserved (x : I → ℝ) :
    (∑ i : I ⊕ J, (extend x i)^2) = ∑ i, (x i)^2 := by
  simp [extend, Fintype.sum_sum_type]

theorem null_read_preserved (mass value : I → ℝ) (empty : ℝ) :
    (∑ i : I ⊕ J, extend mass i * extend value i) /
      (empty + ∑ i : I ⊕ J, extend mass i) =
    (∑ i, mass i * value i) / (empty + ∑ i, mass i) := by
  simp [extend, Fintype.sum_sum_type]

variable {A : Type*} [DecidableEq A]

def admitted (base pool : Finset A) (count : A → ℕ) (credit : A → ℝ) :=
  base ∪ pool.filter (fun i => count i > 0 ∧ credit i > 0)

theorem retains_baseline (base pool : Finset A) (count : A → ℕ) (credit : A → ℝ) :
    base ⊆ admitted base pool count credit := Finset.subset_union_left

theorem extras_have_read_evidence (base pool : Finset A) (count : A → ℕ)
    (credit : A → ℝ) (i : A) (hi : i ∈ admitted base pool count credit)
    (hbase : i ∉ base) : count i > 0 ∧ credit i > 0 := by
  have h : i ∈ pool ∧ count i > 0 ∧ credit i > 0 := by
    simpa [admitted, Finset.mem_union, Finset.mem_filter, hbase] using hi
  exact h.2

theorem actual_frame_energy_monotone (old extra : Finset A) (response : A → ℝ)
    (hd : Disjoint old extra) :
    (∑ i ∈ old, (response i)^2) ≤ ∑ i ∈ old ∪ extra, (response i)^2 := by
  rw [Finset.sum_union hd]
  exact le_add_of_nonneg_right (Finset.sum_nonneg (fun _ _ => sq_nonneg _))

theorem active_work_invoice (active capacity pool ceiling : ℕ)
    (cell read other : ℝ) (hc : 0 ≤ cell) (hr : 0 ≤ read)
    (ha : active ≤ capacity) (hp : pool ≤ ceiling) :
    other + active*cell + pool*read ≤ other + capacity*cell + ceiling*read := by
  have hha : (active : ℝ) ≤ capacity := by exact_mod_cast ha
  have hhp : (pool : ℝ) ≤ ceiling := by exact_mod_cast hp
  nlinarith

#print axioms retained_cell
#print axioms new_cell_zero
#print axioms state_energy_preserved
#print axioms null_read_preserved
#print axioms retains_baseline
#print axioms extras_have_read_evidence
#print axioms actual_frame_energy_monotone
#print axioms active_work_invoice
end CGB.WorkspaceExpansion
