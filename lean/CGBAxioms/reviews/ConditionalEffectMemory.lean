import Mathlib.Algebra.Module.Submodule.Ker
import Mathlib.Topology.Algebra.Module.Basic
import Mathlib.Topology.Instances.Real.Lemmas
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Linarith

/-! On a directionally open domain, an exact linear memory of a nonconstant
conditional readout must preserve both its joint numerator and its mark mass.
This only addresses linear encodings and exact readout. -/

namespace CGB.ConditionalEffectMemory

variable {V W : Type*} [AddCommGroup V] [Module ℝ V]
  [AddCommGroup W] [Module ℝ W]

/-- A nonzero step is available at each point in each direction. -/
def DirectionallyOpen (U : Set V) : Prop :=
  ∀ x ∈ U, ∀ h : V, ∃ t : ℝ, t ≠ 0 ∧ x + t • h ∈ U

/-- The old memory suffices to compute the conditional readout on its domain. -/
def FactorsOn (U : Set V) (n d : V →ₗ[ℝ] ℝ) (q : V →ₗ[ℝ] W) : Prop :=
  ∀ ⦃x y : V⦄, x ∈ U → y ∈ U → q x = q y → n x / d x = n y / d y

theorem directionallyOpen_of_isOpen [TopologicalSpace V]
    [IsTopologicalAddGroup V] [ContinuousSMul ℝ V] {U : Set V}
    (hU : IsOpen U) : DirectionallyOpen U := by
  intro x hx h
  have hc : Continuous (fun t : ℝ => x + t • h) :=
    continuous_const.add (continuous_id.smul continuous_const)
  have hpre : IsOpen ((fun t : ℝ => x + t • h) ⁻¹' U) := hU.preimage hc
  have hzero : (0 : ℝ) ∈ (fun t : ℝ => x + t • h) ⁻¹' U := by simpa using hx
  obtain ⟨ε, hε, hball⟩ := Metric.isOpen_iff.mp hpre 0 hzero
  refine ⟨ε / 2, ne_of_gt (half_pos hε), hball ?_⟩
  change dist (ε / 2) 0 < ε
  rw [Real.dist_eq, sub_zero, abs_of_pos (half_pos hε)]
  linarith

variable {U : Set V} {n d : V →ₗ[ℝ] ℝ} {q : V →ₗ[ℝ] W}

/-- Constancy on fibers is precisely the existence of a decoder on old memories. -/
theorem exists_decoder_iff :
    (∃ f : W → ℝ, ∀ x ∈ U, f (q x) = n x / d x) ↔ FactorsOn U n d q := by
  constructor
  · rintro ⟨f, hf⟩ x y hx hy hq
    rw [← hf x hx, ← hf y hy, hq]
  · intro hf
    classical
    refine ⟨fun w => if h : ∃ x ∈ U, q x = w then
      n (Classical.choose h) / d (Classical.choose h) else 0, ?_⟩
    intro x hx
    have hex : ∃ y ∈ U, q y = q x := ⟨x, hx, rfl⟩
    dsimp only
    rw [dite_eq_left hex]
    exact hf (Classical.choose_spec hex).1 hx (Classical.choose_spec hex).2

private theorem cross_of_factors (hU : DirectionallyOpen U)
    (hpos : ∀ x ∈ U, 0 < d x) (hf : FactorsOn U n d q)
    {x h : V} (hx : x ∈ U) (hh : q h = 0) : n h * d x = d h * n x := by
  obtain ⟨t, ht, hxt⟩ := hU x hx h
  have hq : q (x + t • h) = q x := by simp [hh]
  have he := (div_eq_div_iff (ne_of_gt (hpos _ hxt)) (ne_of_gt (hpos _ hx))).mp
    (hf hxt hx hq)
  simp only [map_add, map_smul, smul_eq_mul] at he
  have hz : t * (n h * d x - d h * n x) = 0 := by linear_combination he
  exact sub_eq_zero.mp ((mul_eq_zero.mp hz).resolve_left ht)

/-- A nonconstant exact conditional readout forces both numerator and
denominator to vanish on all directions erased by the encoding. -/
theorem ker_le_of_factors (hU : DirectionallyOpen U)
    (hpos : ∀ x ∈ U, 0 < d x)
    (hvar : ∃ x ∈ U, ∃ y ∈ U, n x / d x ≠ n y / d y)
    (hf : FactorsOn U n d q) :
    LinearMap.ker q ≤ LinearMap.ker n ⊓ LinearMap.ker d := by
  obtain ⟨x, hx, y, hy, hne⟩ := hvar
  intro h hh
  have hx' := cross_of_factors hU hpos hf hx hh
  have hy' := cross_of_factors hU hpos hf hy hh
  have hxy : n x * d y ≠ n y * d x := fun he =>
    hne ((div_eq_div_iff (ne_of_gt (hpos x hx)) (ne_of_gt (hpos y hy))).mpr he)
  have hz : d h * (n x * d y - n y * d x) = 0 := by
    linear_combination -(d y) * hx' + d x * hy'
  have hd : d h = 0 := (mul_eq_zero.mp hz).resolve_right (sub_ne_zero.mpr hxy)
  have hnprod : n h * d x = 0 := by simpa [hd] using hx'
  have hn : n h = 0 := (mul_eq_zero.mp hnprod).resolve_right (ne_of_gt (hpos x hx))
  exact ⟨hn, hd⟩

theorem factors_of_ker_le (hk : LinearMap.ker q ≤ LinearMap.ker n ⊓ LinearMap.ker d) :
    FactorsOn U n d q := by
  intro x y _ _ hq
  have hxy : x - y ∈ LinearMap.ker q := LinearMap.mem_ker.mpr (by simp [hq])
  obtain ⟨hn, hd⟩ := hk hxy
  have hnxy : n x = n y := sub_eq_zero.mp (by simpa using LinearMap.mem_ker.mp hn)
  have hdxy : d x = d y := sub_eq_zero.mp (by simpa using LinearMap.mem_ker.mp hd)
  rw [hnxy, hdxy]

theorem factors_iff_ker_le (hU : DirectionallyOpen U) (hpos : ∀ x ∈ U, 0 < d x)
    (hvar : ∃ x ∈ U, ∃ y ∈ U, n x / d x ≠ n y / d y) :
    FactorsOn U n d q ↔ LinearMap.ker q ≤ LinearMap.ker n ⊓ LinearMap.ker d :=
  ⟨ker_le_of_factors hU hpos hvar, factors_of_ker_le⟩

/-- The proportional case has a constant decoder, irrespective of the memory. -/
theorem ratio_eq_of_proportional (hpos : ∀ x ∈ U, 0 < d x) {c : ℝ}
    (hn : ∀ x ∈ U, n x = c * d x) {x : V} (hx : x ∈ U) : n x / d x = c := by
  rw [hn x hx, mul_div_cancel_right₀ _ (ne_of_gt (hpos x hx))]

theorem factors_of_proportional (hpos : ∀ x ∈ U, 0 < d x) {c : ℝ}
    (hn : ∀ x ∈ U, n x = c * d x) : FactorsOn U n d q := by
  intro x y hx hy _
  exact (ratio_eq_of_proportional hpos hn hx).trans (ratio_eq_of_proportional hpos hn hy).symm

/-- An erased direction detected by a numerator or denominator yields
two memories that cannot be told apart but have different conditionals. -/
theorem separating_pair (hU : DirectionallyOpen U) (hpos : ∀ x ∈ U, 0 < d x)
    (hvar : ∃ x ∈ U, ∃ y ∈ U, n x / d x ≠ n y / d y)
    {h : V} (hq : q h = 0) (hn : n h ≠ 0 ∨ d h ≠ 0) :
    ∃ x ∈ U, ∃ y ∈ U, q x = q y ∧ n x / d x ≠ n y / d y := by
  classical
  by_contra hnone
  have hf : FactorsOn U n d q := by
    intro x y hx hy hxy
    by_contra hdiff
    exact hnone ⟨x, hx, y, hy, hxy, hdiff⟩
  obtain ⟨hn', hd'⟩ := ker_le_of_factors hU hpos hvar hf (LinearMap.mem_ker.mpr hq)
  exact hn.elim (fun he => he hn') (fun he => he hd')

/-- A real contradictory reply separates equal old means with different masses. -/
theorem correction_separates {r s w c y : ℝ}
    (hr : 0 < r) (hs : 0 < s) (hw : 0 < w) (hrs : r ≠ s) (hyc : y ≠ c) :
    (r * c + w * y) / (r + w) ≠ (s * c + w * y) / (s + w) := by
  intro h
  have hc := (div_eq_div_iff (ne_of_gt (add_pos hr hw)) (ne_of_gt (add_pos hs hw))).mp h
  have hz : (r - s) * w * (c - y) = 0 := by linear_combination hc
  exact (mul_ne_zero (mul_ne_zero (sub_ne_zero.mpr hrs) (ne_of_gt hw))
    (sub_ne_zero.mpr (Ne.symm hyc))) hz

/-- For a whole family of conditional rows, retaining the old readouts and
one separating correction per row determines all unnormalised cell weights.
The correcting outcome may depend on the row. It need not have occurred. -/
theorem correction_recovers_table {X Y : Type*}
    (mass mass' : X → ℝ) (prob prob' : X → Y → ℝ)
    (positive : ∀ x, 0 < mass x) (positive' : ∀ x, 0 < mass' x)
    (current : ∀ x i, prob x i = prob' x i)
    (corrected : ∀ x, ∃ i y w, 0 < w ∧ y ≠ prob x i ∧
      (mass x * prob x i + w * y) / (mass x + w) =
      (mass' x * prob' x i + w * y) / (mass' x + w)) :
    ∀ x i, mass x * prob x i = mass' x * prob' x i := by
  intro x i
  obtain ⟨j, y, w, hw, hy, heq⟩ := corrected x
  rw [← current x j] at heq
  have hm : mass x = mass' x := by
    by_contra h
    exact correction_separates (positive x) (positive' x) hw h hy heq
  rw [hm, current]

end CGB.ConditionalEffectMemory
