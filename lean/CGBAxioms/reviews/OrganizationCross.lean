import Mathlib.Algebra.Field.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-! Two independent paths can jointly expose a new distinction. The minor
tests independence at both ends, and a nonzero entry gives an explicit
one-component reconstruction when every such test vanishes. -/

namespace CGB.OrganizationCross

variable {I J R : Type*}

section Ring

variable [CommRing R]

def minor (M : I → J → R) (i k : I) (j l : J) : R :=
  M i j * M k l - M i l * M k j

theorem outer_minor (a : I → R) (b : J → R) (i k : I) (j l : J) :
    minor (fun x y => a x * b y) i k j l = 0 := by
  unfold minor
  ring

theorem sum_outer_minor (a c : I → R) (b d : J → R) (i k : I) (j l : J) :
    minor (fun x y => a x * b y + c x * d y) i k j l =
      (a i * c k - a k * c i) * (b j * d l - b l * d j) := by
  unfold minor
  ring

theorem rescale_minor (M : I → J → R) (s : I → R) (t : J → R)
    (i k : I) (j l : J) :
    minor (fun x y => s x * M x y * t y) i k j l =
      (s i * s k * t j * t l) * minor M i k j l := by
  unfold minor
  ring

end Ring

section Field

variable [Field R]

theorem reconstruct_at_pivot (M : I → J → R) {p : I} {q : J}
    (pivot : M p q ≠ 0) (cross : ∀ i k j l, minor M i k j l = 0) :
    M = fun i j => M i q * (M p j / M p q) := by
  funext i j
  rw [← mul_div_assoc]
  exact (eq_div_iff pivot).mpr (sub_eq_zero.mp (cross i p j q))

theorem exists_outer_iff_minors (M : I → J → R) :
    (∃ (a : I → R) (b : J → R), M = fun i j => a i * b j) ↔
      ∀ i k j l, minor M i k j l = 0 := by
  classical
  constructor
  · rintro ⟨a, b, rfl⟩ i k j l
    exact outer_minor a b i k j l
  · intro cross
    by_cases pivot : ∃ p q, M p q ≠ 0
    · obtain ⟨p, q, hp⟩ := pivot
      exact ⟨fun i => M i q, fun j => M p j / M p q, reconstruct_at_pivot M hp cross⟩
    · refine ⟨fun _ => 0, fun _ => 0, ?_⟩
      funext i j
      have hz : M i j = 0 := by
        by_contra hn
        exact pivot ⟨i, j, hn⟩
      simpa only [zero_mul] using hz

theorem sum_outer_minor_ne_zero_iff (a c : I → R) (b d : J → R)
    (i k : I) (j l : J) :
    minor (fun x y => a x * b y + c x * d y) i k j l ≠ 0 ↔
      (a i * c k - a k * c i ≠ 0 ∧ b j * d l - b l * d j ≠ 0) := by
  rw [sum_outer_minor, mul_ne_zero_iff]

theorem sum_outer_not_single_iff (a c : I → R) (b d : J → R) :
    (¬∃ (u : I → R) (v : J → R),
        (fun i j => a i * b j + c i * d j) = fun i j => u i * v j) ↔
      (∃ i k, a i * c k - a k * c i ≠ 0) ∧
      (∃ j l, b j * d l - b l * d j ≠ 0) := by
  classical
  let M := fun i j => a i * b j + c i * d j
  change (¬ ∃ (u : I → R) (v : J → R), M = fun i j => u i * v j) ↔ _
  constructor
  · intro notOuter
    have h : ∃ i k j l, minor M i k j l ≠ 0 := by
      by_contra hm
      apply notOuter
      apply (exists_outer_iff_minors M).mpr
      intro i k j l
      by_contra hne
      exact hm ⟨i, k, j, l, hne⟩
    obtain ⟨i, k, j, l, hm⟩ := h
    obtain ⟨hx, hy⟩ := (sum_outer_minor_ne_zero_iff a c b d i k j l).mp hm
    exact ⟨⟨i, k, hx⟩, ⟨j, l, hy⟩⟩
  · rintro ⟨⟨i, k, hx⟩, ⟨j, l, hy⟩⟩ outer
    exact (sum_outer_minor_ne_zero_iff a c b d i k j l).mpr ⟨hx, hy⟩
      ((exists_outer_iff_minors M).mp outer i k j l)

theorem rescale_minor_ne_zero_iff (M : I → J → R) (s : I → R) (t : J → R)
    (hs : ∀ i, s i ≠ 0) (ht : ∀ j, t j ≠ 0) (i k : I) (j l : J) :
    minor (fun x y => s x * M x y * t y) i k j l ≠ 0 ↔ minor M i k j l ≠ 0 := by
  rw [rescale_minor]
  simp [hs, ht]

/-- A merged joint mass consists of both inherited residuals and the
between-path term, with the latter scaled by the two path masses. -/
theorem merge_residual (m n u v p q x y : R) (hsum : m + n ≠ 0) :
    (x + y) - (m * u + n * p) * (m * v + n * q) / (m + n) =
      (x - m * u * v) + (y - n * p * q) + (m * n / (m + n)) * (u - p) * (v - q) := by
  field_simp [hsum]
  ring

/-- Independent input paths produce a nonzero merged residual exactly when
their two conditional marginals both differ. -/
theorem merge_independent_residual_ne_zero_iff (m n u v p q x y : R)
    (hm : m ≠ 0) (hn : n ≠ 0) (hsum : m + n ≠ 0)
    (hx : x - m * u * v = 0) (hy : y - n * p * q = 0) :
    (x + y) - (m * u + n * p) * (m * v + n * q) / (m + n) ≠ 0 ↔
      u ≠ p ∧ v ≠ q := by
  rw [merge_residual m n u v p q x y hsum]
  simp only [hx, hy, zero_add]
  have hmass : m * n / (m + n) ≠ 0 := div_ne_zero (mul_ne_zero hm hn) hsum
  constructor
  · intro h
    obtain ⟨hu, hv⟩ := mul_ne_zero_iff.mp h
    exact ⟨sub_ne_zero.mp (mul_ne_zero_iff.mp hu).2, sub_ne_zero.mp hv⟩
  · rintro ⟨hu, hv⟩
    exact mul_ne_zero (mul_ne_zero hmass (sub_ne_zero.mpr hu)) (sub_ne_zero.mpr hv)

end Field

section Continuation

variable [CommRing R]

/-- The previous proportionality defect is transported together with the
defect in the new inputs. -/
theorem continued_ratio_residual (h k x y p q : R) :
    (1 - h) * y + h * q - k * ((1 - h) * x + h * p) =
      (1 - h) * (y - k * x) + h * (q - k * p) := by
  ring

/-- The initial rows are proportional, and the inputs are two scaled copies
of the same row. The coefficients a and b can be inverse masses. -/
theorem shared_input_continuation_minor (h k a b xi xj si sj : R) :
    ((1 - h) * xi + h * (a * si)) * ((1 - h) * (k * xj) + h * (b * sj)) -
      ((1 - h) * xj + h * (a * sj)) * ((1 - h) * (k * xi) + h * (b * si)) =
      h * (1 - h) * (b - k * a) * (xi * sj - xj * si) := by
  ring

theorem shared_input_continuation_minor_ne_zero_iff [NoZeroDivisors R]
    (h k a b xi xj si sj : R) :
    ((1 - h) * xi + h * (a * si)) * ((1 - h) * (k * xj) + h * (b * sj)) -
      ((1 - h) * xj + h * (a * sj)) * ((1 - h) * (k * xi) + h * (b * si)) ≠ 0 ↔
      h ≠ 0 ∧ h ≠ 1 ∧ b ≠ k * a ∧ xi * sj ≠ xj * si := by
  rw [shared_input_continuation_minor]
  simp only [mul_ne_zero_iff, sub_ne_zero]
  constructor
  · rintro ⟨⟨⟨hh, h1⟩, hgain⟩, hcross⟩
    exact ⟨hh, Ne.symm h1, hgain, hcross⟩
  · rintro ⟨hh, h1, hgain, hcross⟩
    exact ⟨⟨⟨hh, Ne.symm h1⟩, hgain⟩, hcross⟩

end Continuation

end CGB.OrganizationCross

#print axioms CGB.OrganizationCross.outer_minor
#print axioms CGB.OrganizationCross.sum_outer_minor
#print axioms CGB.OrganizationCross.rescale_minor
#print axioms CGB.OrganizationCross.reconstruct_at_pivot
#print axioms CGB.OrganizationCross.exists_outer_iff_minors
#print axioms CGB.OrganizationCross.sum_outer_minor_ne_zero_iff
#print axioms CGB.OrganizationCross.sum_outer_not_single_iff
#print axioms CGB.OrganizationCross.rescale_minor_ne_zero_iff
#print axioms CGB.OrganizationCross.merge_residual
#print axioms CGB.OrganizationCross.merge_independent_residual_ne_zero_iff
#print axioms CGB.OrganizationCross.continued_ratio_residual
#print axioms CGB.OrganizationCross.shared_input_continuation_minor
#print axioms CGB.OrganizationCross.shared_input_continuation_minor_ne_zero_iff
