import Mathlib.Algebra.Module.Submodule.Ker
import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-! A delayed use of a linear readout, with a fixed realised history.
The observation at the issue boundary can eliminate the state from the
backwards recursion. All scalar laws are in exact arithmetic. -/
namespace CGB.UseTime

variable {K V : Type*} [Field K] [AddCommGroup V] [Module K V]

/-- When can one scalar read answer another for all possible states?
The decoder need not be linear. Zero reads are included. -/
theorem one_read_iff (f g : V →ₗ[K] K) :
    (∃ h : K → K, ∀ x, g x = h (f x)) ↔ ∃ c : K, ∀ x, g x = c * f x := by
  constructor
  · rintro ⟨h, hh⟩
    have hzero : h 0 = 0 := by simpa using (hh 0).symm
    have ker : ∀ x, f x = 0 → g x = 0 := by
      intro x hx
      rw [hh, hx, hzero]
    by_cases hz : ∀ x, f x = 0
    · exact ⟨0, fun x => by rw [ker x (hz x), zero_mul]⟩
    push Not at hz
    obtain ⟨v, hv⟩ := hz
    refine ⟨g v / f v, fun x => ?_⟩
    have e := ker (x - (f x / f v) • v) (by
      rw [map_sub, map_smul, smul_eq_mul, div_mul_cancel₀ _ hv, sub_self])
    rw [map_sub, map_smul, smul_eq_mul] at e
    rw [sub_eq_zero.mp e]
    ring
  · rintro ⟨c, hc⟩
    exact ⟨fun z => c * z, hc⟩

/-- Preservation of a read under a known affine write is the same
requirement as scalar transport, even for arbitrary nonlinear decoders. -/
theorem receipt_iff (f g : V →ₗ[K] K) (b db : K) :
    (∃ h : K → K, ∀ x, g x + db = h (f x + b)) ↔ ∃ c : K, ∀ x, g x = c * f x := by
  rw [← one_read_iff]
  constructor
  · rintro ⟨h, e⟩
    exact ⟨fun z => h (z + b) - db, fun x => by simp [← e x]⟩
  · rintro ⟨h, e⟩
    exact ⟨fun z => h (z - b) + db, fun x => by simp [e]⟩

/-- The contraction of a single receipt with its prefix obeys an affine
two-coordinate law. b is the actual write seen by the *transported* read. -/
structure Part (F : Type*) where
  b : F
  db : F
  rate : F

def advance (w : Part K) (x : K × K) : K × K :=
  (x.1 + w.b, x.2 + w.rate * x.1 + w.db)

def retreat (w : Part K) (x : K × K) : K × K :=
  (x.1 - w.b, x.2 + w.rate * (x.1 - w.b) + w.db)

/-- An ordered macro can be read in either direction. -/
def cat (a b : Part K) : Part K :=
  ⟨a.b + b.b, a.db + b.rate * a.b + b.db, a.rate + b.rate⟩

theorem forward_cat (a b : Part K) (x : K × K) :
    advance (cat a b) x = advance b (advance a x) := by
  apply Prod.ext <;> simp [advance, cat] <;> ring

theorem backward_cat (a b : Part K) (x : K × K) :
    retreat (cat a b) x = retreat a (retreat b x) := by
  apply Prod.ext <;> simp [retreat, cat] <;> ring

theorem prefix_credit (s j u : K) (ws : List (Part K)) :
    let y := ws.foldl (fun x w => advance w x) (s, j)
    ws.foldr retreat (y.1, u) = (s, u + y.2 - j) := by
  induction ws generalizing s j with
  | nil => simp
  | cons w ws ih =>
    dsimp only [List.foldl_cons, List.foldr_cons]
    rw [show advance w (s, j) = (s + w.b, j + w.rate * s + w.db) from rfl,
      ih (s + w.b) (j + w.rate * s + w.db)]
    apply Prod.ext <;> simp [retreat]
    ring

/-- Effect of a residual linear correction on an unresolved prefix. -/
theorem residual_update (oldJ s actualJ db rate : K)
    (h : actualJ = oldJ + rate * s + db) (approx : K) :
    actualJ - (approx * s + db) = oldJ + (rate - approx) * s := by
  rw [h]
  ring

section Stop
variable {F : Type*} [Field F] [LinearOrder F] [IsStrictOrderedRing F]

/-- A single contraction and injection. y is the norm after the key
projection but before scaling by the forget gate, x the key component. -/
theorem energy_step (b w M r y x : F) (hb : 0 ≤ b) (hu : b < 2)
    (hr : r^2 ≤ M) :
    (r*y+b*w*x)^2 ≤ (M + b/(2-b)*w^2) * (y^2+b*(2-b)*x^2) := by
  have ht : 0 < 2-b := by linarith
  have hn := mul_nonneg (sub_nonneg.mpr hr)
    (add_nonneg (sq_nonneg y) (mul_nonneg (mul_nonneg hb ht.le) (sq_nonneg x)))
  have hp := mul_nonneg (div_nonneg hb ht.le) (sq_nonneg ((2-b)*r*x-w*y))
  have eq : (M + b/(2-b)*w^2) * (y^2+b*(2-b)*x^2) - (r*y+b*w*x)^2 =
      (M-r^2)*(y^2+b*(2-b)*x^2) + b/(2-b)*((2-b)*r*x-w*y)^2 := by
    field_simp
    ring
  rw [← sub_nonneg, eq]
  exact add_nonneg hn hp

/-- The entire family of residual budgets closes in three coefficients. -/
theorem moment_step (a c l m e v u w : K) :
    a^2*(w - 2*(c-l)*u + (c-l)^2*v) + e*(m-c)^2 =
    a^2*(w + 2*l*u + l^2*v) + e*m^2 -
    2*c*(a^2*(u+l*v) + e*m) + c^2*(a^2*v+e) := by ring

theorem best_center (v u w c : F) (hv : 0 < v) :
    w - 2*(u/v)*u + (u/v)^2*v ≤ w - 2*c*u + c^2*v := by
  have he : (w - 2*c*u + c^2*v) - (w - 2*(u/v)*u + (u/v)^2*v) =
      v * (c-u/v)^2 := by field_simp; ring
  rw [← sub_nonneg, he]
  exact mul_nonneg hv.le (sq_nonneg _)

/-- With a certified interval one can decide whether the full scalar
is outside [-t,t] even if its value has not been recovered. -/
theorem certify_large {g u r t : F} (lo : -r ≤ g - u) (hi : g - u ≤ r)
    (h : t + r ≤ u ∨ u ≤ -t - r) : t ≤ g ∨ g ≤ -t := by
  rcases h with h | h
  · left; linarith
  · right; linarith

theorem certify_small {g u r t : F} (lo : -r ≤ g - u) (hi : g - u ≤ r)
    (l : -t + r < u) (h : u < t - r) : -t < g ∧ g < t := by
  constructor <;> linarith

omit [IsStrictOrderedRing F] in
/-- The decision may be exact before all the scores are exact. -/
theorem winner {I : Type*} (score approx radius : I → F) (i : I)
    (lo : ∀ j, approx j - radius j ≤ score j)
    (hi : ∀ j, score j ≤ approx j + radius j)
    (sep : ∀ j, j ≠ i → approx i + radius i < approx j - radius j) :
    ∀ j, j ≠ i → score i < score j := by
  intro j hj
  exact lt_of_le_of_lt (hi i) (lt_of_lt_of_le (sep j hj) (lo j))

end Stop

/-- With unchanged writes and a scalar transport ratio, all edits use
the same projected historical writes, even for noncommuting original maps.
The sequence goes from the oldest write to the most recent. -/
def change (v : K × K) (m : K) := v.1*m + v.2
def suffix (v : K × K) (p : K × K) := (p.1*v.1, p.2+p.1*v.2)

theorem family (ws : List (K × K)) (m : K) :
    let p := ws.foldr suffix (1, 0)
    ws.foldl (fun s w => change w s) m = p.1*m + p.2 := by
  induction ws generalizing m with
  | nil => simp
  | cons v ws ih =>
    simp only [List.foldl_cons, List.foldr_cons, suffix]
    rw [ih]
    unfold change
    ring

/-- Proportionality of a gated linear part after a finite logit shift,
where x is the exponential of the shift. No matrix inversion is needed. -/
theorem finite_gate (a x entry : K) :
    a*x/(1-a+a*x) * entry = x/(1-a+a*x) * (a*entry) := by ring

theorem missing_cross_term (a b c d : K) :
    (a+c)*(b+d) - (a*b+c*b+a*d) = c*d := by ring
end CGB.UseTime

#print axioms CGB.UseTime.one_read_iff
#print axioms CGB.UseTime.receipt_iff
#print axioms CGB.UseTime.residual_update
#print axioms CGB.UseTime.prefix_credit
#print axioms CGB.UseTime.forward_cat
#print axioms CGB.UseTime.backward_cat
#print axioms CGB.UseTime.certify_large
#print axioms CGB.UseTime.certify_small
#print axioms CGB.UseTime.energy_step
#print axioms CGB.UseTime.moment_step
#print axioms CGB.UseTime.best_center
#print axioms CGB.UseTime.winner
#print axioms CGB.UseTime.family
#print axioms CGB.UseTime.finite_gate
#print axioms CGB.UseTime.missing_cross_term
