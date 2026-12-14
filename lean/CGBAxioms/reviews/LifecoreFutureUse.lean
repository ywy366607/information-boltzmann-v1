import reviews.LifecorePaidProgram
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Basic.Real.Basic

/-! A continuation fixes the target positions and the order of disclosure.
    Costs of unfinished branches have already been pulled to the public cut.
    A score coordinate is shared by every effect that uses that exposure. -/
namespace MengLi.FutureUse

variable {I : Type*} [Fintype I]

/-- The shared unknown enters as a difference of coefficients. This bound
is exact for a box. For a correlated subset it is sufficient. -/
theorem box (d : I → ℝ) (b : ℝ) :
    (∀ x : I → ℝ, (∀ i, |x i| ≤ 1) → b + ∑ i, d i * x i ≤ 0) ↔
      b + ∑ i, |d i| ≤ 0 := by
  constructor
  · intro h
    let x := fun i => if 0 ≤ d i then (1 : ℝ) else -1
    have hx : ∀ i, |x i| ≤ 1 := by
      intro i
      dsimp [x]
      split <;> simp
    have hd : ∀ i, d i * x i = |d i| := by
      intro i
      dsimp [x]
      split
      · rename_i hi
        simp [abs_of_nonneg hi]
      · rename_i hi
        simp [abs_of_neg (lt_of_not_ge hi)]
    simpa only [hd] using h x hx
  · intro h x hx
    refine le_trans (add_le_add_right (Finset.sum_le_sum ?_) _) h
    intro i _
    calc
      d i * x i ≤ |d i * x i| := le_abs_self _
      _ = |d i| * |x i| := abs_mul _ _
      _ ≤ |d i| := mul_le_of_le_one_right (abs_nonneg _) (hx i)

/-- Reuse PaidProgram's notion of optimality. A dominating public action
admits no positive value of further inspection for *this* menu and use. -/
theorem public_stop {A : Type*} (q : (I → ℝ) → A → ℝ) (a : A)
    (b : A → ℝ) (d : A → I → ℝ)
    (diff : ∀ x c, q x c - q x a = b c + ∑ i, d c i * x i) :
    (∀ x : I → ℝ, (∀ i, |x i| ≤ 1) → x ∈ PaidProgram.accepts q a) ↔
    ∀ c, b c + ∑ i, |d c i| ≤ 0 := by
  have best (x : I → ℝ) : x ∈ PaidProgram.accepts q a ↔ ∀ c, q x c ≤ q x a :=
    (PaidProgram.union_test q a x).trans (ActionDomains.local_exact q a x)
  constructor
  · intro h c
    refine (box (d c) (b c)).mp ?_
    intro x hx
    rw [← diff]
    exact sub_nonpos.mpr ((best x).mp (h x hx) c)
  · intro h x hx
    refine (best x).mpr ?_
    intro c
    apply sub_nonpos.mp
    rw [diff]
    exact (box (d c) (b c)).mpr (h c) x hx

/-- Accumulate before clipping. Splitting the same ordered trace cannot
give two claims on its credit. -/
theorem split_exposure (xs ys : List ℝ) :
    max (-1) (min 1 (xs ++ ys).sum) = max (-1) (min 1 (xs.sum + ys.sum)) := by
  rw [List.sum_append]

/-- Matching all pairwise margins on one funded menu is equivalent to a
common shift. This implies the same choice, including ties. -/
theorem equal_margins_iff {A : Type*} (f g : A → ℝ) (ref : A) :
    (∀ p q, f p - f q = g p - g q) ↔
      ∀ p, f p - g p = f ref - g ref := by
  constructor
  · intro h p
    linarith [h p ref]
  · intro h p q
    linarith [h p, h q]

/-- Use the action selected without a record. The regret on the complete
menu is at most the oscillation of the omitted effect, even when all other
contributions are shared and arbitrary. -/
theorem omit_regret {A : Type*} (base effect : A → ℝ) (a : A)
    (wins : ∀ b, base b ≤ base a) (lo hi : ℝ)
    (bounded : ∀ b, lo ≤ effect b ∧ effect b ≤ hi) (b : A) :
    base b + effect b - (base a + effect a) ≤ hi - lo := by
  linarith [wins b, (bounded b).2, (bounded a).1]

/-- With uniform opportunity price and an unchanged feasible menu, an
optimistic bound below rent rules out paying for the single next use. -/
theorem one_use_rent (mass gain radius rent recover : ℝ)
    (hm : 0 ≤ mass) (hg : gain ≤ radius)
    (h : mass * (radius - recover) ≤ rent) :
    mass * (gain - recover) - rent ≤ 0 :=
  sub_nonpos.mpr ((mul_le_mul_of_nonneg_left (show gain - recover ≤ radius - recover by linarith) hm).trans h)

/-- A lost acknowledgement is immaterial once the lease and wallet commit
together. A partial payment leaves the rest collectible. -/
theorem due_after (burn paid available : ℕ) (h : paid ≤ burn) :
    let debit := min available (burn - paid)
    paid + debit ≤ burn ∧ burn - (paid + debit) = burn - paid - available ∧
    (burn - (paid + debit) = 0 ↔ burn - paid ≤ available) := by
  dsimp
  omega

/-! Paid formation. The common benefit is quoted in wallet units.
    Both materialisations can answer the same single future use. A skip
    retains priority on a tie, and regeneration precedes eager evaluation. -/

inductive Form where
  | skip | later | now
  deriving DecidableEq

noncomputable def decideForm (x late early : ℝ) : Form :=
  if x ≤ min late early then .skip
  else if late ≤ early then .later else .now

def formValue (x late early : ℝ) : Form → ℝ
  | .skip => 0
  | .later => x - late
  | .now => x - early

theorem formed_best (x late early : ℝ) (o : Form) :
    formValue x late early o ≤ formValue x late early (decideForm x late early) := by
  unfold decideForm
  split
  · rename_i h
    obtain ⟨hl, he⟩ := le_min_iff.mp h
    cases o <;> simp only [formValue] <;> linarith
  · rename_i h
    split
    · rename_i hl
      rw [min_eq_left hl] at h
      cases o <;> simp only [formValue] <;> linarith
    · rename_i he
      rw [min_eq_right (le_of_not_ge he)] at h
      cases o <;> simp only [formValue] <;> linarith

/-- The active numerical posterior may change. A previously obtained
form needs only the relevant end of today's new interval. -/
theorem form_region (lo x hi late early : ℝ) (hl : lo ≤ x) (hu : x ≤ hi) :
    (decideForm hi late early = .skip → decideForm x late early = .skip) ∧
    (decideForm lo late early ≠ .skip → decideForm x late early = decideForm lo late early) := by
  constructor
  · intro h
    by_cases h' : hi ≤ min late early
    · unfold decideForm
      rw [ite_eq_left (hu.trans h')]
    · unfold decideForm at h
      rw [ite_eq_right h'] at h
      split at h <;> contradiction
  · intro h
    have h' : ¬ lo ≤ min late early := by
      intro e
      apply h
      unfold decideForm
      rw [ite_eq_left e]
    have hx : ¬ x ≤ min late early := fun e => h' (hl.trans e)
    unfold decideForm
    rw [ite_eq_right hx, ite_eq_right h']

/-- Let L be expected occupied clocks until first reuse or regime change,
with match probability p each clock. The advantage of computing immediately
has the sign of avoided comparison versus compute lost at expiry. -/
theorem first_return_difference (p hazard L work cmp : ℝ)
    (life : L = 1 + (1-p)*(1-hazard)*L) :
    p*L*(work+cmp) - work = L*(p*cmp-(1-p)*hazard*work) := by
  have z := congrArg (fun y : ℝ => y*work) life
  linarith

/-! Common coverage witness: eliminate repeated enumeration across an entire
    family of posteriors, targets, and empirical scores by factoring through
    the underlying mark-branch inclusion mask on each public source. -/

/-- A single action in `S` dominates the non-negative weighted coverage sum
for *every* non-negative weight vector `w` (across all posteriors and box
weights) if and only if its elementary mark-branch mask covers every mark
covered by any action in `S`. -/
theorem dominating_witness_iff {A M : Type*} [Fintype M]
    (S : Finset A) (succ : A → M → Bool) {p : A} (_hp : p ∈ S) :
    (∀ w : M → ℝ, (∀ m, 0 ≤ w m) →
      ∀ a ∈ S, (∑ m : M, if succ a m then w m else 0) ≤
               (∑ m : M, if succ p m then w m else 0)) ↔
    (∀ a ∈ S, ∀ m : M, succ a m = true → succ p m = true) := by
  classical
  constructor
  · intro h a ha m ham
    by_contra hpm
    have hfalse : succ p m = false := Bool.eq_false_iff.mpr hpm
    let w : M → ℝ := fun k => if k = m then 1 else 0
    have hw : ∀ k, 0 ≤ w k := fun k => by
      dsimp [w]
      split <;> norm_num
    have hle := h w hw a ha
    have hleft : (∑ k : M, if succ a k then w k else 0) = 1 := by
      have h1 : (∑ k : M, if succ a k then w k else 0) = ∑ k : M, if k = m then (1 : ℝ) else 0 := by
        refine Finset.sum_congr rfl ?_
        intro k _
        by_cases hk : k = m
        · subst hk; simp [w, ham]
        · dsimp [w]; simp [hk]
      rw [h1, Finset.sum_eq_single m]
      · simp
      · intro k _ hk; simp [hk]
      · intro hm; exact absurd (Finset.mem_univ m) hm
    have hright : (∑ k : M, if succ p k then w k else 0) = 0 := by
      refine Finset.sum_eq_zero ?_
      intro k _
      by_cases hk : k = m
      · subst hk; simp [hfalse]
      · dsimp [w]; simp [hk]
    linarith
  · intro h w hw a ha
    refine Finset.sum_le_sum ?_
    intro m _
    cases ham : succ a m
    · cases hpm : succ p m <;> simp [hw m]
    · have hpm : succ p m = true := h a ha m ham
      simp [hpm]

/-- Soundness of the affordable tier interval `[need p, ceiling)`: whenever
`p` is in `menu`, its need is within `slack`, and `slack` stays strictly
below every non-covered alternative `q` in the full menu, `p` belongs to
and mask-covers all affordable actions at the current budget without
re-scanning the menu. -/
theorem tier_validity_sound {A M : Type*}
    (menu : List A) (succ : A → M → Bool) (need : A → ℕ) (p : A) (slack : ℕ)
    (hp_mem : p ∈ menu) (hp_need : need p ≤ slack)
    (hp_ceil : ∀ q ∈ menu, (¬ ∀ m : M, succ q m = true → succ p m = true) → slack < need q) :
    p ∈ menu.filter (fun q => decide (need q ≤ slack)) ∧
    ∀ a ∈ menu.filter (fun q => decide (need q ≤ slack)),
      (∀ m : M, succ a m = true → succ p m = true) := by
  constructor
  · exact List.mem_filter.mpr ⟨hp_mem, decide_eq_true hp_need⟩
  · intro a ha
    have ha' := List.mem_filter.mp ha
    have ha_mem : a ∈ menu := ha'.1
    have ha_need : need a ≤ slack := of_decide_eq_true ha'.2
    by_contra hnot
    exact absurd ha_need (Nat.not_le_of_gt (hp_ceil a ha_mem hnot))

/-- Explicit two-action two-mark counterexample: when two affordable actions
each cover a disjoint mark, no union dominator exists inside the family, and
any single-action proxy strictly under-approximates the union maximum. -/
theorem phantom_union_strict_gap :
    let succ : Fin 2 → Fin 2 → Bool := fun a m => a == m
    (¬ ∃ p : Fin 2, ∀ a : Fin 2, ∀ m : Fin 2, succ a m = true → succ p m = true) ∧
    (∀ p : Fin 2,
      (∑ m : Fin 2, if succ p m then (1 : ℝ) else 0) <
      (∑ m : Fin 2, if (∃ a : Fin 2, succ a m = true) then (1 : ℝ) else 0)) := by
  dsimp only
  constructor
  · rintro ⟨p, hp⟩
    by_cases hp0 : p = 0
    · subst hp0
      have h1 := hp 1 1 (by decide)
      revert h1; decide
    · have hp1 : p = 1 := by omega
      subst hp1
      have h0 := hp 0 0 (by decide)
      revert h0; decide
  · intro p
    have huniv : (Finset.univ : Finset (Fin 2)) = {0, 1} := by decide
    have hex0 : ∃ a : Fin 2, (a == 0) = true := ⟨0, by decide⟩
    have hex1 : ∃ a : Fin 2, (a == 1) = true := ⟨1, by decide⟩
    rw [huniv, Finset.sum_insert (by decide), Finset.sum_singleton,
        Finset.sum_insert (by decide), Finset.sum_singleton]
    simp only [hex0, hex1, ↓reduceIte]
    by_cases hp0 : p = 0
    · subst hp0; norm_num
    · have hp1 : p = 1 := by omega
      subst hp1; norm_num

/-- Meta-formation amortization gate: compiling & maintaining a rule yields
strict net savings iff expected regime-lifetime savings exceed compile plus
lifetime rent; if expected step saving fails to cover rent alone, compiling
is strictly non-profitable. -/
theorem meta_rule_amortization (L p save rent build : ℝ) :
    (0 < L * (p * save - rent) - build ↔ build + L * rent < L * p * save) ∧
    (p * save ≤ rent → 0 ≤ L → 0 ≤ build → L * (p * save - rent) - build ≤ 0) := by
  constructor
  · constructor <;> intro h <;> linarith
  · intro h1 h2 h3
    have hle : p * save - rent ≤ 0 := sub_nonpos.mpr h1
    have hmul : L * (p * save - rent) ≤ 0 := mul_nonpos_of_nonneg_of_nonpos h2 hle
    linarith

end MengLi.FutureUse
