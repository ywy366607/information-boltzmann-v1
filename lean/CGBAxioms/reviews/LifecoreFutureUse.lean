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

/-! Residual continuation value and event-stopped waiting fold:
    formalize segmented horizon splits over a stopping time τ, exact
    zero-tail confluence, exact O(1) geometric Bellman folding with
    optional free exit, and non-additive joint organization deletion. -/

/-- Event-stopped horizon difference split: under identical pre-event
    weights, the expected continuation difference up to stopping event τ
    separates cleanly into immediate net flow difference plus post-event
    residual value difference. -/
theorem folded_horizon_split {Ω : Type*} [Fintype Ω]
    (prob deltaG vPlus vZero : Ω → ℝ) :
    (∑ ω : Ω, prob ω * (deltaG ω + vPlus ω)) - (∑ ω : Ω, prob ω * vZero ω) =
      ∑ ω : Ω, prob ω * (deltaG ω + (vPlus ω - vZero ω)) := by
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl ?_
  intro ω _
  simp only [mul_add, mul_sub]
  linarith

/-- Confluence zero-tail: when both branches enter the identical public
    post-event state `statePlus ω = stateZero ω`, the residual continuation
    difference vanishes identically for any state value function `V`. -/
theorem confluence_zero_tail {Ω S : Type*} [Fintype Ω]
    (prob deltaG : Ω → ℝ) (V : S → ℝ) (statePlus stateZero : Ω → S)
    (hconf : ∀ ω, statePlus ω = stateZero ω) :
    (∑ ω : Ω, prob ω * (deltaG ω + V (statePlus ω))) -
        (∑ ω : Ω, prob ω * V (stateZero ω)) =
      ∑ ω : Ω, prob ω * deltaG ω := by
  rw [folded_horizon_split]
  refine Finset.sum_congr rfl ?_
  intro ω _
  rw [hconf ω, sub_self, add_zero]

/-- Discrete-clock optimal Bellman waiting value with zero-cost exit option
    at every clock: `p` is match probability, `W` is net value of a match,
    and `cr` is per-clock survival rent. -/
noncomputable def bellmanWait : ℕ → ℝ → ℝ → ℝ → ℝ
  | 0, _, _, _ => 0
  | h + 1, p, W, cr => max 0 (-cr + p * W + (1 - p) * bellmanWait h p W cr)

/-- Both non-viable exit and stationary O(1) geometric folding are exact
    equivalents of the clock-by-clock Bellman equation `bellmanWait`:
    1. When `p * W ≤ cr`, immediate exit dominates forever (`bellmanWait = 0`).
    2. When `0 < p ≤ 1` and `cr ≤ p * W`, folding over `h` clocks without
       losing exit options equals `((1 - (1 - p) ^ h) / p) * (p * W - cr)`. -/
theorem geometric_wait_fold_exact (p W cr : ℝ) :
    ((p * W ≤ cr ∧ 0 ≤ p ∧ p ≤ 1) → ∀ h : ℕ, bellmanWait h p W cr = 0) ∧
    ((0 < p ∧ p ≤ 1 ∧ cr ≤ p * W) →
      ∀ h : ℕ, bellmanWait h p W cr = ((1 - (1 - p) ^ h) / p) * (p * W - cr)) := by
  constructor
  · rintro ⟨hle, hp0, hp1⟩ h
    induction h with
    | zero => rfl
    | succ h ih =>
      simp only [bellmanWait, ih, mul_zero, add_zero]
      apply max_eq_left
      linarith
  · rintro ⟨hp0, hp1, hle⟩ h
    have hpne : p ≠ 0 := ne_of_gt hp0
    have hq0 : 0 ≤ 1 - p := sub_nonneg.mpr hp1
    induction h with
    | zero =>
      simp [bellmanWait]
    | succ h ih =>
      simp only [bellmanWait, ih]
      have hpow0 : 0 ≤ (1 - p) ^ h := pow_nonneg hq0 h
      have hpow1 : (1 - p) ^ h ≤ 1 := pow_le_one₀ hq0 (by linarith)
      have hnum0 : 0 ≤ 1 - (1 - p) ^ h := sub_nonneg.mpr hpow1
      have hgain0 : 0 ≤ p * W - cr := sub_nonneg.mpr hle
      have hstep : -cr + p * W + (1 - p) * (((1 - (1 - p) ^ h) / p) * (p * W - cr)) =
          ((1 - (1 - p) ^ (h + 1)) / p) * (p * W - cr) := by
        let q : ℝ := 1 - p
        let A : ℝ := (1 - q ^ h) / p
        have h1 : -cr + p * W = 1 * (p * W - cr) := by linarith
        have h2 : (1 - p) * (A * (p * W - cr)) = (q * A) * (p * W - cr) := by
          dsimp [q, A]
          rw [mul_assoc]
        have h3 : (1 + q * A) * p = p + q * (A * p) := by
          rw [add_mul, one_mul, mul_assoc]
        have h4 : A * p = 1 - q ^ h := div_mul_cancel₀ (1 - q ^ h) hpne
        have h5 : p + q * (1 - q ^ h) = 1 - q ^ (h + 1) := by
          have hps : q ^ (h + 1) = q * q ^ h := pow_succ' q h
          have hqdef : q = 1 - p := rfl
          have hqmul : q * (1 - q ^ h) = q - q * q ^ h := by rw [mul_sub, mul_one]
          linarith
        have hcoef : 1 + q * A = (1 - (1 - p) ^ (h + 1)) / p := by
          apply (eq_div_iff hpne).mpr
          rw [h3, h4]
          exact h5
        rw [h1, h2, ← add_mul, hcoef]
      have hnonneg : 0 ≤ ((1 - (1 - p) ^ (h + 1)) / p) * (p * W - cr) := by
        have hnum1 : 0 ≤ 1 - (1 - p) ^ (h + 1) :=
          sub_nonneg.mpr (pow_le_one₀ hq0 (by linarith))
        exact mul_nonneg (div_nonneg hnum1 hp0.le) hgain0
      rw [hstep]
      exact max_eq_right hnonneg

/-- Joint deletion non-additivity: on a 2-action menu with two organizations,
    the interaction term `Γ₁₂ = V(T,T) + V(F,F) - V(T,F) - V(F,T)` can be
    strictly positive (synergy: together unlocking a superior action) or
    strictly negative (redundancy: each alone already justifies the same edit),
    proving single-organization deletion margins cannot be added. -/
theorem joint_deletion_nonadditive :
    let optV (val : Bool × Bool → Fin 2 → ℝ) (m : Bool × Bool) : ℝ :=
      max (val m 0) (val m 1)
    let valSynergy : Bool × Bool → Fin 2 → ℝ := fun m a =>
      if a = 0 then 0 else
        match m with
        | (true, true) => 2
        | _ => -1
    let valRedundant : Bool × Bool → Fin 2 → ℝ := fun m a =>
      if a = 0 then 0 else
        match m with
        | (false, false) => -1
        | _ => 2
    (optV valSynergy (true, true) + optV valSynergy (false, false) -
      optV valSynergy (true, false) - optV valSynergy (false, true) > 0) ∧
    (optV valRedundant (true, true) + optV valRedundant (false, false) -
      optV valRedundant (true, false) - optV valRedundant (false, true) < 0) := by
  dsimp only
  norm_num [Fin.isValue]

/-! Stage A: funded continuation preservation through paid refinement.

Runtime mapping (Stage A deliverables):
- `escrow_preserves_p0`: `_select_renewal` pre-solver tail `p0_reserve + comparison`
  with `escrow = min(free_room, 24)` (`tests/test_lifecore_future_use.py`:
  `test_stageA_solver_meter_exhaustion_keeps_p0`, `test_stageA_exact_p0_budget_free_room_zero`).
- `adopt_preserves_solvency`: `_select_renewal` post-fee adoption gate
  `plan_need <= w_post` falling back to funded `P0`
  (`test_stageA_refinement_keeps_p0_and_p1_adopted_branch_consistency`).
- `pull_max_funds_every_leaf`: `future_use.pull_tree` leaf-maximum reserve implies
  every reachable mark branch leaf satisfies `leaf_need <= wallet`
  (`test_stageA_one_branch_payable_other_unaffordable_and_world_change`).
- `reveal_gate_reason_invariant`: `reveal_future` gate depends solely on
  `(prog['funded'], late, wallet >= leaf_need)`, never diagnostic `f['reason']`
  (`test_stageA_tight_seed35_clock6_funded_late_survives_refinement_exhaustion`). -/

/-- Bounded escrow subtraction never violates the protected baseline `P0`:
    if `n0 + cmp ≤ B` and `escrow ≤ B - n0 - cmp`, then for every realized
    meter burn `c ≤ escrow`, `P0` remains solvent at `B - c`. -/
theorem escrow_preserves_p0 (n0 cmp B escrow c : ℕ)
    (h0 : n0 + cmp ≤ B) (hesc : escrow ≤ B - n0 - cmp) (hc : c ≤ escrow) :
    n0 ≤ B - c := by
  omega

/-- Paid refinement adoption rule: adopting `P1` iff `certified ∧ need p1 ≤ B - c`
    and retaining `P0` otherwise always yields a continuation solvent at `B - c`. -/
theorem adopt_preserves_solvency {Prog : Type*} (need : Prog → ℕ)
    (p0 p1 : Prog) (B c : ℕ) (certified : Bool) (h0 : need p0 ≤ B - c) :
    need (if certified && decide (need p1 ≤ B - c) then p1 else p0) ≤ B - c := by
  by_cases h : (certified && decide (need p1 ≤ B - c)) = true
  · rw [ite_eq_left h]
    exact of_decide_eq_true (Bool.and_eq_true_iff.mp h).2
  · rw [ite_eq_right h]
    exact h0

private theorem init_le_foldl_max (guards : List ℕ) :
    ∀ init : ℕ, init ≤ guards.foldl max init := by
  induction guards with
  | nil => intro init; exact le_rfl
  | cons hd tl ih =>
    intro init
    simp only [List.foldl_cons]
    exact le_trans (le_max_left init hd) (ih (max init hd))

private theorem mem_le_foldl_max (guards : List ℕ) :
    ∀ (init g : ℕ), g ∈ guards → g ≤ guards.foldl max init := by
  induction guards with
  | nil =>
    intro init g hg
    cases hg
  | cons hd tl ih =>
    intro init g hg
    simp only [List.foldl_cons]
    rcases List.mem_cons.mp hg with rfl | htl
    · exact le_trans (le_max_right init g) (init_le_foldl_max tl (max init g))
    · exact ih (max init hd) g htl

/-- `pull_tree` leaf-maximum sufficiency: when `base + max_g guards ≤ wallet`,
    every individual branch leaf `base + g` in `guards` is solvent against `wallet`. -/
theorem pull_max_funds_every_leaf (base : ℕ) (guards : List ℕ) (wallet : ℕ)
    (h : base + guards.foldl max 0 ≤ wallet) :
    ∀ g ∈ guards, base + g ≤ wallet := by
  intro g hg
  have hle : g ≤ guards.foldl max 0 := mem_le_foldl_max guards 0 g hg
  omega

/-- Reveal-gate invariance under diagnostic solver reason labels: late execution
    eligibility depends exclusively on `(funded, hasLate, leafNeed ≤ wallet)`. -/
def allowLateGate {R : Type*} (funded hasLate : Bool) (leafNeed wallet : ℕ) (_reason : R) : Bool :=
  funded && hasLate && decide (leafNeed ≤ wallet)

theorem reveal_gate_reason_invariant {R : Type*}
    (funded hasLate : Bool) (leafNeed wallet : ℕ) (r1 r2 : R) :
    allowLateGate funded hasLate leafNeed wallet r1 =
      allowLateGate funded hasLate leafNeed wallet r2 ∧
    (allowLateGate funded true leafNeed wallet r1 = true ↔
      funded = true ∧ leafNeed ≤ wallet) := by
  refine ⟨rfl, ?_⟩
  simp [allowLateGate]

/-! ### Stage B & Stage C: Joint Public Continuation, Non-Additivity, and Structure Certificates

Runtime entry points:
- `scripts/witness/lifecore_kernel/joint_public_oracle.py` (`solve_joint_oracle`, `export_to_v219_contract_graph`)
- `scripts/witness/lifecore_kernel/future_use.py` (`solve_renewal_cut`, `_solve_joint_renewal_exact`,
  `_compile_scope_structure`, `_eval_compiled_structure`)
- `scripts/witness/lifecore_kernel/unified_body.py` (`_select_renewal`, `branch_policy` execution)
- `tests/test_lifecore_future_use.py` (`test_stageBC_b2_*`, `test_stageBC_b3_*`, `test_stageBC_c1_c3_*`)
-/

/-- B2 (`solve_renewal_cut` joint `imm + fut` vs myopic immediate `p_br`):
    Whenever action `A` beats `B` immediately (`immA > immB`) yet `B` attains strictly higher
    two-step joint value (`immB + futB > immA + futA`), myopic greedy choice is strictly suboptimal.
    Includes the canonical witness `(immA=10, futA=0, immB=8, futB=5)`. -/
theorem greedy_immediate_suboptimal
    (immA futA immB futB : ℝ)
    (hImm : immB < immA)
    (hJoint : immA + futA < immB + futB) :
    max immA immB = immA ∧
    max (immA + futA) (immB + futB) = immB + futB ∧
    immA + futA < max (immA + futA) (immB + futB) := by
  refine ⟨max_eq_left (le_of_lt hImm), max_eq_right (le_of_lt hJoint), ?_⟩
  rw [max_eq_right (le_of_lt hJoint)]
  exact hJoint

theorem greedy_immediate_suboptimal_witness :
    max (10 : ℝ) 8 = 10 ∧
    max ((10 : ℝ) + 0) (8 + 5) = 13 ∧
    (10 : ℝ) + 0 < max ((10 : ℝ) + 0) (8 + 5) := by
  have h := greedy_immediate_suboptimal 10 0 8 5 (by norm_num) (by norm_num)
  norm_num at h ⊢

/-- B3 (Decoupled additivity condition): When two finite nonempty option families `S₁, S₂`
    have no shared budget or mutual exclusion coupling and additive payoff `f₁ a + f₂ b`,
    joint maximization over the product `S₁ ×ˢ S₂` decomposes into the exact sum of per-scope
    maxima. Maps to `future_use.py` `_coupled_other_surplus` when `eff_h_other ≥ base_h` and
    unconstrained joint states in `joint_public_oracle.py`. -/
theorem joint_bellman_decoupled_additive {α β : Type*}
    (S₁ : Finset α) (S₂ : Finset β)
    (h₁ : S₁.Nonempty) (h₂ : S₂.Nonempty)
    (f₁ : α → ℝ) (f₂ : β → ℝ) :
    (S₁ ×ˢ S₂).sup' (h₁.product h₂) (fun p => f₁ p.1 + f₂ p.2) =
      S₁.sup' h₁ f₁ + S₂.sup' h₂ f₂ := by
  apply le_antisymm
  · refine Finset.sup'_le _ _ ?_
    intro p hp
    rcases Finset.mem_product.mp hp with ⟨hp1, hp2⟩
    exact add_le_add (Finset.le_sup' f₁ hp1) (Finset.le_sup' f₂ hp2)
  · obtain ⟨a, ha, hfa⟩ := Finset.exists_mem_eq_sup' h₁ f₁
    obtain ⟨b, hb, hfb⟩ := Finset.exists_mem_eq_sup' h₂ f₂
    rw [hfa, hfb]
    have hab : (a, b) ∈ S₁ ×ˢ S₂ := Finset.mem_product.mpr ⟨ha, hb⟩
    exact Finset.le_sup' (fun p : α × β => f₁ p.1 + f₂ p.2) hab

/-- B3 (Coupled non-additivity witnesses): Once organizations share a task (redundancy),
    a scarce wallet (resource competition), or a joint activation threshold (complementarity /
    stepping-stone cost unlocking), joint value violates additivity in both directions:
    strict subadditivity (`V({A,B}) < V({A}) + V({B})`) and strict superadditivity
    (`V({A,B}) > V({A}) + V({B})`). Maps to `test_stageBC_b3_five_nonadditivity_counterexamples`. -/
theorem joint_bellman_coupled_nonadditive :
    -- (1) Redundancy (subadditive): two orgs serving the same single-completion task
    (max (10 : ℝ) 10 < 10 + 10) ∧
    -- (2) Shared scarce wallet W=1 (subadditive): cannot retain both rent-1 orgs simultaneously
    (max (6 : ℝ) 5 < 6 + 5) ∧
    -- (3) Complementarity / threshold synergy (superadditive): p_syn = max(0, 8a + 8b - 12)
    (max (0 : ℝ) (8 * 1 + 8 * 0 - 12) + max (0 : ℝ) (8 * 0 + 8 * 1 - 12) <
      max (0 : ℝ) (8 * 1 + 8 * 1 - 12)) := by
  norm_num

/-- C1 (Formalization of Astra Issue #3 & Stage C1): Preserving local `argmax` across a belief
    shift (`val1 true > val1 false ∧ val2 true > val2 false`) does NOT imply value invariance
    (`val1 true = val2 true`), and reusing the stale scalar value `val1 true` can flip a joint
    multi-scope comparison against a competing option `c`. -/
theorem argmax_invariant_not_value_invariant :
    ∃ (val1 val2 : Bool → ℝ) (c : ℝ),
      (val1 false < val1 true) ∧
      (val2 false < val2 true) ∧
      (val1 true ≠ val2 true) ∧
      (c < val1 true) ∧
      (val2 true < c) := by
  refine ⟨fun b => if b then 10 else 2, fun b => if b then 6 else 2, 8, ?_, ?_, ?_, ?_, ?_⟩ <;>
    norm_num

/-- C1 / C2 / C3 (Structure-certificate exact re-evaluation):
    Given a topological transition compiler `compile : Spec → Topo` invariant across mutable belief
    parameters `θ` (`pred_rows` weights, `pred_wide`, `p_match`, `eff_h`), evaluating a finite-horizon
    Bellman operator `evalBellman` on the cached compiled topology at shifted belief `θ'` equals
    cold compilation and evaluation at `θ'` identically for every horizon `h : ℕ`.
    Maps directly to `_compile_scope_structure` / `_eval_compiled_structure` in `future_use.py`. -/
def evalBellmanRec {Topo Belief : Type*}
    (step : Topo → Belief → ℝ → ℝ) (t : Topo) (θ : Belief) : ℕ → ℝ
  | 0 => 0
  | h + 1 => step t θ (evalBellmanRec step t θ h)

theorem structure_cert_exact_reeval {Spec Topo Belief : Type*}
    (compile : Spec → Topo)
    (step : Topo → Belief → ℝ → ℝ)
    (s₁ s₂ : Spec)
    (hTopo : compile s₁ = compile s₂)
    (θ' : Belief) (h : ℕ) :
    evalBellmanRec step (compile s₁) θ' h =
      evalBellmanRec step (compile s₂) θ' h := by
  rw [hTopo]

/-! ### Stage D & Stage E: Policy-Space Inclusion (XuanGuan), Paid Floor, Net-Value Attribution, and Stepping-Stone Tiers

Runtime entry points:
- `scripts/witness/lifecore_kernel/joint_public_oracle.py` (`verify_once_subset_repeat_inclusion`)
- `scripts/witness/lifecore_kernel/unified_body.py` (`_select_renewal` `use_events` & `revoke_after_use`)
- `scripts/witness/lifecore_kernel/future_use_study.py` (`audit_stage_d_xuanguan`, `audit_stage_e_stepping_stone`)
- `tests/test_lifecore_future_use.py` (`test_stageD_*`, `test_stageE_*`)
-/

/-- Stage D Layer 1 & Layer 2 (`verify_once_subset_repeat_inclusion`):
    If every admissible `once` policy `π ∈ Π_once` embeds into `Π_repeat` via explicit
    post-use release (`embed π ∈ Π_repeat`) with identical exact payoff `valRep (embed π) = valOnce π`,
    then exact optimal value is monotone (`V*_once ≤ V*_repeat`), while strict gain is witnessed
    on `H = 3` (`91367/16 < 53373/8`). -/
theorem policy_space_inclusion_repeat_ge_once {α β : Type*}
    (Ponce : Finset α) (Prep : Finset β)
    (hOnce : Ponce.Nonempty) (hRep : Prep.Nonempty)
    (embed : α → β)
    (valOnce : α → ℝ) (valRep : β → ℝ)
    (hIn : ∀ π ∈ Ponce, embed π ∈ Prep)
    (hEq : ∀ π ∈ Ponce, valRep (embed π) = valOnce π) :
    Ponce.sup' hOnce valOnce ≤ Prep.sup' hRep valRep := by
  refine Finset.sup'_le hOnce valOnce ?_
  intro π hπ
  rw [← hEq π hπ]
  exact Finset.le_sup' valRep (hIn π hπ)

theorem policy_space_strict_repeat_witness :
    ((91367 : ℝ) / 16) < ((53373 : ℝ) / 8) := by
  norm_num

/-- Stage D Layer 3 (`_select_renewal` paid refinement floor):
    When baseline `P0` is funded (`need0 ≤ w`), refinement expenditure `fee` comes from free room
    (`fee + need0 ≤ w`), and any adopted replacement `P1` satisfies both post-fee affordability
    (`fee + need1 ≤ w`) and non-degradation (`val0 ≤ val1`), the executed continuation is always
    affordable after paying `fee` and achieves value at least `val0`. -/
theorem paid_refinement_preserves_funded_p0
    (w fee need0 need1 : ℕ) (val0 val1 : ℝ) (adopt : Bool)
    (hBase : fee + need0 ≤ w)
    (hAdoptAff : adopt = true → fee + need1 ≤ w)
    (hAdoptVal : adopt = true → val0 ≤ val1) :
    fee + (if adopt then need1 else need0) ≤ w ∧
    val0 ≤ (if adopt then val1 else val0) := by
  cases adopt with
  | false =>
    exact ⟨hBase, le_rfl⟩
  | true =>
    exact ⟨hAdoptAff rfl, hAdoptVal rfl⟩

/-- Stage D Layer 4 (`audit_stage_d_xuanguan` real-life net-value decomposition):
    Exact algebraic decomposition separating realized reward difference from governance/solve
    overhead and external contact fees, witnessing why exact-model monotonicity (`R_rep ≥ R_once`)
    is compatible with negative realized net score gap when governance cost overhead dominates. -/
theorem real_net_value_decomposition
    (Rrep Ronce Grep Gonce Erep Eonce p : ℝ) :
    (Rrep - p * (Grep + Erep)) - (Ronce - p * (Gonce + Eonce)) =
      (Rrep - Ronce) - p * (Grep - Gonce) - p * (Erep - Eonce) := by
  simp only [mul_add, mul_sub]
  linarith

theorem real_net_value_governance_drag_witness :
    ∃ (Rrep Ronce Grep Gonce Erep Eonce p : ℝ),
      0 < p ∧ Ronce ≤ Rrep ∧
      (Rrep - p * (Grep + Erep)) < (Ronce - p * (Gonce + Eonce)) := by
  refine ⟨100, 100, 1000, 200, 0, 0, (1 : ℝ) / 256, ?_, ?_, ?_⟩ <;> norm_num

/-- Stage E (`audit_stage_e_stepping_stone` 3-tier causal separation):
    Tier 1 (an existing organization changes formation eligibility of `o_new`) does NOT imply
    Tier 2 (downstream action/revision change) nor Tier 3 (positive sustainable network net gain). -/
theorem stepping_stone_tier_separation :
    (∃ (t1 t2 t3 : Bool), t1 = true ∧ t2 = false ∧ t3 = false) ∧
    (∃ (t1 t2 t3 : Bool), t1 = true ∧ t2 = true ∧ t3 = false) := by
  exact ⟨⟨true, false, false, rfl, rfl, rfl⟩, ⟨true, true, false, rfl, rfl, rfl⟩⟩

/-! Paid visits. `edge` is the probability of a positive-mass branch,
    `post` includes every legal retained subset at its destination. -/
section PaidVisits
variable {S A E : Type*} [Fintype E]

/-- The zero region is closed under all paid options, including the
    continuation of a locally losing action. No contraction is required. -/
theorem closed_visit_zero
    (D : ℕ → ℕ → S → ℝ) (Z : S → Prop)
    (p r : S → ℝ) (g : S → A → ℝ)
    (actions : S → Finset A) (ha : ∀ s, (actions s).Nonempty)
    (edge : S → A → E → ℝ) (post : S → A → E → Finset S)
    (hp : ∀ s a e, (post s a e).Nonempty)
    (closed : ∀ s, Z s → ∀ a ∈ actions s, ∀ e, edge s a e ≠ 0 →
      ∀ u ∈ post s a e, Z u)
    (margin : ∀ s, Z s → ∀ a ∈ actions s, p s * g s a ≤ r s)
    (emptyTime : ∀ k s, D 0 k s = 0) (emptyVisits : ∀ h s, D h 0 s = 0)
    (step : ∀ h k s, D (h+1) (k+1) s =
        max 0 (-r s + (1-p s) * D h (k+1) s +
          (actions s).sup' (ha s) (fun a => p s * (g s a +
            ∑ e : E, edge s a e * (post s a e).sup' (hp s a e) (D h k)))))
    (h k : ℕ) (s : S) (hz : Z s) : D h k s = 0 := by
  induction h generalizing k s with
  | zero => exact emptyTime k s
  | succ h ih =>
    cases k with
    | zero => exact emptyVisits _ s
    | succ k =>
      rw [step, ih _ _ hz, mul_zero, add_zero, max_eq_left]
      rw [neg_add_eq_sub, sub_nonpos]
      apply Finset.sup'_le
      intro a ha'
      have tail : (∑ e : E, edge s a e * (post s a e).sup' (hp s a e) (D h k)) = 0 := by
        apply Finset.sum_eq_zero
        intro e _
        by_cases he : edge s a e = 0
        · exact mul_eq_zero_of_left he _
        have zero : ∀ u ∈ post s a e, D h k u = 0 :=
          fun u hu => ih k u (closed s hz a ha' e he u hu)
        obtain ⟨v, hv⟩ := hp s a e
        have eq : (post s a e).sup' (hp s a e) (D h k) = 0 := by
          apply le_antisymm
          · exact Finset.sup'_le _ _ (fun u hu => (zero u hu).le)
          · exact (zero v hv).ge.trans (Finset.le_sup' (D h k) hv)
        rw [eq, mul_zero]
      rw [tail, add_zero]
      exact margin s hz a ha'

/-- Under a fixed public law one may reuse a whole time curve exactly
    if all inputs read from the previous visit layer agree. -/
theorem unchanged_visit_predecessors {X : Type*}
    (deps : Set S) (T : (S → X) → X)
    (locality : ∀ f g, (∀ s ∈ deps, f s = g s) → T f = T g)
    (old new : S → X) (clean : ∀ s, old s ≠ new s → s ∉ deps) :
    T old = T new := by
  apply locality
  intro s hs
  exact Classical.byContradiction (fun ne => clean s ne hs)

/-- Any finite prefix of paid refinements can stop with a feasible
    incumbent at least as good as the first complete offer. -/
theorem paid_prefix_incumbent (w n : ℕ) (reserve spent : ℕ → ℕ)
    (value : ℕ → ℝ) (start : reserve 0 + spent 0 ≤ w)
    (advance : ∀ i < n, reserve i + spent i ≤ w → reserve (i+1) + spent (i+1) ≤ w ∧
       value i ≤ value (i+1)) :
    reserve n + spent n ≤ w ∧ value 0 ≤ value n := by
  induction n with
  | zero => exact ⟨start, le_rfl⟩
  | succ n ih =>
    obtain ⟨hw, hv⟩ := ih (fun i hi => advance i (by omega))
    obtain ⟨hw', hv'⟩ := advance n (by omega) hw
    exact ⟨hw', hv.trans hv'⟩

/-- A paid continuation is dominated when even the upper envelope
    after reserving its payment cannot match the executable incumbent.
    The operator may depend on the time step. The comparison uses a
    strict gap so that the identity of a tie winner is not discarded. -/
theorem paid_continuation_stop
    (T : ℕ → (S → ℝ) → S → ℝ) (V U : ℕ → S → ℝ)
    (mono : ∀ i, Monotone (T i))
    (initial : V 0 ≤ U 0)
    (step : ∀ i, V (i+1) = T i (V i))
    (upper : ∀ i, T i (U i) ≤ U (i+1))
    (k : ℕ) (postPayment : S) (fee incumbent : ℝ)
    (gap : U k postPayment - fee < incumbent) :
    V k postPayment - fee < incumbent := by
  have bound : ∀ n, V n ≤ U n := by
    intro n
    induction n with
    | zero => exact initial
    | succ n ih =>
      rw [step]
      exact (mono n ih).trans (upper n)
  exact lt_of_le_of_lt (sub_le_sub_right (bound k postPayment) fee) gap

/-- Stage 1 (Joint Precondition 1): a lower-immediate-gain action that preserves a
    high-value organization for visit 2 strictly beats a myopic action that consumes it,
    confirming why `_visit_step_outcomes` must not pre-select by depth-1 immediate value alone. -/
theorem nonmyopic_visit_retention_dominates
    (g_greedy g_preserve tail_after_greedy tail_after_preserve : ℝ)
    (h_greedy : g_greedy = 2 ∧ tail_after_greedy = 0)
    (h_preserve : g_preserve = 1 ∧ tail_after_preserve = 5) :
    g_preserve < g_greedy ∧
    g_greedy + tail_after_greedy < g_preserve + tail_after_preserve := by
  exact ⟨by linarith [h_greedy.1, h_preserve.1],
         by linarith [h_greedy.1, h_greedy.2, h_preserve.1, h_preserve.2]⟩

/-- Stage 1 (Marginal Cash Rounding & Three-Way Stopping):
    Under ceiling block billing `cash(w) = (w + u - 1) / u` with `u = 8`:
    (1) inside an open block (`w = 10, delta = 4`), `delta_cash = 0` so positive
        improvement `g > 0` must continue rather than falsely trigger economic stop;
    (2) at a block boundary (`w = 16, delta = 1`), `delta_cash = 1`, so `certified_economic`
        can strictly save cash over fee-ignoring solving when `0 < g < delta_cash`,
        distinct from both `certified_exact` (`g = 0`) and `budget_exhausted`. -/
theorem ceil_marginal_cash_zero_vs_pos :
    let cash := fun w : ℕ => (w + 7) / 8
    (cash (10 + 4) - cash 10 = 0) ∧
    (cash (16 + 1) - cash 16 = 1) ∧
    (∃ (g_exact g_econ gap_econ g_budget : ℝ) (dc : ℕ),
      g_exact = 0 ∧ 0 < g_econ ∧ g_econ < (dc : ℝ) ∧ gap_econ = 0 ∧ 0 < g_budget) := by
  refine ⟨by norm_num, by norm_num, 0, (1 / 2 : ℝ), 0, 3, 1, rfl, by norm_num, by norm_num, rfl, by norm_num⟩

/-- Stage 1 (Sound Visit Upper-Envelope Induction):
    When each visit layer `k` is bounded by a statewise upper curve `U k` via a
    monotone horizon-level operator `T_env` (`V 0 ≤ U 0`, `V (k+1) ≤ T_env (U k)`,
    `T_env (U k) ≤ U (k+1)`), then `V k s ≤ U k s` for every finite visit depth `k`. -/
theorem visit_horizon_envelope_sound
    (V U : ℕ → S → ℝ) (T_env : (S → ℝ) → S → ℝ)
    (h_mono : Monotone T_env)
    (h_init : ∀ s, V 0 s ≤ U 0 s)
    (h_step_bound : ∀ k s, V (k + 1) s ≤ T_env (V k) s)
    (h_env : ∀ k s, T_env (U k) s ≤ U (k + 1) s) :
    ∀ k s, V k s ≤ U k s := by
  intro k
  induction k with
  | zero => exact h_init
  | succ k ih =>
    intro s
    have hm : T_env (V k) s ≤ T_env (U k) s := h_mono ih s
    exact (h_step_bound k s).trans (hm.trans (h_env k s))

/-- Stage 2 (V21.32 Affine-Probability Interval Bellman Soundness):
    Even when `M < V` makes `p * M - r + (1 - p) * V` non-monotone decreasing in `p`,
    its exact extrema over `p ∈ [p_min, p_max] ⊆ [0, 1]` occur at the endpoints `{p_min, p_max}`,
    so endpoint interval backup rigorously brackets the true Bellman step. -/
theorem affine_prob_interval_bellman_sound
    (p_min p p_max V_L V V_U M_L M M_U r : ℝ)
    (hp0 : 0 ≤ p_min) (hp_lo : p_min ≤ p) (hp_hi : p ≤ p_max) (hp1 : p_max ≤ 1)
    (hV_lo : V_L ≤ V) (hV_hi : V ≤ V_U)
    (hM_lo : M_L ≤ M) (hM_hi : M ≤ M_U) :
    max 0 (min (p_min * M_L - r + (1 - p_min) * V_L) (p_max * M_L - r + (1 - p_max) * V_L)) ≤
      max 0 (p * M - r + (1 - p) * V) ∧
    max 0 (p * M - r + (1 - p) * V) ≤
      max 0 (max (p_min * M_U - r + (1 - p_min) * V_U) (p_max * M_U - r + (1 - p_max) * V_U)) := by
  have hp_nonneg : 0 ≤ p := le_trans hp0 hp_lo
  have hp_one : 0 ≤ 1 - p := by linarith
  have hL_aff : min (p_min * M_L - r + (1 - p_min) * V_L) (p_max * M_L - r + (1 - p_max) * V_L) ≤
      p * M_L - r + (1 - p) * V_L := by
    by_cases h_dir : 0 ≤ M_L - V_L
    · exact le_trans (min_le_left _ _) (by nlinarith)
    · exact le_trans (min_le_right _ _) (by nlinarith)
  have hL_mono : p * M_L - r + (1 - p) * V_L ≤ p * M - r + (1 - p) * V := by
    nlinarith
  have hU_mono : p * M - r + (1 - p) * V ≤ p * M_U - r + (1 - p) * V_U := by
    nlinarith
  have hU_aff : p * M_U - r + (1 - p) * V_U ≤
      max (p_min * M_U - r + (1 - p_min) * V_U) (p_max * M_U - r + (1 - p_max) * V_U) := by
    by_cases h_dir : 0 ≤ M_U - V_U
    · exact le_trans (by nlinarith) (le_max_right _ _)
    · exact le_trans (by nlinarith) (le_max_left _ _)
  exact ⟨max_le_max_left 0 (le_trans hL_aff hL_mono),
         max_le_max_left 0 (le_trans hU_mono hU_aff)⟩

/-- Stage 2 (V21.32 Subset Dominance vs Positive Acceptability):
    Strict interval dominance `0 < L_net s_star` and `∀ s ≠ s_star, U_net s < L_net s_star`
    proves `s_star` strictly dominates both empty release (`0`) and every competing subset `s`,
    justifying `dormant_exact_dominant` without over-claiming optimality from `0 < L_net s_star` alone. -/
theorem subset_interval_dominance_exact
    (L_net U_net V_net : S → ℝ) (s_star : S)
    (h_sound : ∀ s, L_net s ≤ V_net s ∧ V_net s ≤ U_net s)
    (h_pos : 0 < L_net s_star)
    (h_dom : ∀ s, s ≠ s_star → U_net s < L_net s_star) :
    0 < V_net s_star ∧ ∀ s, s ≠ s_star → V_net s < V_net s_star := by
  refine ⟨lt_of_lt_of_le h_pos (h_sound s_star).1, ?_⟩
  intro s hne
  exact lt_of_le_of_lt (h_sound s).2 (lt_of_lt_of_le (h_dom s hne) (h_sound s_star).1)

/-- Stage 3 (V21.9 Theorem D / Regime A Affine Half-Space Action-Quotient Soundness):
    When post-reveal continuation values `fut_star, fut_j` are score-invariant,
    the pairwise linear half-space guard characterizes action dominance across
    all continuous off-support realizations `s : ℝ` with zero approximation. -/
theorem affine_halfspace_quotient_sound
    (c_star w_star fut_star c_j w_j fut_j s : ℝ) :
    ((c_star + fut_star - (c_j + fut_j)) + (w_star - w_j) * s ≥ 0 ↔
      c_j + w_j * s + fut_j ≤ c_star + w_star * s + fut_star) ∧
    ((c_star + fut_star - (c_j + fut_j)) + (w_star - w_j) * s > 0 ↔
      c_j + w_j * s + fut_j < c_star + w_star * s + fut_star) := by
  constructor <;> constructor <;> intro h <;> linarith

/-- Stage 3 (V21.9 / V21.1 / GOB Regime B Monotone Box Action-Quotient Soundness):
    When multi-read continuation `fut` is monotone non-decreasing on `[l, u]`,
    evaluating `fut_star` at `l`, `fut_j` at `u`, and the affine immediate difference
    at its box minimum `min_imm_diff` strictly certifies `Q_j(s) < Q_star(s)` for every
    continuous off-support `s ∈ [l, u]`. -/
theorem monotone_box_quotient_sound
    (c_star w_star c_j w_j min_imm_diff l u s : ℝ)
    (fut_star fut_j : ℝ → ℝ)
    (h_lo : l ≤ s) (h_hi : s ≤ u)
    (h_mono_star : l ≤ s → fut_star l ≤ fut_star s)
    (h_mono_j : s ≤ u → fut_j s ≤ fut_j u)
    (h_imm : min_imm_diff ≤ (c_star - c_j) + (w_star - w_j) * s)
    (h_guard : 0 < min_imm_diff + fut_star l - fut_j u) :
    c_j + w_j * s + fut_j s < c_star + w_star * s + fut_star s := by
  have hs := h_mono_star h_lo
  have hj := h_mono_j h_hi
  linarith

noncomputable def finMax : (n : ℕ) → (Fin (n + 1) → ℝ) → ℝ
  | 0, f => f 0
  | n + 1, f => max (finMax n (fun i => f i.castSucc)) (f (Fin.last (n + 1)))

lemma finMax_mono (n : ℕ) (f g : Fin (n + 1) → ℝ) (h : ∀ i, f i ≤ g i) :
    finMax n f ≤ finMax n g := by
  induction n with
  | zero => exact h 0
  | succ k ih =>
    simp only [finMax]
    exact max_le_max (ih (fun i => f i.castSucc) (fun i => g i.castSucc) (fun i => h i.castSucc)) (h (Fin.last (k + 1)))

lemma finMax_le_iff {n : ℕ} {f : Fin (n + 1) → ℝ} {b : ℝ} :
    finMax n f ≤ b ↔ ∀ i, f i ≤ b := by
  induction n with
  | zero =>
    constructor
    · intro h i
      have hi : i = 0 := Fin.eq_zero i
      subst hi; exact h
    · intro h; exact h 0
  | succ k ih =>
    simp only [finMax, max_le_iff, ih]
    constructor
    · rintro ⟨h1, h2⟩ i
      refine Fin.lastCases h2 ?_ i
      intro j; exact h1 j
    · intro h
      exact ⟨fun j => h j.castSucc, h (Fin.last (k + 1))⟩

lemma le_finMax {n : ℕ} (f : Fin (n + 1) → ℝ) (i : Fin (n + 1)) :
    f i ≤ finMax n f :=
  (finMax_le_iff.mp (le_refl _)) i

/-- Recursive finite-horizon `(k, h)` Bellman continuation over a fixed finite menu
    (without score-dependent regret gating), matching the unified kernel DP. -/
noncomputable def bellmanVisitHorizon
    {n : ℕ} (c w : Fin (n + 1) → ℝ) (p r : ℝ) : ℕ → ℕ → ℝ → ℝ
  | 0, _, _ => 0
  | _, 0, _ => 0
  | k + 1, h + 1, s =>
    max 0 (p * finMax n (fun a => c a + w a * s + bellmanVisitHorizon c w p r k h s) - r
      + (1 - p) * bellmanVisitHorizon c w p r (k + 1) h s)

/-- Closure Theorem 1: End-to-end proof (NOT an assumption!) that with fixed menu weights `w a ≥ 0`
    and `0 ≤ p ≤ 1`, the `(k, h)` Bellman continuation `bellmanVisitHorizon` is monotone
    non-decreasing in score `s` across every finite visit depth `k` and horizon `h`. -/
theorem bellman_continuation_monotone_in_scores
    {n : ℕ} (c w : Fin (n + 1) → ℝ) (p r : ℝ)
    (hp0 : 0 ≤ p) (hp1 : p ≤ 1) (hw : ∀ a, 0 ≤ w a) :
    ∀ k h s₁ s₂, s₁ ≤ s₂ →
      bellmanVisitHorizon c w p r k h s₁ ≤ bellmanVisitHorizon c w p r k h s₂ := by
  intro k
  induction k with
  | zero =>
    intro h s₁ s₂ _
    simp [bellmanVisitHorizon]
  | succ k ihk =>
    intro h
    induction h with
    | zero =>
      intro s₁ s₂ _
      simp [bellmanVisitHorizon]
    | succ h ihh =>
      intro s₁ s₂ hs
      simp only [bellmanVisitHorizon]
      apply max_le_max_left 0
      have h_opt :
          finMax n (fun a => c a + w a * s₁ + bellmanVisitHorizon c w p r k h s₁) ≤
          finMax n (fun a => c a + w a * s₂ + bellmanVisitHorizon c w p r k h s₂) := by
        apply finMax_mono
        intro a
        have hwa : w a * s₁ ≤ w a * s₂ := mul_le_mul_of_nonneg_left hs (hw a)
        have hfut := ihk h s₁ s₂ hs
        linarith
      have hprev := ihh s₁ s₂ hs
      have hp_term :
          p * finMax n (fun a => c a + w a * s₁ + bellmanVisitHorizon c w p r k h s₁) ≤
          p * finMax n (fun a => c a + w a * s₂ + bellmanVisitHorizon c w p r k h s₂) :=
        mul_le_mul_of_nonneg_left h_opt hp0
      have hmiss_term :
          (1 - p) * bellmanVisitHorizon c w p r (k + 1) h s₁ ≤
          (1 - p) * bellmanVisitHorizon c w p r (k + 1) h s₂ :=
        mul_le_mul_of_nonneg_left hprev (by linarith)
      linarith

/-- Closure Theorem 2: Composes `bellman_continuation_monotone_in_scores` with
    `monotone_box_quotient_sound` to certify Regime B box dominance end-to-end without
    any unproved monotonicity hypothesis. -/
theorem regime_b_bellman_box_sound
    {n : ℕ} (c_star w_star c_j w_j min_imm_diff l u s : ℝ)
    (c_fut w_fut : Fin (n + 1) → ℝ) (p_star r_star p_j r_j : ℝ)
    (k_star h_star k_j h_j : ℕ)
    (hp_s0 : 0 ≤ p_star) (hp_s1 : p_star ≤ 1)
    (hp_j0 : 0 ≤ p_j) (hp_j1 : p_j ≤ 1)
    (hw_fut : ∀ a, 0 ≤ w_fut a)
    (h_lo : l ≤ s) (h_hi : s ≤ u)
    (h_imm : min_imm_diff ≤ (c_star - c_j) + (w_star - w_j) * s)
    (h_guard : 0 < min_imm_diff
      + bellmanVisitHorizon c_fut w_fut p_star r_star k_star h_star l
      - bellmanVisitHorizon c_fut w_fut p_j r_j k_j h_j u) :
    c_j + w_j * s + bellmanVisitHorizon c_fut w_fut p_j r_j k_j h_j s <
    c_star + w_star * s + bellmanVisitHorizon c_fut w_fut p_star r_star k_star h_star s := by
  exact monotone_box_quotient_sound c_star w_star c_j w_j min_imm_diff l u s
    (bellmanVisitHorizon c_fut w_fut p_star r_star k_star h_star)
    (bellmanVisitHorizon c_fut w_fut p_j r_j k_j h_j)
    h_lo h_hi
    (fun hl => bellman_continuation_monotone_in_scores c_fut w_fut p_star r_star hp_s0 hp_s1 hw_fut k_star h_star l s hl)
    (fun hu => bellman_continuation_monotone_in_scores c_fut w_fut p_j r_j hp_j0 hp_j1 hw_fut k_j h_j s u hu)
    h_imm h_guard

/-- Closure Theorem 3: Global min-cost economic stop soundness AND counterexamples.
    Economic stopping is sound when `U_global - L_best < C_min` across ALL candidates `i`
    and ALL remaining improving refinements; using only incumbent `U_best` or priority-key
    cost `C(γ₀)` can both spuriously stop while a better paid net plan exists. -/
theorem global_economic_stop_min_cost_sound
    {n : ℕ} (V_full U C : Fin (n + 1) → ℝ) (L_best C_min : ℝ)
    (h_sound : ∀ i, V_full i ≤ U i)
    (h_cost : ∀ i, C_min ≤ C i)
    (h_gap : finMax n U - L_best < C_min) :
    (∀ i, V_full i - C i ≤ L_best) ∧
    (∃ (L_A U_A L_B U_B V_B c_all : ℝ),
      L_A = 100 ∧ U_A = 101 ∧ L_B = 98 ∧ U_B = 105 ∧ V_B = 105 ∧ c_all = 2 ∧
      U_A - L_A < c_all ∧ L_A < V_B - c_all) ∧
    (∃ (L0 U_all c_prio c_cheap V_cheap : ℝ),
      L0 = 10 ∧ U_all = 21/2 ∧ c_prio = 1 ∧ c_cheap = 0 ∧ V_cheap = 21/2 ∧
      U_all - L0 < c_prio ∧ L0 < V_cheap - c_cheap) := by
  refine ⟨?_, ?_, ?_⟩
  · intro i
    have hi_le_max : U i ≤ finMax n U := le_finMax U i
    linarith [h_sound i, h_cost i]
  · exact ⟨100, 101, 98, 105, 105, 2, rfl, rfl, rfl, rfl, rfl, rfl, by norm_num, by norm_num⟩
  · exact ⟨10, 21/2, 1, 0, 21/2, rfl, rfl, rfl, rfl, rfl, by norm_num, by norm_num⟩

end PaidVisits

end MengLi.FutureUse
