import reviews.LifecoreMaterialClosure
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring

/-! LC02 / LC04 / LC05 / LC09 / LC10 / LC13 / LC14 / LC15 / LC18 / LC19 / LC21.
Phase 4 formalization of:
1. Pre-execution compute metering (`spent ≤ escrow * unit`), non-vanishing partial
   compute billing (`0 < spent → 1 ≤ fee`), and truncation-free fee upper bound (`fee ≤ escrow`);
2. Conservative fallback executability & safety reserve preservation (`res ≤ cash - slots * rent`);
3. Strict interior belief-region merging (`0 < lo ≤ hi < scale`) protecting boundary supports;
4. Unknown-context protection in condition discovery (`G ∩ (Pos ∪ Unknown) = ∅ → G ∩ Unknown = ∅`);
5. Causal learning admission as affine expected-value planning over `H_t` with zero future leak;
6. Four-mask joint edit variation decomposition (`Δ₁₂ = Δ₁ + Δ₂ + Γ₁₂`) and non-additivity iff `Γ₁₂ ≠ 0`;
7. Cross-organization autocatalytic network value (`ΔV > 0` even when standalone compute saving `< 0`). -/
namespace MengLi.PlannedClosure

open MengLi.MaterialClosure

/-- LC19 strict pre-execution compute bound: whenever every operation checks
`spent ≤ escrow * unit` (`unit > 0`) before executing,
(1) `escrow = 0` implies `spent = 0` (zero free operations execute),
(2) ceiling cash fee `(spent + unit - 1) / unit` never exceeds `escrow` (no post-hoc truncation),
(3) any executed partial work (`0 < spent`) charges at least `1` cash unit (no vanishing work). -/
theorem strict_preexecution_budget_bound
    (escrow unit spent : ℕ) (hUnit : 0 < unit) (hPre : spent ≤ escrow * unit) :
    (escrow = 0 → spent = 0) ∧
    (spent + unit - 1) / unit ≤ escrow ∧
    (0 < spent → 1 ≤ (spent + unit - 1) / unit) := by
  refine ⟨?_, ?_, ?_⟩
  · intro hZero
    subst hZero
    simp at hPre
    exact hPre
  · rw [Nat.div_le_iff_le_mul_add_pred hUnit]
    have hComm : escrow * unit = unit * escrow := Nat.mul_comm escrow unit
    omega
  · intro hPos
    exact (Nat.le_div_iff_mul_le hUnit).mpr (by omega)

/-- LC05 / LC19 O(1) conservative fallback executability & safety contract:
for any `res ≤ cash` and `0 < rent`, retaining `slots = min capacity ((cash - res) / rent)`
satisfies both the capacity limit and post-rent safety `res ≤ cash - slots * rent`. -/
theorem conservative_fallback_preserves_reserve
    (cash res rent capacity : ℕ) (hSafe : res ≤ cash) (_hRent : 0 < rent) :
    let slots := min capacity ((cash - res) / rent)
    slots ≤ capacity ∧ res + slots * rent ≤ cash := by
  intro slots
  constructor
  · exact Nat.min_le_left _ _
  · have h1 : slots ≤ (cash - res) / rent := Nat.min_le_right _ _
    have h2 : slots * rent ≤ ((cash - res) / rent) * rent := Nat.mul_le_mul_right rent h1
    have h3 : ((cash - res) / rent) * rent ≤ cash - res := Nat.div_mul_le_self (cash - res) rent
    omega

/-- LC14 strict interior convex belief-region merging: merging two certified
interior belief intervals `[lo₁, hi₁]` and `[lo₂, hi₂]` (`0 < loᵢ ≤ hiᵢ < scale`)
under affine policy value `V`, shared policy `pStar`, and shared `Step.pull`
requirement `need` strictly excludes boundary supports `0` and `scale`, preserves
optimality across the merged convex hull, and preserves `need ≤ wallet`. -/
theorem strict_interior_belief_merge_guard {P : Type*}
    (V : P → ℝ → ℝ) (pStar : P) (scale need wallet : ℕ)
    (lo₁ hi₁ lo₂ hi₂ : ℝ)
    (haff : ∀ (p : P) (a c t : ℝ),
      V p ((1 - t) * a + t * c) = (1 - t) * V p a + t * V p c)
    (hInt₁ : 0 < lo₁ ∧ lo₁ ≤ hi₁ ∧ hi₁ < (scale : ℝ))
    (hInt₂ : 0 < lo₂ ∧ lo₂ ≤ hi₂ ∧ hi₂ < (scale : ℝ))
    (hOptLo : ∀ q : P, V q (min lo₁ lo₂) ≤ V pStar (min lo₁ lo₂))
    (hOptHi : ∀ q : P, V q (max hi₁ hi₂) ≤ V pStar (max hi₁ hi₂))
    (hNeed : need ≤ wallet) :
    0 < min lo₁ lo₂ ∧
    max hi₁ hi₂ < (scale : ℝ) ∧
    need ≤ wallet ∧
    ∀ (t : ℝ), 0 ≤ t → t ≤ 1 →
      ∀ q : P,
        V q ((1 - t) * (min lo₁ lo₂) + t * (max hi₁ hi₂)) ≤
        V pStar ((1 - t) * (min lo₁ lo₂) + t * (max hi₁ hi₂)) := by
  refine ⟨lt_min hInt₁.1 hInt₂.1, max_lt hInt₁.2.2 hInt₂.2.2, hNeed, ?_⟩
  intro t ht0 ht1
  exact convex_belief_interval_optimal V (min lo₁ lo₂) (max hi₁ hi₂) pStar
    (fun p s => haff p (min lo₁ lo₂) (max hi₁ hi₂) s) hOptLo hOptHi t ht0 ht1

/-- LC02 / LC04 / LC10 unknown-context protection in condition discovery:
when universe `Ω` partitions into `EvidencedNeg ∪ Pos ∪ Unknown` and `discover`
places `Pos ∪ Unknown` into the protected counterexample set, any guard `G ⊆ Ω`
disjoint from `Pos ∪ Unknown` never refutes an unknown context (`G ∩ Unknown = ∅`)
and is contained strictly inside `EvidencedNeg`. -/
theorem unknown_protected_guard_soundness {C : Type*}
    (Ω EvidencedNeg Pos Unknown G : Set C)
    (hCov : Ω ⊆ EvidencedNeg ∪ Pos ∪ Unknown)
    (hSub : G ⊆ Ω)
    (hDisj : G ∩ (Pos ∪ Unknown) = ∅) :
    G ∩ Unknown = ∅ ∧ G ⊆ EvidencedNeg := by
  constructor
  · ext x
    simp only [Set.mem_inter_iff, Set.mem_empty_iff_false, iff_false]
    rintro ⟨hxG, hxU⟩
    have hEmpty : x ∈ (∅ : Set C) := by
      rw [← hDisj]
      exact ⟨hxG, Or.inr hxU⟩
    exact False.elim (Set.mem_empty_iff_false x |>.mp hEmpty)
  · intro x hxG
    have hxΩ := hCov (hSub hxG)
    rcases hxΩ with (hxNeg | hxPos) | hxUnk
    · exact hxNeg
    · exfalso
      have hEmpty : x ∈ (∅ : Set C) := by
        rw [← hDisj]
        exact ⟨hxG, Or.inl hxPos⟩
      exact Set.mem_empty_iff_false x |>.mp hEmpty
    · exfalso
      have hEmpty : x ∈ (∅ : Set C) := by
        rw [← hDisj]
        exact ⟨hxG, Or.inr hxUnk⟩
      exact Set.mem_empty_iff_false x |>.mp hEmpty

/-- LC09 / LC13 / LC21 causal learning admission without future leak:
expected post-use continuation gain `Q p = p * rContract + (1 - p) * rHistory`
depends solely on `H_t`-measurable belief `p` and past branch estimates
`(rContract, rHistory)` (invariant to unrealized future `uNext₁`, `uNext₂`),
is affine in `p`, and whenever `Q a < 0` and `Q c < 0`, skipping (`0`) strictly
dominates applying across every convex combination `(1 - t) * a + t * c`. -/
theorem causal_learning_admission_no_leak {U : Type*}
    (rContract rHistory a c t : ℝ)
    (_uNext₁ _uNext₂ : U)
    (hA : a * rContract + (1 - a) * rHistory < 0)
    (hC : c * rContract + (1 - c) * rHistory < 0)
    (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    let Q : U → ℝ → ℝ := fun _ p => p * rContract + (1 - p) * rHistory
    (∀ p : ℝ, Q _uNext₁ p = Q _uNext₂ p) ∧
    Q _uNext₁ ((1 - t) * a + t * c) =
      (1 - t) * Q _uNext₁ a + t * Q _uNext₁ c ∧
    Q _uNext₁ ((1 - t) * a + t * c) < 0 := by
  intro Q
  have hAff : Q _uNext₁ ((1 - t) * a + t * c) = (1 - t) * Q _uNext₁ a + t * Q _uNext₁ c := by
    dsimp [Q]
    ring
  refine ⟨fun _ => rfl, hAff, ?_⟩
  rw [hAff]
  by_cases h0 : t = 0
  · subst h0
    simpa [Q] using hA
  · have htPos : 0 < t := lt_of_le_of_ne ht0 (Ne.symm h0)
    have h1t : 0 ≤ 1 - t := sub_nonneg.mpr ht1
    have hLeft : (1 - t) * Q _uNext₁ a ≤ 0 :=
      mul_nonpos_of_nonneg_of_nonpos h1t (le_of_lt hA)
    have hRight : t * Q _uNext₁ c < 0 :=
      mul_neg_of_pos_of_neg htPos hC
    linarith

/-- LC09 / V20.6/9 four-mask joint edit variation decomposition and Shapley
efficiency: for joint losses `(L00, L10, L01, L11)`, joint deletion credit
`Δ₁₂ = L11 - L00` equals `Δ₁ + Δ₂ + Γ₁₂` where `Γ₁₂ = L11 + L00 - L10 - L01`,
naive additive attribution `Δ₁ + Δ₂` equals `Δ₁₂` iff `Γ₁₂ = 0`, and symmetric
two-edit Shapley attribution `(gHat₁, gHat₂)` sums strictly to `Δ₁₂` even when
`Γ₁₂ ≠ 0`. -/
theorem joint_variation_nonadditivity (L00 L10 L01 L11 : ℝ) :
    let d1 := L10 - L00
    let d2 := L01 - L00
    let d12 := L11 - L00
    let gamma := L11 + L00 - L10 - L01
    let gHat1 := ((L10 - L00) + (L11 - L01)) / 2
    let gHat2 := ((L01 - L00) + (L11 - L10)) / 2
    d12 = d1 + d2 + gamma ∧
    (d12 = d1 + d2 ↔ gamma = 0) ∧
    gHat1 + gHat2 = d12 := by
  intro d1 d2 d12 gamma gHat1 gHat2
  refine ⟨?_, ?_, ?_⟩
  · dsimp [d1, d2, d12, gamma]
    ring
  · constructor
    · intro hEq
      dsimp [d1, d2, d12, gamma] at *
      linarith
    · intro hZero
      dsimp [d1, d2, d12, gamma] at *
      linarith
  · dsimp [gHat1, gHat2, d12]
    ring

/-- LC15 / LC18 / LC19 cross-organization autocatalytic network value:
even when upstream organization `p₁` is un-economical as a standalone compute
saver (`cold₁ < form₁ + maint₁`), if `p₁`'s output lowers downstream `p₂`'s
formation cost (`form₂With < form₂Alone`) or unlocks obligation value `dutyGain ≥ 0`
such that `(form₁ + maint₁ - cold₁) < (form₂Alone - form₂With) + dutyGain`,
then the coupled organization network strictly improves total continuation value! -/
theorem cross_org_autocatalytic_network_value
    (cold₁ form₁ maint₁ form₂Alone form₂With dutyGain : ℝ)
    (hStandaloneLoss : cold₁ < form₁ + maint₁)
    (hCoupledGain : (form₁ + maint₁ - cold₁) < (form₂Alone - form₂With) + dutyGain) :
    (cold₁ - (form₁ + maint₁)) < 0 ∧
    0 < (cold₁ + form₂Alone) - (form₁ + maint₁ + form₂With) + dutyGain := by
  constructor
  · linarith
  · linarith

end MengLi.PlannedClosure
