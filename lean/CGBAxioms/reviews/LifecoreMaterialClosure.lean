import reviews.LifecoreOnlineCondition
import Mathlib.Basic.Real.Basic

/-! LC04 / LC09 / LC10 / LC13 / LC14 / LC15 / LC18 / LC21. Genuine domain
selection for `Material` organizations (no tautological full support), affine
belief interval interpolation optimality (LC14), context-conditioned revision
dominance over global updates, and compute savings expanding payable actions. -/
namespace MengLi.MaterialClosure

section GenuineSelection

variable {M : Type*}

/-- An organization candidate with derived admissible subset `D` covers a
nonempty public support `U` iff all three contracts hold (`admits`, `prefixOk`,
and `guardOk` on every `m ∈ U`); whenever any contract fails, `U \ D` is
nonempty. -/
theorem genuine_domain_selection (U : Set M) (hU : U.Nonempty)
    (admits prefixOk : Prop) (guardOk : M → Prop) :
    let D : Set M := {m | prefixOk ∧ guardOk m ∧ admits}
    (U \ D = ∅ ↔ admits ∧ prefixOk ∧ ∀ m ∈ U, guardOk m) ∧
    ((¬admits ∨ ¬prefixOk ∨ ∃ m ∈ U, ¬guardOk m) → (U \ D).Nonempty) := by
  intro D
  have hcov : U \ D = ∅ ↔ admits ∧ prefixOk ∧ ∀ m ∈ U, guardOk m := by
    rw [Set.sdiff_eq_empty]
    constructor
    · intro hsub
      obtain ⟨m0, hm0⟩ := hU
      obtain ⟨hp, _, ha⟩ := hsub hm0
      exact ⟨ha, hp, fun m hm => (hsub hm).2.1⟩
    · rintro ⟨ha, hp, hg⟩ m hm
      exact ⟨hp, hg m hm, ha⟩
  constructor
  · exact hcov
  · intro hfail
    obtain ⟨m0, hm0⟩ := hU
    rcases hfail with hna | hnp | ⟨m1, hm1, hng⟩
    · exact ⟨m0, hm0, fun h => hna h.2.2⟩
    · exact ⟨m0, hm0, fun h => hnp h.1⟩
    · exact ⟨m1, hm1, fun h => hng h.2.1⟩

end GenuineSelection

/-- LC14 convex belief interval optimality: when policy evaluation `V p b` is
affine along `[a, c]` and `pStar` dominates every `q` at both endpoints `a` and
`c`, `pStar` remains optimal at every convex combination `(1 - t) * a + t * c`
for `0 ≤ t ≤ 1`. -/
theorem convex_belief_interval_optimal {P : Type*} (V : P → ℝ → ℝ)
    (a c : ℝ) (pStar : P)
    (haff : ∀ (p : P) (t : ℝ),
      V p ((1 - t) * a + t * c) = (1 - t) * V p a + t * V p c)
    (ha : ∀ q : P, V q a ≤ V pStar a)
    (hc : ∀ q : P, V q c ≤ V pStar c)
    (t : ℝ) (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    ∀ q : P, V q ((1 - t) * a + t * c) ≤ V pStar ((1 - t) * a + t * c) := by
  intro q
  rw [haff q t, haff pStar t]
  have h1t : 0 ≤ 1 - t := sub_nonneg.mpr ht1
  have hleft : (1 - t) * V q a ≤ (1 - t) * V pStar a :=
    mul_le_mul_of_nonneg_left (ha q) h1t
  have hright : t * V q c ≤ t * V pStar c :=
    mul_le_mul_of_nonneg_left (hc q) ht0
  linarith

/-- LC09/LC10/LC21 context-conditioned revision dominance: applying an edit only
on accepted context domain `D⁺` (`gain = gPos ≥ 0`) strictly outperforms global
unconditional application when `gNeg < 0` on refuted contexts `D⁻`, and is at
least unconditional rejection (`0 ≤ gPos`). -/
theorem conditional_revision_dominates (gPos gNeg : ℝ)
    (hPos : 0 ≤ gPos) (hNeg : gNeg < 0) :
    gPos + gNeg < gPos ∧ 0 ≤ gPos ∧ (0 < gPos → 0 < gPos) := by
  exact ⟨by linarith, hPos, id⟩

/-- LC18/LC19 compute-saving autocatalysis: an organization whose maintenance
cost `maintCost` is strictly below cold rebuild `coldCost` admits action
`actCost` inside the payable set `safe + actCost + maintCost ≤ wallet` while
remaining unaffordable without the organization. -/
theorem compute_saving_expands_actions
    (wallet safe actCost maintCost coldCost : ℕ)
    (canWith : safe + actCost + maintCost ≤ wallet)
    (cantCold : wallet < safe + actCost + coldCost)
    (saving : maintCost < coldCost) :
    safe + actCost + maintCost ≤ wallet ∧
    ¬ (safe + actCost + coldCost ≤ wallet) ∧
    0 < coldCost - maintCost := by
  omega

end MengLi.MaterialClosure
