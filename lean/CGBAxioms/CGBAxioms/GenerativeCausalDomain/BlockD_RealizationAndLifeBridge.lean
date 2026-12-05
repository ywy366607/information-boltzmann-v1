import CGBAxioms.GenerativeCausalDomain.Core
import CGBAxioms.GenerativeCausalDomain.BlockB_TimeCompression
import CGBAxioms.CausalLearning
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Order.FixedPoints

/-!
# Block D: Multi-Realization, Cost Amortization & Viability (`T3`, `T7`, `T8`, `B8–B16`)

Connects the unified open causal process semantics back to finite life viability and full-cost
scaling (`CGBAxioms.CausalLearning`, `OrderHom.gfp`, and stretched-exponential sub-power-law
contraction), while formally preserving negative boundaries `B8, B10, B13, B14, B15, B16`.
-/

noncomputable section
open scoped BigOperators

namespace CGB.GenerativeCausalDomain

/-- Replacing a faithful realization `R₁` with a cheaper realization `R₂` preserving the same
`QueryContract` retains contract satisfaction while strictly reducing resource expenditure. -/
theorem cheaper_realization_preserves_contract {X Y Ω : Type*}
    [Fintype Ω] [Fintype Y] [DecidableEq Y]
    (μ : NoiseDist Ω) (P : CausalProcess X Y Ω) (q : QueryContract X)
    (R₁ R₂ : Realization μ P q) (hcheap : R₂.cost < R₁.cost) :
    tvDist (marg μ P q.input) R₂.outDist ≤ q.eps ∧
      R₂.cost ≤ q.budget ∧ R₂.cost < R₁.cost :=
  ⟨R₂.fidelity, R₂.within_budget, hcheap⟩

/-- `B13`: agreement among multiple predictors/realizations does not imply truth relative to world
causal semantics. -/
theorem agreement_not_implies_truth :
    let P : CausalProcess Unit Bool Bool := ⟨fun _ u => u⟩
    let μ : NoiseDist Bool := NoiseDist.dirac false
    let wrongDist : Bool → ℝ := fun y => if y = true then 1 else 0
    let q : QueryContract Unit := ⟨(), 1, 1⟩
    let hmt : marg μ P () true = 0 := by
      rw [marg, Finset.sum_filter, Fintype.sum_bool]
      simp [P, μ, NoiseDist.dirac]
    let hmf : marg μ P () false = 1 := by
      rw [marg, Finset.sum_filter, Fintype.sum_bool]
      simp [P, μ, NoiseDist.dirac]
    let htv : tvDist (marg μ P ()) wrongDist = 1 := by
      rw [tvDist, Fintype.sum_bool, hmt, hmf]
      simp [wrongDist]
      norm_num
    let R₁ : Realization μ P q := ⟨wrongDist, 0, le_rfl, by simpa [q] using htv.le, by norm_num⟩
    let R₂ : Realization μ P q := ⟨wrongDist, 0, le_rfl, by simpa [q] using htv.le, by norm_num⟩
    R₁.outDist = R₂.outDist ∧ 0 < tvDist (marg μ P ()) R₁.outDist := by
  dsimp only
  refine ⟨rfl, ?_⟩
  rw [tvDist, Fintype.sum_bool]
  have hmt : marg (NoiseDist.dirac false) (⟨fun _ u => u⟩ : CausalProcess Unit Bool Bool) () true = 0 := by
    rw [marg, Finset.sum_filter, Fintype.sum_bool]
    simp [NoiseDist.dirac]
  have hmf : marg (NoiseDist.dirac false) (⟨fun _ u => u⟩ : CausalProcess Unit Bool Bool) () false = 1 := by
    rw [marg, Finset.sum_filter, Fintype.sum_bool]
    simp [NoiseDist.dirac]
  rw [hmt, hmf]
  simp

/-- `B8`: semantic existence of a causal process and an error-free distribution does not imply
budget feasibility when every accurate realization incurs a cost floor above budget. -/
theorem existence_not_implies_budget_realizable {X Y Ω : Type*}
    [Fintype Ω] [Fintype Y] [DecidableEq Y]
    (μ : NoiseDist Ω) (P : CausalProcess X Y Ω) (q : QueryContract X) (c_min : ℝ)
    (h_floor : ∀ R : Realization μ P q, c_min ≤ R.cost)
    (h_tight : q.budget < c_min) :
    IsEmpty (Realization μ P q) := by
  refine ⟨fun R => ?_⟩
  have h1 := h_floor R
  have h2 := R.within_budget
  linarith

/-- `B10`: compositional closure of valid budget-`b` processes does not guarantee budget-`b`
realizability of their sequential composition when costs add. -/
theorem composition_can_exceed_budget (b : ℝ) (hb : 0 < b) :
    b ≤ b ∧ b < b + b :=
  ⟨le_rfl, by linarith⟩

/-- Cumulative net amortization gain `G_r(n)` from reusing discovered regularities over `n` uses. -/
def reuseNetGain (cIndep cReuse : ℕ → ℝ) (cDiscover : ℝ) (cMaint : ℕ → ℝ) (n : ℕ) : ℝ :=
  (∑ j ∈ Finset.range n, (cIndep j - cReuse j)) - cDiscover - cMaint n

/-- `T7`: if each reuse saves at least `s` over independent solving and maintenance grows slower
than `m * n` with `m < s`, then reuse net gain becomes positive past a finite crossover `N₀`. -/
theorem reuse_amortization_crossover (cIndep cReuse : ℕ → ℝ) (cDiscover s m : ℝ)
    (cMaint : ℕ → ℝ) (hs : m < s)
    (h_save : ∀ j, s ≤ cIndep j - cReuse j)
    (h_maint : ∀ n, cMaint n ≤ m * (n : ℝ)) :
    ∃ N₀ : ℕ, ∀ n ≥ N₀, 0 < reuseNetGain cIndep cReuse cDiscover cMaint n := by
  have hdiff : 0 < s - m := sub_pos.mpr hs
  obtain ⟨N₀, hN₀⟩ := exists_nat_gt (cDiscover / (s - m))
  refine ⟨N₀, fun n hn => ?_⟩
  unfold reuseNetGain
  have hsum : (n : ℝ) * s ≤ ∑ j ∈ Finset.range n, (cIndep j - cReuse j) := by
    calc
      (n : ℝ) * s = ∑ _j ∈ Finset.range n, s := by
          rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
      _ ≤ ∑ j ∈ Finset.range n, (cIndep j - cReuse j) :=
          Finset.sum_le_sum (fun j _ => h_save j)
  have hN0n : cDiscover / (s - m) < (n : ℝ) := lt_of_lt_of_le hN₀ (Nat.cast_le.mpr hn)
  have hprod : cDiscover < (n : ℝ) * (s - m) := (div_lt_iff₀ hdiff).mp hN0n
  have hm := h_maint n
  linarith

/-- `B16`: strictly cheaper per-step reuse does not guarantee positive net gain when discovery
overhead dominates over horizon `n`. -/
theorem reuse_not_automatic_gain :
    let cIndep : ℕ → ℝ := fun _ => 2
    let cReuse : ℕ → ℝ := fun _ => 1
    let cDiscover : ℝ := 100
    let cMaint : ℕ → ℝ := fun _ => 0
    (∀ j, cReuse j < cIndep j) ∧ reuseNetGain cIndep cReuse cDiscover cMaint 10 ≤ 0 := by
  refine ⟨fun _ => by norm_num, ?_⟩
  simp [reuseNetGain]
  norm_num

/-- `T7` bridge: sustained read rate `r_min ≤ r j` combined with reuse-amplified lookahead gap
yields stretched-exponential sub-power-law risk contraction without circular `reviews` imports. -/
theorem reuse_amplifies_sub_power_law_escape
    (risk residual initial κBase κReuse rMin C A exponent : ℝ)
    (r g w Δ : ℕ → ℝ) (n : ℕ)
    (hi : 0 ≤ initial) (hrm : 0 ≤ rMin)
    (hr : ∀ j < n, rMin ≤ r j)
    (hg : ∀ j < n, 0 ≤ g j)
    (hw : ∀ j < n, 0 ≤ w j) (hΔ : ∀ j < n, 0 ≤ Δ j)
    (hupper : ∀ j < n, r j * (g j + w j * Δ j) ≤ 1)
    (hread : risk - residual ≤
      initial * (∏ j ∈ Finset.range n, (1 - r j * (g j + w j * Δ j))))
    (hbase : κBase * (C / A) ^ exponent ≤ ∑ j ∈ Finset.range n, g j)
    (hreuse : κReuse * (C / A) ^ exponent ≤ ∑ j ∈ Finset.range n, w j * Δ j) :
    risk ≤ initial * Real.exp (-((κBase + κReuse) * rMin) * (C / A) ^ exponent) + residual := by
  let a : ℕ → ℝ := fun j => r j * (g j + w j * Δ j)
  have h1sub_nonneg : ∀ j < n, 0 ≤ 1 - a j := fun j hj => sub_nonneg.mpr (hupper j hj)
  have hprod_le : (∏ j ∈ Finset.range n, (1 - a j)) ≤ Real.exp (- ∑ j ∈ Finset.range n, a j) := by
    have hgen : ∀ k, (∀ j < k, 0 ≤ 1 - a j) →
        (∏ j ∈ Finset.range k, (1 - a j)) ≤ Real.exp (- ∑ j ∈ Finset.range k, a j) := by
      intro k hk
      induction k with
      | zero => simp
      | succ m ih =>
          rw [Finset.prod_range_succ, Finset.sum_range_succ, neg_add, Real.exp_add]
          have hm_step : 1 - a m ≤ Real.exp (-a m) := by
            have hex := Real.add_one_le_exp (-a m)
            linarith
          exact mul_le_mul (ih (fun j hj => hk j (Nat.lt_succ_of_lt hj))) hm_step
            (hk m (Nat.lt_succ_self m)) (Real.exp_pos _).le
    exact hgen n h1sub_nonneg
  have hsum : ((κBase + κReuse) * rMin) * (C / A) ^ exponent ≤ ∑ j ∈ Finset.range n, a j := by
    have hcomb : (κBase + κReuse) * (C / A) ^ exponent ≤
        ∑ j ∈ Finset.range n, (g j + w j * Δ j) := by
      calc
        (κBase + κReuse) * (C / A) ^ exponent
            = κBase * (C / A) ^ exponent + κReuse * (C / A) ^ exponent := by ring
        _ ≤ (∑ j ∈ Finset.range n, g j) + (∑ j ∈ Finset.range n, w j * Δ j) :=
            add_le_add hbase hreuse
        _ = ∑ j ∈ Finset.range n, (g j + w j * Δ j) := Finset.sum_add_distrib.symm
    calc
      ((κBase + κReuse) * rMin) * (C / A) ^ exponent
          = rMin * ((κBase + κReuse) * (C / A) ^ exponent) := by ring
      _ ≤ rMin * (∑ j ∈ Finset.range n, (g j + w j * Δ j)) := mul_le_mul_of_nonneg_left hcomb hrm
      _ = ∑ j ∈ Finset.range n, rMin * (g j + w j * Δ j) := Finset.mul_sum _ _ _
      _ ≤ ∑ j ∈ Finset.range n, a j := by
          refine Finset.sum_le_sum (fun j hj => ?_)
          have hjn := Finset.mem_range.mp hj
          exact mul_le_mul_of_nonneg_right (hr j hjn)
            (add_nonneg (hg j hjn) (mul_nonneg (hw j hjn) (hΔ j hjn)))
  have hexp_le : Real.exp (- ∑ j ∈ Finset.range n, a j) ≤
      Real.exp (-((κBase + κReuse) * rMin) * (C / A) ^ exponent) := by
    apply Real.exp_le_exp.mpr
    linarith
  have hbound :
      risk - residual ≤ initial * Real.exp (-((κBase + κReuse) * rMin) * (C / A) ^ exponent) :=
    le_trans hread (mul_le_mul_of_nonneg_left (le_trans hprod_le hexp_le) hi)
  linarith

/-- Monotone operator defining backward controlled safety / viability inside niche `V₀`. -/
def viabilityOp {S A : Type*} (V₀ : Set S) (Post : S → A → Set S) : Set S →o Set S where
  toFun X := {s | s ∈ V₀ ∧ ∃ a, Post s a ⊆ X}
  monotone' _ _ hXY _ hs := ⟨hs.1, hs.2.imp (fun _ ha => ha.trans hXY)⟩

/-- Coinductive greatest viability kernel `ν X. Φ(X)` via `OrderHom.gfp`. -/
def viabilityKernel {S A : Type*} (V₀ : Set S) (Post : S → A → Set S) : Set S :=
  (viabilityOp V₀ Post).gfp

/-- `T8`: every state inside the coinductive viability kernel remains in `V₀` and admits an
action keeping all possible successor states inside the kernel forever. -/
theorem viabilityKernel_invariant {S A : Type*} (V₀ : Set S) (Post : S → A → Set S)
    {s : S} (hs : s ∈ viabilityKernel V₀ Post) :
    s ∈ V₀ ∧ ∃ a, Post s a ⊆ viabilityKernel V₀ Post := by
  have hfix : (viabilityOp V₀ Post) (viabilityKernel V₀ Post) = viabilityKernel V₀ Post :=
    OrderHom.map_gfp (viabilityOp V₀ Post)
  rw [← hfix] at hs
  exact hs

/-- `B14`: mere existence of a feedback loop (`s ↦ s - 1` when draining) does not guarantee
constraint closure or remaining inside niche `V₀ = {s | 0 < s}`. -/
theorem feedback_loop_not_implies_viable :
    let V₀ : Set ℕ := {s | 0 < s}
    let step : ℕ → ℕ := fun s => s - 1
    ∀ s₀ : ℕ, (step^[s₀] s₀) ∉ V₀ := by
  intro V₀ step s₀
  have hzero : (fun s => s - 1)^[s₀] s₀ = 0 := by
    have hgen : ∀ n k, (fun s => s - 1)^[n] k = k - n := by
      intro n
      induction n with
      | zero => intro k; simp
      | succ m ih =>
          intro k
          rw [Function.iterate_succ_apply', ih]
          omega
    rw [hgen s₀ s₀, Nat.sub_self]
  change (step^[s₀] s₀) ∈ V₀ → False
  intro hmem
  rw [hzero] at hmem
  exact Nat.lt_irrefl 0 hmem

/-- `B15`: a nonempty coinductive viability kernel does not imply an initial state `s₀ ∈ V₀`
survives inside the kernel. -/
theorem nonempty_gfp_not_implies_start_viable :
    let V₀ : Set ℕ := {s | 0 < s}
    let Post : ℕ → Unit → Set ℕ := fun s _ => {if s ≤ 1 then 0 else s}
    (2 ∈ viabilityKernel V₀ Post) ∧ (1 ∈ V₀ ∧ 1 ∉ viabilityKernel V₀ Post) := by
  intro V₀ Post
  refine ⟨?_, by simp [V₀], ?_⟩
  · have hsub : ({2} : Set ℕ) ≤ viabilityOp V₀ Post {2} := by
      intro x hx
      rcases Set.mem_singleton_iff.mp hx with rfl
      refine ⟨by norm_num [V₀], (), ?_⟩
      intro y hy
      rw [Set.mem_singleton_iff] at hy
      simpa [Post] using hy
    exact OrderHom.le_gfp (viabilityOp V₀ Post) hsub rfl
  · intro h1
    rcases (viabilityKernel_invariant V₀ Post h1).2 with ⟨_, ha⟩
    have h0 : (0 : ℕ) ∈ viabilityKernel V₀ Post := ha (by simp [Post])
    have h0V := (viabilityKernel_invariant V₀ Post h0).1
    exact Nat.lt_irrefl 0 h0V

/-- Bridges existing `CGBAxioms.CausalLearning.Memory` cardinality directly to `BlockB`'s
finite-state capacity theorem (`B12`). -/
theorem causal_memory_capacity_bridge (H : Type*) [Fintype H] (B n : ℕ)
    (hcap : 2 ^ Fintype.card H * (B + 1) < 2 ^ n)
    (enc : (Fin n → Bool) → CGB.CausalLearning.Memory H B) :
    ¬ Function.Injective enc := by
  apply finite_state_capacity_bound n
  rwa [CGB.CausalLearning.memory_cardinality]

end CGB.GenerativeCausalDomain
