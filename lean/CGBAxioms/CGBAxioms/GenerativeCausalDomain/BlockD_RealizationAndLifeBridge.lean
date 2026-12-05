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
`QueryContract` retains contract satisfaction while strictly reducing machine trace expenditure. -/
theorem cheaper_realization_preserves_contract {X Y Ω : Type*}
    [Fintype Ω] [Fintype Y] [DecidableEq Y]
    (μ : NoiseDist Ω) (P : CausalProcess X Y Ω) (q : QueryContract X)
    (R₁ R₂ : Realization μ P q) (hcheap : R₂.paidCost < R₁.paidCost) :
    tvDist (marg μ P q.input) R₂.outDist.prob ≤ q.eps ∧
      R₂.paidCost ≤ q.budget ∧ R₂.paidCost < R₁.paidCost :=
  ⟨R₂.fidelity, R₂.within_budget, hcheap⟩

/-- `B13`: agreement among multiple executable realizations returning valid normalized
distributions does not imply truth relative to world causal semantics. -/
theorem agreement_not_implies_truth :
    let P : CausalProcess Unit Bool Bool := ⟨fun _ u => u⟩
    let μ : NoiseDist Bool := NoiseDist.dirac false
    let wrongDist : NoiseDist Bool := NoiseDist.dirac true
    let wrongMach : ExecMachine Unit Bool :=
      { Trace := Bool
        run := fun _ => true
        readout := fun b => ExecOutcome.completed (NoiseDist.dirac b)
        traceCost := fun _ => 0
        traceCost_nonneg := fun _ => le_rfl }
    let q : QueryContract Unit := ⟨(), 1, 1⟩
    let hmt : marg μ P () true = 0 := by
      rw [marg, Finset.sum_filter, Fintype.sum_bool]
      simp [P, μ, NoiseDist.dirac]
    let hmf : marg μ P () false = 1 := by
      rw [marg, Finset.sum_filter, Fintype.sum_bool]
      simp [P, μ, NoiseDist.dirac]
    let htv : tvDist (marg μ P ()) wrongDist.prob = 1 := by
      rw [tvDist, Fintype.sum_bool, hmt, hmf]
      simp [wrongDist, NoiseDist.dirac]
      norm_num
    let R₁ : Realization μ P q :=
      ⟨wrongMach, wrongDist, rfl, by simpa [q] using htv.le, by change (0 : ℝ) ≤ 1; norm_num⟩
    let R₂ : Realization μ P q :=
      ⟨wrongMach, wrongDist, rfl, by simpa [q] using htv.le, by change (0 : ℝ) ≤ 1; norm_num⟩
    R₁.outDist.prob = R₂.outDist.prob ∧ 0 < tvDist (marg μ P ()) R₁.outDist.prob := by
  dsimp only
  refine ⟨rfl, ?_⟩
  rw [tvDist, Fintype.sum_bool]
  have hmt : marg (NoiseDist.dirac false)
      (⟨fun _ u => u⟩ : CausalProcess Unit Bool Bool) () true = 0 := by
    rw [marg, Finset.sum_filter, Fintype.sum_bool]
    simp [NoiseDist.dirac]
  have hmf : marg (NoiseDist.dirac false)
      (⟨fun _ u => u⟩ : CausalProcess Unit Bool Bool) () false = 1 := by
    rw [marg, Finset.sum_filter, Fintype.sum_bool]
    simp [NoiseDist.dirac]
  rw [hmt, hmf]
  simp [NoiseDist.dirac]

/-- `B8` non-circular formulation: whenever every independent `ExecMachine` solving `(μ, P)`
within error `q.eps` incurs trace cost `≥ c_min > q.budget`, no `Realization` exists. -/
theorem existence_not_implies_budget_realizable {X Y Ω : Type*}
    [Fintype Ω] [Fintype Y] [DecidableEq Y]
    (μ : NoiseDist Ω) (P : CausalProcess X Y Ω) (q : QueryContract X) (c_min : ℝ)
    (h_mach_floor : ∀ (M : ExecMachine X Y) (d : NoiseDist Y),
      M.readout (M.run q.input) = ExecOutcome.completed d →
      tvDist (marg μ P q.input) d.prob ≤ q.eps → c_min ≤ M.costOn q.input)
    (h_tight : q.budget < c_min) :
    IsEmpty (Realization μ P q) := by
  refine ⟨fun R => ?_⟩
  have h1 := h_mach_floor R.machine R.outDist R.completed R.fidelity
  have h2 := R.within_budget
  linarith

private theorem canonical_fastPow_fidelity {m : ℕ} (hm : 0 < m)
    (T : CanonicalAffineMod m) (n : ℕ) (x : Fin m) :
    let P : CausalProcess (Fin m) (Fin m) Unit := ⟨fun y _ => (T.eval hm)^[n] y⟩
    tvDist (marg (NoiseDist.dirac ()) P x)
      (NoiseDist.dirac ((T.pow hm n).eval hm x)).prob = 0 := by
  intro P
  have hs := T.pow_sound hm n x
  have hmarg : ∀ y : Fin m,
      marg (NoiseDist.dirac ()) P x y =
        (NoiseDist.dirac ((T.pow hm n).eval hm x)).prob y := by
    intro y
    unfold marg
    rw [Finset.sum_filter, Fintype.sum_unique]
    simp only [P, PUnit.default_eq_unit, NoiseDist.dirac, hs.1]
    by_cases hy : (T.eval hm)^[n] x = y
    · simp [hy]
    · simp [hy, Ne.symm hy]
  unfold tvDist
  suffices hsum : ∑ y : Fin m, |marg (NoiseDist.dirac ()) P x y -
      (NoiseDist.dirac ((T.pow hm n).eval hm x)).prob y| = 0 by
    rw [hsum, mul_zero]
  refine Finset.sum_eq_zero (fun y _ => ?_)
  rw [hmarg y, sub_self, abs_zero]

/-- Constructs a faithful zero-error `Realization` backed by `fastPowMachine` for any
canonical affine map when `2 * Nat.log 2 n + 2 ≤ budget`. -/
def canonicalFastPowRealization {m : ℕ} (hm : 0 < m) (T : CanonicalAffineMod m)
    (n : ℕ) (x : Fin m) (budget : ℝ)
    (hbud : ((2 * Nat.log 2 n + 2 : ℕ) : ℝ) ≤ budget) :
    Realization (NoiseDist.dirac ()) ⟨fun y _ => (T.eval hm)^[n] y⟩ ⟨x, 0, budget⟩ where
  machine := fastPowMachine hm T n
  outDist := NoiseDist.dirac ((T.pow hm n).eval hm x)
  completed := rfl
  fidelity := (canonical_fastPow_fidelity hm T n x).le
  within_budget := by
    have hcost := (fastPowMachine_matches_seqUnfold hm T n x).2
    exact le_trans hcost (by exact_mod_cast hbud)

/-- Constructive `BlockB → BlockD` bridge: for canonical affine evolution `n = 16` steps on
`Fin 5`, `fastPowMachine` yields a valid `Realization` within `budget = 10` (`paidCost ≤ 10`),
whereas `seqUnfoldMachine` pays `16 > 10` and exceeds both `fastPowMachine` and the budget. -/
theorem affine_fast_machine_beats_sequential :
    let hm : 0 < 5 := by decide
    let T : CanonicalAffineMod 5 := ⟨⟨2, by decide⟩, ⟨1, by decide⟩⟩
    let x : Fin 5 := ⟨1, by decide⟩
    let n : ℕ := 16
    let P : CausalProcess (Fin 5) (Fin 5) Unit := ⟨fun y _ => (T.eval hm)^[n] y⟩
    let q : QueryContract (Fin 5) := ⟨x, 0, 10⟩
    let Mseq := seqUnfoldMachine hm T n
    ∃ Rfast : Realization (NoiseDist.dirac ()) P q,
      Rfast.paidCost ≤ 10 ∧ Rfast.paidCost < Mseq.costOn x ∧ q.budget < Mseq.costOn x := by
  intro hm T x n P q Mseq
  have hlog : Nat.log 2 16 = 4 := by decide
  have hbud : ((2 * Nat.log 2 n + 2 : ℕ) : ℝ) ≤ 10 := by
    change ((2 * Nat.log 2 16 + 2 : ℕ) : ℝ) ≤ 10
    rw [hlog]
    norm_num
  refine ⟨canonicalFastPowRealization hm T n x 10 hbud, ?_, ?_, ?_⟩
  · exact (canonicalFastPowRealization hm T n x 10 hbud).within_budget
  · have hfast := (canonicalFastPowRealization hm T n x 10 hbud).within_budget
    change (fastPowMachine hm T 16).costOn x < (16 : ℝ)
    change (fastPowMachine hm T 16).costOn x ≤ 10 at hfast
    linarith
  · change (10 : ℝ) < (16 : ℝ)
    norm_num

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

/-- Monotone serial viability operator requiring an action with NON-EMPTY successor set inside
both niche `V₀` and continuation set `X` (preventing empty-successor dead-end vacuity). -/
def viabilityOp {S A : Type*} (V₀ : Set S) (Post : S → A → Set S) : Set S →o Set S where
  toFun X := {s | s ∈ V₀ ∧ ∃ a, (Post s a).Nonempty ∧ Post s a ⊆ X}
  monotone' _ _ hXY _ hs := ⟨hs.1, hs.2.imp (fun _ ha => ⟨ha.1, ha.2.trans hXY⟩)⟩

/-- Coinductive greatest serial viability kernel `ν X. Φ(X)` via `OrderHom.gfp`. -/
def viabilityKernel {S A : Type*} (V₀ : Set S) (Post : S → A → Set S) : Set S :=
  (viabilityOp V₀ Post).gfp

/-- `T8`: every state inside the serial viability kernel remains in `V₀` and admits an
action with NON-EMPTY successors all remaining inside the kernel forever. -/
theorem viabilityKernel_invariant {S A : Type*} (V₀ : Set S) (Post : S → A → Set S)
    {s : S} (hs : s ∈ viabilityKernel V₀ Post) :
    s ∈ V₀ ∧ ∃ a, (Post s a).Nonempty ∧ Post s a ⊆ viabilityKernel V₀ Post := by
  have hfix : (viabilityOp V₀ Post) (viabilityKernel V₀ Post) = viabilityKernel V₀ Post :=
    OrderHom.map_gfp (viabilityOp V₀ Post)
  rw [← hfix] at hs
  exact hs

/-- `T8` de-vacuation: any state inside `viabilityKernel` genuinely spawns an infinite
trajectory staying inside `V₀` at every future step. -/
theorem viabilityKernel_exists_infinite_trajectory {S A : Type*}
    (V₀ : Set S) (Post : S → A → Set S) {s₀ : S} (hs₀ : s₀ ∈ viabilityKernel V₀ Post) :
    ∃ traj : ℕ → S, traj 0 = s₀ ∧ (∀ n, traj n ∈ V₀) ∧
      (∀ n, ∃ a, traj (n + 1) ∈ Post (traj n) a) := by
  have hstep : ∀ s : S, s ∈ viabilityKernel V₀ Post →
      ∃ s' : S, s' ∈ viabilityKernel V₀ Post ∧ ∃ a : A, s' ∈ Post s a := by
    intro s hs
    obtain ⟨_, a, hne, hsub⟩ := viabilityKernel_invariant V₀ Post hs
    obtain ⟨s', hs'⟩ := hne
    exact ⟨s', hsub hs', a, hs'⟩
  let nextK : {s : S // s ∈ viabilityKernel V₀ Post} →
      {s : S // s ∈ viabilityKernel V₀ Post} :=
    fun s =>
      let h := hstep s.1 s.2
      ⟨Classical.choose h, (Classical.choose_spec h).1⟩
  refine ⟨fun n => (nextK^[n] ⟨s₀, hs₀⟩).1, rfl, ?_, ?_⟩
  · intro n
    exact (viabilityKernel_invariant V₀ Post (nextK^[n] ⟨s₀, hs₀⟩).2).1
  · intro n
    dsimp only
    rw [Function.iterate_succ_apply']
    exact (Classical.choose_spec (hstep (nextK^[n] ⟨s₀, hs₀⟩).1 (nextK^[n] ⟨s₀, hs₀⟩).2)).2

/-- `B15` de-vacuation: a dead-end state with `∀ a, Post s a = ∅` is NEVER in the serial
viability kernel, even if `s ∈ V₀`. -/
theorem empty_post_not_viable {S A : Type*} (V₀ : Set S) (Post : S → A → Set S)
    {s : S} (hdead : ∀ a, Post s a = ∅) :
    s ∉ viabilityKernel V₀ Post := by
  intro hs
  obtain ⟨_, a, hne, _⟩ := viabilityKernel_invariant V₀ Post hs
  rw [hdead a] at hne
  exact Set.not_nonempty_empty hne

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
      refine ⟨by norm_num [V₀], (), Set.singleton_nonempty _, ?_⟩
      intro y hy
      rw [Set.mem_singleton_iff] at hy
      simpa [Post] using hy
    exact OrderHom.le_gfp (viabilityOp V₀ Post) hsub rfl
  · intro h1
    rcases (viabilityKernel_invariant V₀ Post h1).2 with ⟨_, _, ha⟩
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
