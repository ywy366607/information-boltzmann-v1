import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Order.OmegaCompletePartialOrder
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Shared Semantic Core for Open Higher-Order Generative Causal Domain Theory

All four proof blocks (`BlockA_CausalWiring`, `BlockB_TimeCompression`,
`BlockC_GluingAndRevision`, `BlockD_RealizationAndLifeBridge`) import this single module
so that processes, exogenous noise contexts, marginalizations, TV fidelity metrics,
query contracts, realizations, and ωCPO embedding–projection interfaces share one
canonical set of definitions.
-/

noncomputable section
open scoped BigOperators

namespace CGB.GenerativeCausalDomain

/-- Finite discrete probability distribution over an exogenous noise space `Ω`. -/
structure NoiseDist (Ω : Type*) [Fintype Ω] where
  /-- Probability mass assigned to each exogenous configuration `ω`. -/
  prob : Ω → ℝ
  /-- Nonnegativity of probability weights. -/
  nonneg : ∀ ω, 0 ≤ prob ω
  /-- Total probability mass sums to `1`. -/
  sum_one : ∑ ω, prob ω = 1

namespace NoiseDist

/-- Dirac point-mass distribution concentrated at `ω₀`. -/
def dirac {Ω : Type*} [Fintype Ω] [DecidableEq Ω] (ω₀ : Ω) : NoiseDist Ω where
  prob ω := if ω = ω₀ then 1 else 0
  nonneg ω := by split_ifs <;> norm_num
  sum_one := by simp

/-- Fair Bernoulli distribution over `Bool`. -/
def uniformBool : NoiseDist Bool where
  prob _ := (1 / 2 : ℝ)
  nonneg _ := by norm_num
  sum_one := by norm_num

/-- Independent product distribution over `Ω₁ × Ω₂`. -/
def prod {Ω₁ Ω₂ : Type*} [Fintype Ω₁] [Fintype Ω₂]
    (μ₁ : NoiseDist Ω₁) (μ₂ : NoiseDist Ω₂) : NoiseDist (Ω₁ × Ω₂) where
  prob w := μ₁.prob w.1 * μ₂.prob w.2
  nonneg w := mul_nonneg (μ₁.nonneg w.1) (μ₂.nonneg w.2)
  sum_one := by
    rw [Fintype.sum_prod_type]
    simp_rw [← Finset.mul_sum, μ₂.sum_one, mul_one, μ₁.sum_one]

/-- Probability of a decidable exogenous event `E` under `μ`. -/
def eventProb {Ω : Type*} [Fintype Ω] (μ : NoiseDist Ω)
    (E : Ω → Prop) [DecidablePred E] : ℝ :=
  ∑ ω with E ω, μ.prob ω

/-- Exact Bayes abduction `μ(· | E)` given positive event probability `0 < μ.eventProb E`. -/
def abduct {Ω : Type*} [Fintype Ω] (μ : NoiseDist Ω) (E : Ω → Prop) [DecidablePred E]
    (hpos : 0 < μ.eventProb E) : NoiseDist Ω where
  prob ω := if E ω then μ.prob ω / μ.eventProb E else 0
  nonneg ω := by
    split_ifs
    · exact div_nonneg (μ.nonneg ω) hpos.le
    · exact le_rfl
  sum_one := by
    have hfilt : (∑ ω : Ω, if E ω then μ.prob ω / μ.eventProb E else 0) =
        ∑ ω ∈ Finset.univ.filter E, μ.prob ω / μ.eventProb E := by
      rw [Finset.sum_filter]
    rw [hfilt]
    simp_rw [div_eq_mul_inv, ← Finset.sum_mul]
    exact mul_inv_cancel₀ hpos.ne'

end NoiseDist

/-- Structural causal process parameterized by an explicit exogenous context space `Ω`. -/
structure CausalProcess (X Y Ω : Type*) where
  /-- Deterministic mechanism evaluating input `x` and exogenous configuration `ω`. -/
  eval : X → Ω → Y

/-- Open causal interaction process mapping `(state, action)` and noise to `(obs, nextState)`. -/
abbrev OpenProcess (S A O Ω : Type*) := CausalProcess (S × A) (O × S) Ω

namespace CausalProcess

/-- Identity-preserving sequential composition over shared context `Ω` via `p_f, p_g`. -/
def seqComp {X Y Z Ω Ω_f Ω_g : Type*}
    (p_f : Ω → Ω_f) (p_g : Ω → Ω_g)
    (f : CausalProcess X Y Ω_f) (g : CausalProcess Y Z Ω_g) : CausalProcess X Z Ω where
  eval x ω := g.eval (f.eval x (p_f ω)) (p_g ω)

/-- Identity-preserving parallel composition over shared context `Ω` via `p_f, p_g`. -/
def parComp {X X' Y Y' Ω Ω_f Ω_g : Type*}
    (p_f : Ω → Ω_f) (p_g : Ω → Ω_g)
    (f : CausalProcess X Y Ω_f) (g : CausalProcess X' Y' Ω_g) :
    CausalProcess (X × X') (Y × Y') Ω where
  eval xx' ω := (f.eval xx'.1 (p_f ω), g.eval xx'.2 (p_g ω))

/-- Embeds a structural causal process as a total map into the flat `Part Y` ωCPO domain. -/
def toPartMap {X Y Ω : Type*} (P : CausalProcess X Y Ω) : (X × Ω) → Part Y :=
  fun xw => Part.some (P.eval xw.1 xw.2)

end CausalProcess

/-- Marginalized Markov kernel induced as an observation of a structural process `(μ, f)`. -/
def marg {X Y Ω : Type*} [Fintype Ω] [DecidableEq Y]
    (μ : NoiseDist Ω) (f : CausalProcess X Y Ω) (x : X) (y : Y) : ℝ :=
  ∑ ω with f.eval x ω = y, μ.prob ω

/-- Nonnegativity of marginalized output probabilities. -/
theorem marg_nonneg {X Y Ω : Type*} [Fintype Ω] [DecidableEq Y]
    (μ : NoiseDist Ω) (f : CausalProcess X Y Ω) (x : X) (y : Y) :
    0 ≤ marg μ f x y :=
  Finset.sum_nonneg (fun ω _ => μ.nonneg ω)

/-- Marginalized output probabilities over `Y` sum to `1` for every input `x`. -/
theorem marg_sum_one {X Y Ω : Type*} [Fintype Ω] [Fintype Y] [DecidableEq Y]
    (μ : NoiseDist Ω) (f : CausalProcess X Y Ω) (x : X) :
    ∑ y : Y, marg μ f x y = 1 := by
  unfold marg
  rw [Finset.sum_fiberwise_eq_sum_filter (Finset.univ : Finset Ω) (Finset.univ : Finset Y)
    (fun ω => f.eval x ω) μ.prob]
  simp only [Finset.mem_univ, Finset.filter_true]
  exact μ.sum_one

/-- Kleisli composition of finite Markov kernels. -/
def kernelComp {X Y Z : Type*} [Fintype Y]
    (Kf : X → Y → ℝ) (Kg : Y → Z → ℝ) (x : X) (z : Z) : ℝ :=
  ∑ y : Y, Kf x y * Kg y z

/-- Total-variation distance between two weight functions on a finite output space `Y`. -/
def tvDist {Y : Type*} [Fintype Y] (p q : Y → ℝ) : ℝ :=
  (1 / 2 : ℝ) * ∑ y : Y, |p y - q y|

/-- Total-variation distance is always nonnegative. -/
theorem tvDist_nonneg {Y : Type*} [Fintype Y] (p q : Y → ℝ) : 0 ≤ tvDist p q :=
  mul_nonneg (by norm_num) (Finset.sum_nonneg (fun y _ => abs_nonneg _))

/-- Total-variation distance from a distribution to itself is zero. -/
theorem tvDist_self {Y : Type*} [Fintype Y] (p : Y → ℝ) : tvDist p p = 0 := by
  simp [tvDist]

/-- Triangle inequality for total-variation distance. -/
theorem tvDist_triangle {Y : Type*} [Fintype Y] (p q r : Y → ℝ) :
    tvDist p r ≤ tvDist p q + tvDist q r := by
  unfold tvDist
  rw [← mul_add]
  refine mul_le_mul_of_nonneg_left ?_ (by norm_num)
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_le_sum (fun y _ => ?_)
  have h : p y - r y = (p y - q y) + (q y - r y) := by ring
  rw [h]
  exact abs_add_le _ _

/-- Data-processing contraction inequality for TV distance under any Markov kernel `K`. -/
theorem tvDist_kernel_contraction {Y Z : Type*} [Fintype Y] [Fintype Z]
    (p q : Y → ℝ) (K : Y → Z → ℝ)
    (hK_nonneg : ∀ y z, 0 ≤ K y z) (hK_sum : ∀ y, ∑ z : Z, K y z = 1) :
    tvDist (fun z => ∑ y : Y, p y * K y z) (fun z => ∑ y : Y, q y * K y z) ≤ tvDist p q := by
  unfold tvDist
  refine mul_le_mul_of_nonneg_left ?_ (by norm_num)
  calc
    ∑ z : Z, |(∑ y : Y, p y * K y z) - (∑ y : Y, q y * K y z)|
        = ∑ z : Z, |∑ y : Y, (p y - q y) * K y z| := by
          refine Finset.sum_congr rfl (fun z _ => ?_)
          rw [← Finset.sum_sub_distrib]
          refine congrArg abs (Finset.sum_congr rfl (fun y _ => ?_))
          ring
    _ ≤ ∑ z : Z, ∑ y : Y, |(p y - q y) * K y z| :=
        Finset.sum_le_sum (fun z _ => Finset.abs_sum_le_sum_abs _ _)
    _ = ∑ y : Y, ∑ z : Z, |p y - q y| * K y z := by
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl (fun y _ => Finset.sum_congr rfl (fun z _ => ?_))
        rw [abs_mul, abs_of_nonneg (hK_nonneg y z)]
    _ = ∑ y : Y, |p y - q y| * ∑ z : Z, K y z := by
        refine Finset.sum_congr rfl (fun y _ => ?_)
        rw [← Finset.mul_sum]
    _ = ∑ y : Y, |p y - q y| := by
        refine Finset.sum_congr rfl (fun y _ => ?_)
        rw [hK_sum y, mul_one]

/-- Query contract specifying input `x`, allowed TV error `eps`, and resource budget `budget`. -/
structure QueryContract (X : Type*) where
  /-- Target condition/input to evaluate. -/
  input : X
  /-- Maximum admissible TV error relative to semantic truth. -/
  eps : ℝ
  /-- Maximum admissible resource cost. -/
  budget : ℝ

/-- Causal query contract additionally carrying an explicit input intervention map. -/
structure CausalQueryContract (X : Type*) extends QueryContract X where
  /-- Explicit intervention transformation applied to the query target (`id` for observation). -/
  intervene : X → X := id

/-- Outcome emitted by an abstract execution machine over finite output space `Y`. -/
inductive ExecOutcome (Y : Type*) [Fintype Y]
  /-- Machine halted cleanly and emitted a valid normalized `NoiseDist Y`. -/
  | completed (dist : NoiseDist Y)
  /-- Machine exhausted its resource budget before completing. -/
  | exhausted
  /-- Machine abstained / judged the query undecidable within bounds. -/
  | abstained

/-- Independent execution machine separating execution trace & cost from semantics. -/
structure ExecMachine (X Y : Type*) [Fintype Y] where
  /-- Concrete execution trace type. -/
  Trace : Type
  /-- Runs the machine on input `x` to produce an execution trace. -/
  run : X → Trace
  /-- Reads out a valid completed probability distribution or partial termination status. -/
  readout : Trace → ExecOutcome Y
  /-- Nonnegative resource cost charged to each execution trace. -/
  traceCost : Trace → ℝ
  /-- All trace costs are nonnegative. -/
  traceCost_nonneg : ∀ t, 0 ≤ traceCost t

/-- Resource cost incurred by running execution machine `M` on input `x`. -/
def ExecMachine.costOn {X Y : Type*} [Fintype Y] (M : ExecMachine X Y) (x : X) : ℝ :=
  M.traceCost (M.run x)

/-- Concrete finite realization backed by an independent `ExecMachine` and a valid
normalized distribution `outDist : NoiseDist Y`. -/
structure Realization {X Y Ω : Type*} [Fintype Ω] [Fintype Y] [DecidableEq Y]
    (μ : NoiseDist Ω) (P : CausalProcess X Y Ω) (q : QueryContract X) where
  /-- Executable machine realizing this query. -/
  machine : ExecMachine X Y
  /-- Normalized valid output distribution produced by the machine trace. -/
  outDist : NoiseDist Y
  /-- Proof that the machine halted cleanly with `outDist` on `q.input`. -/
  completed : machine.readout (machine.run q.input) = ExecOutcome.completed outDist
  /-- TV distance from true marginalized causal semantics does not exceed `q.eps`. -/
  fidelity : tvDist (marg μ P q.input) outDist.prob ≤ q.eps
  /-- Machine execution trace cost fits within contract budget `q.budget`. -/
  within_budget : machine.costOn q.input ≤ q.budget

/-- Paid execution cost of a realization derived directly from its machine trace. -/
def Realization.paidCost {X Y Ω : Type*} [Fintype Ω] [Fintype Y] [DecidableEq Y]
    {μ : NoiseDist Ω} {P : CausalProcess X Y Ω} {q : QueryContract X}
    (R : Realization μ P q) : ℝ :=
  R.machine.costOn q.input

/-- Paid execution cost is always nonnegative. -/
theorem Realization.paidCost_nonneg {X Y Ω : Type*} [Fintype Ω] [Fintype Y] [DecidableEq Y]
    {μ : NoiseDist Ω} {P : CausalProcess X Y Ω} {q : QueryContract X}
    (R : Realization μ P q) : 0 ≤ R.paidCost :=
  R.machine.traceCost_nonneg _

/-- Embedding–projection pair between ω-complete partial orders (upper `T1/T2` interface). -/
structure EPPair (α β : Type*) [OmegaCompletePartialOrder α] [OmegaCompletePartialOrder β] where
  /-- Scott-continuous embedding from coarser domain `α` into finer domain `β`. -/
  e : OmegaCompletePartialOrder.ContinuousHom α β
  /-- Scott-continuous projection from finer domain `β` back to coarser domain `α`. -/
  p : OmegaCompletePartialOrder.ContinuousHom β α
  /-- Embedding then projecting recovers coarse objects identically. -/
  retract : ∀ x, p (e x) = x
  /-- Projecting then embedding yields an information-deflated approximation. -/
  deflate : ∀ y, e (p y) ≤ y

namespace EPPair

/-- Identity embedding–projection pair on any ωCPO. -/
def id (α : Type*) [OmegaCompletePartialOrder α] : EPPair α α where
  e := OmegaCompletePartialOrder.ContinuousHom.id
  p := OmegaCompletePartialOrder.ContinuousHom.id
  retract _ := rfl
  deflate _ := le_rfl

/-- Composition of two compatible embedding–projection pairs. -/
def comp {α β γ : Type*} [OmegaCompletePartialOrder α] [OmegaCompletePartialOrder β]
    [OmegaCompletePartialOrder γ] (f : EPPair α β) (g : EPPair β γ) : EPPair α γ where
  e := g.e.comp f.e
  p := f.p.comp g.p
  retract x := by
    change f.p (g.p (g.e (f.e x))) = x
    rw [g.retract, f.retract]
  deflate z := by
    change g.e (f.e (f.p (g.p z))) ≤ z
    exact le_trans (g.e.monotone (f.deflate (g.p z))) (g.deflate z)

end EPPair

end CGB.GenerativeCausalDomain
