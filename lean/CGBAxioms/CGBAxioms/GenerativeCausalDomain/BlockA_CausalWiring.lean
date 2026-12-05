import CGBAxioms.GenerativeCausalDomain.Core

/-!
# Block A: Context-Wired Structural Composition & Counterfactuals (`T4`, `B5`, `B6`)

Proves composition theorems over shared exogenous noise contexts `Ω`, factorization of
marginalization under independent product noise, TV composition error bounds, and formal
separations showing:
* Observational equivalence `⊬` interventional equivalence (`B5`);
* Interventional equivalence `⊬` counterfactual equivalence (`B6`), including abductive
  counterfactual evaluation via `NoiseDist.abduct`;
* Marginalization does not commute with sequential composition over shared noise (`B6`).
-/

noncomputable section
open scoped BigOperators

namespace CGB.GenerativeCausalDomain

/-- Sequential composition of context-wired causal processes is associative. -/
theorem seqComp_assoc {X Y Z W Ω Ω_f Ω_g Ω_h : Type*}
    (p_f : Ω → Ω_f) (p_g : Ω → Ω_g) (p_h : Ω → Ω_h)
    (f : CausalProcess X Y Ω_f) (g : CausalProcess Y Z Ω_g) (h : CausalProcess Z W Ω_h) :
    CausalProcess.seqComp id p_h (CausalProcess.seqComp p_f p_g f g) h =
      CausalProcess.seqComp p_f id f (CausalProcess.seqComp p_g p_h g h) := by
  rfl

/-- Marginalization commutes with sequential composition for independent contexts. -/
theorem marg_seqComp_indep {X Y Z Ω_f Ω_g : Type*}
    [Fintype Ω_f] [Fintype Ω_g] [Fintype Y] [DecidableEq Y] [DecidableEq Z]
    (μ_f : NoiseDist Ω_f) (μ_g : NoiseDist Ω_g)
    (f : CausalProcess X Y Ω_f) (g : CausalProcess Y Z Ω_g) (x : X) (z : Z) :
    marg (μ_f.prod μ_g) (CausalProcess.seqComp Prod.fst Prod.snd f g) x z =
      kernelComp (marg μ_f f) (marg μ_g g) x z := by
  unfold marg kernelComp
  simp only [CausalProcess.seqComp, NoiseDist.prod]
  calc
    ∑ w ∈ Finset.univ.filter (fun w : Ω_f × Ω_g => g.eval (f.eval x w.1) w.2 = z),
        μ_f.prob w.1 * μ_g.prob w.2
        = ∑ w : Ω_f × Ω_g,
            if g.eval (f.eval x w.1) w.2 = z then μ_f.prob w.1 * μ_g.prob w.2 else 0 := by
          rw [Finset.sum_filter]
    _ = ∑ ω₁ : Ω_f, ∑ ω₂ : Ω_g,
          if g.eval (f.eval x ω₁) ω₂ = z then μ_f.prob ω₁ * μ_g.prob ω₂ else 0 :=
        Fintype.sum_prod_type _
    _ = ∑ ω₁ : Ω_f, μ_f.prob ω₁ *
          (∑ ω₂ ∈ Finset.univ.filter (fun ω₂ => g.eval (f.eval x ω₁) ω₂ = z), μ_g.prob ω₂) := by
          refine Finset.sum_congr rfl (fun ω₁ _ => ?_)
          rw [Finset.mul_sum, Finset.sum_filter]
    _ = ∑ y : Y, ∑ ω₁ ∈ Finset.univ.filter (fun ω₁ => f.eval x ω₁ = y),
          μ_f.prob ω₁ * (∑ ω₂ ∈ Finset.univ.filter (fun ω₂ => g.eval (f.eval x ω₁) ω₂ = z),
            μ_g.prob ω₂) := by
          rw [Finset.sum_fiberwise_eq_sum_filter (Finset.univ : Finset Ω_f)
            (Finset.univ : Finset Y) (fun ω₁ => f.eval x ω₁)]
          simp only [Finset.mem_univ, Finset.filter_true]
    _ = ∑ y : Y, (∑ ω₁ ∈ Finset.univ.filter (fun ω₁ => f.eval x ω₁ = y), μ_f.prob ω₁) *
          (∑ ω₂ ∈ Finset.univ.filter (fun ω₂ => g.eval y ω₂ = z), μ_g.prob ω₂) := by
          refine Finset.sum_congr rfl (fun y _ => ?_)
          rw [Finset.sum_mul]
          refine Finset.sum_congr rfl (fun ω₁ hω₁ => ?_)
          have hy : f.eval x ω₁ = y := (Finset.mem_filter.mp hω₁).2
          rw [hy]

/-- Compositional TV error bound: `tvDist (Kf ⋆ Kg) (Kf_hat ⋆ Kg_hat) ≤ e_f + e_g`. -/
theorem tv_comp_error_bound {X Y Z : Type*} [Fintype Y] [Fintype Z]
    (Kf Kf_hat : X → Y → ℝ) (Kg Kg_hat : Y → Z → ℝ) (e_f e_g : ℝ) (x : X)
    (hKg_nonneg : ∀ y z, 0 ≤ Kg y z) (hKg_sum : ∀ y, ∑ z : Z, Kg y z = 1)
    (hKf_hat_nonneg : ∀ y, 0 ≤ Kf_hat x y) (hKf_hat_sum : ∑ y : Y, Kf_hat x y = 1)
    (hf_err : tvDist (Kf x) (Kf_hat x) ≤ e_f)
    (hg_err : ∀ y, tvDist (Kg y) (Kg_hat y) ≤ e_g) :
    tvDist (kernelComp Kf Kg x) (kernelComp Kf_hat Kg_hat x) ≤ e_f + e_g := by
  have h1 : tvDist (kernelComp Kf Kg x) (kernelComp Kf_hat Kg x) ≤ e_f := by
    have hcontr := tvDist_kernel_contraction (Kf x) (Kf_hat x) Kg hKg_nonneg hKg_sum
    exact le_trans hcontr hf_err
  have h2 : tvDist (kernelComp Kf_hat Kg x) (kernelComp Kf_hat Kg_hat x) ≤ e_g := by
    unfold tvDist kernelComp
    calc
      (1 / 2 : ℝ) * ∑ z : Z, |(∑ y : Y, Kf_hat x y * Kg y z) - (∑ y : Y, Kf_hat x y * Kg_hat y z)|
          = (1 / 2 : ℝ) * ∑ z : Z, |∑ y : Y, Kf_hat x y * (Kg y z - Kg_hat y z)| := by
            refine congrArg ((1 / 2 : ℝ) * ·) (Finset.sum_congr rfl (fun z _ => ?_))
            rw [← Finset.sum_sub_distrib]
            refine congrArg abs (Finset.sum_congr rfl (fun y _ => ?_))
            ring
      _ ≤ (1 / 2 : ℝ) * ∑ z : Z, ∑ y : Y, |Kf_hat x y * (Kg y z - Kg_hat y z)| := by
            refine mul_le_mul_of_nonneg_left
              (Finset.sum_le_sum (fun z _ => Finset.abs_sum_le_sum_abs _ _)) (by norm_num)
      _ = ∑ y : Y, Kf_hat x y * ((1 / 2 : ℝ) * ∑ z : Z, |Kg y z - Kg_hat y z|) := by
            rw [Finset.sum_comm]
            simp_rw [Finset.mul_sum]
            refine Finset.sum_congr rfl (fun y _ => Finset.sum_congr rfl (fun z _ => ?_))
            rw [abs_mul, abs_of_nonneg (hKf_hat_nonneg y)]
            ring
      _ ≤ ∑ y : Y, Kf_hat x y * e_g :=
            Finset.sum_le_sum (fun y _ =>
              mul_le_mul_of_nonneg_left (hg_err y) (hKf_hat_nonneg y))
      _ = e_g := by
            rw [← Finset.sum_mul (f := fun y => Kf_hat x y), hKf_hat_sum, one_mul]
  exact le_trans (tvDist_triangle _ (kernelComp Kf_hat Kg x) _) (add_le_add h1 h2)

private theorem bool_filter_sum (p : Bool → Prop) [DecidablePred p] (f : Bool → ℝ) :
    (∑ ω : Bool with p ω, f ω) =
      (if p true then f true else 0) + (if p false then f false else 0) := by
  rw [Finset.sum_filter, Fintype.sum_bool]

/-- Two-variable structural causal model `X ← fX(Ω)`, `Y ← fY(X, Ω)`. -/
structure TwoVarSCM (X Y Ω : Type*) where
  /-- Structural equation generating `X` from exogenous context `Ω`. -/
  fX : Ω → X
  /-- Structural equation generating `Y` from `X` and exogenous context `Ω`. -/
  fY : X → Ω → Y

namespace TwoVarSCM

/-- Observational joint process `(X, Y)` derived from structural causal model `M`. -/
def obsProcess {X Y Ω : Type*} (M : TwoVarSCM X Y Ω) : CausalProcess Unit (X × Y) Ω where
  eval _ ω :=
    let x := M.fX ω
    (x, M.fY x ω)

/-- Mechanism replacement `do(X = x₀)` inside structural causal model `M`. -/
def interveneX {X Y Ω : Type*} (M : TwoVarSCM X Y Ω) (x₀ : X) : TwoVarSCM X Y Ω where
  fX _ := x₀
  fY := M.fY

/-- Interventional process `x₀ ↦ Y | do(X = x₀)` derived via `interveneX`. -/
def doYProcess {X Y Ω : Type*} (M : TwoVarSCM X Y Ω) : CausalProcess X Y Ω where
  eval x₀ ω := ((M.interveneX x₀).obsProcess.eval () ω).2

end TwoVarSCM

/-- `B5` counterexample: direct-cause SCM `(X=U, Y=X)` and common-cause SCM `(X=U, Y=U)`
derive identical `obsProcess` joint distributions while diverging strictly under unified
mechanism-replacement `doYProcess`. -/
theorem obs_eq_not_implies_do_eq :
    let scmDirect : TwoVarSCM Bool Bool Bool := ⟨fun u => u, fun x _ => x⟩
    let scmCommon : TwoVarSCM Bool Bool Bool := ⟨fun u => u, fun _ u => u⟩
    (∀ xy, marg NoiseDist.uniformBool scmDirect.obsProcess () xy =
      marg NoiseDist.uniformBool scmCommon.obsProcess () xy) ∧
      marg NoiseDist.uniformBool scmDirect.doYProcess false true ≠
        marg NoiseDist.uniformBool scmCommon.doYProcess false true := by
  refine ⟨fun _ => rfl, ?_⟩
  have h1 : marg NoiseDist.uniformBool
      (TwoVarSCM.doYProcess (⟨fun u => u, fun x _ => x⟩ : TwoVarSCM Bool Bool Bool))
      false true = 0 := by
    rw [marg, bool_filter_sum]
    simp [TwoVarSCM.doYProcess, TwoVarSCM.interveneX, TwoVarSCM.obsProcess]
  have h2 : marg NoiseDist.uniformBool
      (TwoVarSCM.doYProcess (⟨fun u => u, fun _ u => u⟩ : TwoVarSCM Bool Bool Bool))
      false true = (1 / 2 : ℝ) := by
    rw [marg, bool_filter_sum]
    simp [TwoVarSCM.doYProcess, TwoVarSCM.interveneX, TwoVarSCM.obsProcess, NoiseDist.uniformBool]
  rw [h1, h2]
  norm_num

/-- `B6` counterexample: `F₁(a, u) = u` and `F₂(a, u) = xor a u` agree on all interventional
marginals `P(Y | do(a))` yet strictly differ in twin-action counterfactual joint behavior and
in Bayes-abducted counterfactual `P(Y_{true} = true | a = false, Y = false)`. -/
theorem do_eq_not_implies_cf_eq :
    let F1 : CausalProcess Bool Bool Bool := ⟨fun _ u => u⟩
    let F2 : CausalProcess Bool Bool Bool := ⟨fun a u => xor a u⟩
    let twin1 : CausalProcess (Bool × Bool) (Bool × Bool) Bool := CausalProcess.parComp id id F1 F1
    let twin2 : CausalProcess (Bool × Bool) (Bool × Bool) Bool := CausalProcess.parComp id id F2 F2
    let E1 : Bool → Prop := fun u => F1.eval false u = false
    let E2 : Bool → Prop := fun u => F2.eval false u = false
    (∀ a y, marg NoiseDist.uniformBool F1 a y = marg NoiseDist.uniformBool F2 a y) ∧
      marg NoiseDist.uniformBool twin1 (false, true) (false, true) ≠
        marg NoiseDist.uniformBool twin2 (false, true) (false, true) ∧
      ∃ (h1 : 0 < NoiseDist.uniformBool.eventProb E1)
        (h2 : 0 < NoiseDist.uniformBool.eventProb E2),
        marg (NoiseDist.uniformBool.abduct E1 h1) F1 true true ≠
          marg (NoiseDist.uniformBool.abduct E2 h2) F2 true true := by
  dsimp only
  refine ⟨?_, ?_, ?_⟩
  · intro a y
    cases a <;> cases y <;>
      · rw [marg, marg, bool_filter_sum, bool_filter_sum]
        simp [NoiseDist.uniformBool]
  · have h1 : marg NoiseDist.uniformBool
        (CausalProcess.parComp id id (⟨fun _ u => u⟩ : CausalProcess Bool Bool Bool)
          ⟨fun _ u => u⟩) (false, true) (false, true) = 0 := by
      rw [marg, bool_filter_sum]
      simp [CausalProcess.parComp]
    have h2 : marg NoiseDist.uniformBool
        (CausalProcess.parComp id id (⟨fun a u => xor a u⟩ : CausalProcess Bool Bool Bool)
          ⟨fun a u => xor a u⟩) (false, true) (false, true) = (1 / 2 : ℝ) := by
      rw [marg, bool_filter_sum]
      simp [CausalProcess.parComp, NoiseDist.uniformBool]
    rw [h1, h2]
    norm_num
  · have h1 : 0 < NoiseDist.uniformBool.eventProb (fun u : Bool => u = false) := by
      rw [NoiseDist.eventProb, bool_filter_sum]
      simp [NoiseDist.uniformBool]
    have h2 : 0 < NoiseDist.uniformBool.eventProb (fun u : Bool => xor false u = false) := by
      rw [NoiseDist.eventProb, bool_filter_sum]
      simp [NoiseDist.uniformBool]
    refine ⟨h1, h2, ?_⟩
    have hm1 : marg (NoiseDist.uniformBool.abduct (fun u : Bool => u = false) h1)
        (⟨fun _ u => u⟩ : CausalProcess Bool Bool Bool) true true = 0 := by
      rw [marg, bool_filter_sum]
      simp [NoiseDist.abduct]
    have hm2 : marg (NoiseDist.uniformBool.abduct (fun u : Bool => xor false u = false) h2)
        (⟨fun a u => xor a u⟩ : CausalProcess Bool Bool Bool) true true = 1 := by
      rw [marg, bool_filter_sum]
      simp only [NoiseDist.abduct, NoiseDist.eventProb]
      rw [bool_filter_sum]
      simp [NoiseDist.uniformBool]
    rw [hm1, hm2]
    norm_num

/-- Marginalization fails to commute with sequential composition when processes share noise. -/
theorem marg_not_commute_shared_noise :
    let f : CausalProcess Unit Bool Bool := ⟨fun _ u => u⟩
    let g : CausalProcess Bool Bool Bool := ⟨fun y u => xor y u⟩
    marg NoiseDist.uniformBool (CausalProcess.seqComp id id f g) () false ≠
      kernelComp (marg NoiseDist.uniformBool f) (marg NoiseDist.uniformBool g) () false := by
  dsimp only
  have h1 : marg NoiseDist.uniformBool
      (CausalProcess.seqComp id id (⟨fun _ u => u⟩ : CausalProcess Unit Bool Bool)
        ⟨fun y u => xor y u⟩) () false = 1 := by
    rw [marg, bool_filter_sum]
    simp [CausalProcess.seqComp, NoiseDist.uniformBool]
    norm_num
  have h2 : kernelComp
      (marg NoiseDist.uniformBool (⟨fun _ u => u⟩ : CausalProcess Unit Bool Bool))
      (marg NoiseDist.uniformBool (⟨fun y u => xor y u⟩ : CausalProcess Bool Bool Bool))
      () false = (1 / 2 : ℝ) := by
    simp only [kernelComp, Fintype.sum_bool, marg]
    rw [bool_filter_sum, bool_filter_sum, bool_filter_sum, bool_filter_sum]
    simp [NoiseDist.uniformBool]
    norm_num
  rw [h1, h2]
  norm_num

end CGB.GenerativeCausalDomain
