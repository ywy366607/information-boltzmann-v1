import CGBAxioms.GenerativeCausalDomain.V1C_OmegaQBSAndCertifiedExec
import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Data.ZMod.Defs

/-!
# V1D: Unified Change Algebra, Generalized Learning Dynamics & V1C Closure

This module implements **Step 1D** of the Open Generative Causal Domain program:
1. **Change Actions & Typed Change Systems**: unifying continuous, discrete, hybrid,
   non-commutative, and irreversible updates (`ChangeAction`, `TypedChangeSystem`).
2. **Change Derivatives & Chain Rule**: incremental/non-differentiable sensitivity
   (`ChangeDeriv`, `ChangeDeriv.comp`, `eval_change_law`, `metaChangeAction`),
   finite-difference discrete FTC (`discrete_ftc`), and exact Boolean joint change
   vs marginal superposition failure (`bool_and_exact_joint_change`,
   `joint_change_not_sum_of_marginals`).
3. **Value Pullback & Variational Learning**: contravariant credit assignment
   (`pullbackCredit_comp`), exact quadratic variational derivation of gradient
   descent (`variational_step_recovers_gd`), and finite discrete variational minimum
   existence (`discrete_variational_exists_min`).
4. **Discrete Exterior Calculus & Noncommutative Holonomy**: cochain complexes
   `d0`, `d1`, exact `d1 (d0 φ) = 0`, cohomological obstruction
   (`nonzero_d1_no_potential`), and consistent noncommutative holonomy
   (`noncomm_world_consistent_nonzero_commutator`).
5. **Change Compression**: `processChangeAction` and `O(N)` full recompute vs
   `O(1)` incremental update via `OpStepMachine` (`incModSum_beats_fullModSum`).
6. **Closure of Three Remaining `V1C` Gaps + `OmegaQBSChangeAction`**:
   - Kleisli monad laws for `OmegaQBS.liftPart` (`partUnitHom`, `partExtendHom`,
     `partExtend_unit_left`, `partExtend_unit_right`, `partExtend_assoc`).
   - Input-access-restricted execution machine closing the `initState` free-oracle
     loophole (`InputRestrictedMachine`, `inputRestricted_zero_reads_constant`).
   - Factual-abducted counterfactual realization `P(Y_{a'} | Y_a = y)`
     (`CfAbductRealization`, `do_realization_not_implies_abduct_cf_realization`).
   - Compatibility of change actions with `OmegaQBS` (`OmegaQBSChangeAction`).
-/

namespace CGB.GenerativeCausalDomain

open scoped BigOperators
open OmegaCompletePartialOrder

section ChangeActionCore

/-- Generalized change action `a ⊕ δa` with zero change and sequential composition.
Does not assume commutativity or invertibility of changes. -/
structure ChangeAction (A : Type*) (ΔA : Type*) where
  zero : ΔA
  comp : ΔA → ΔA → ΔA
  act : A → ΔA → A
  act_zero : ∀ a : A, act a zero = a
  act_comp : ∀ (a : A) (δ₁ δ₂ : ΔA), act a (comp δ₁ δ₂) = act (act a δ₁) δ₂
  zero_comp : ∀ δ : ΔA, comp zero δ = δ
  comp_zero : ∀ δ : ΔA, comp δ zero = δ
  comp_assoc : ∀ δ₁ δ₂ δ₃ : ΔA, comp (comp δ₁ δ₂) δ₃ = comp δ₁ (comp δ₂ δ₃)

/-- Continuous real additive change action `(ℝ, ℝ)`. -/
def ChangeAction.continuousReal : ChangeAction ℝ ℝ where
  zero := 0
  comp := (· + ·)
  act := (· + ·)
  act_zero := add_zero
  act_comp := fun a δ₁ δ₂ => (add_assoc a δ₁ δ₂).symm
  zero_comp := zero_add
  comp_zero := add_zero
  comp_assoc := add_assoc

/-- Discrete Boolean XOR change action `(Bool, Bool)`. -/
def ChangeAction.discreteXor : ChangeAction Bool Bool where
  zero := false
  comp := xor
  act := xor
  act_zero := by intro a; cases a <;> rfl
  act_comp := by intro a d₁ d₂; cases a <;> cases d₁ <;> cases d₂ <;> rfl
  zero_comp := by intro d; cases d <;> rfl
  comp_zero := by intro d; cases d <;> rfl
  comp_assoc := by intro d₁ d₂ d₃; cases d₁ <;> cases d₂ <;> cases d₃ <;> rfl

/-- Product (hybrid) change action combining two heterogeneous change spaces. -/
def ChangeAction.hybridProd {A ΔA B ΔB : Type*}
    (cA : ChangeAction A ΔA) (cB : ChangeAction B ΔB) :
    ChangeAction (A × B) (ΔA × ΔB) where
  zero := (cA.zero, cB.zero)
  comp := fun d₁ d₂ => (cA.comp d₁.1 d₂.1, cB.comp d₁.2 d₂.2)
  act := fun p d => (cA.act p.1 d.1, cB.act p.2 d.2)
  act_zero := fun p => Prod.ext (cA.act_zero p.1) (cB.act_zero p.2)
  act_comp := fun p d₁ d₂ =>
    Prod.ext (cA.act_comp p.1 d₁.1 d₂.1) (cB.act_comp p.2 d₁.2 d₂.2)
  zero_comp := fun d => Prod.ext (cA.zero_comp d.1) (cB.zero_comp d.2)
  comp_zero := fun d => Prod.ext (cA.comp_zero d.1) (cB.comp_zero d.2)
  comp_assoc := fun d₁ d₂ d₃ =>
    Prod.ext (cA.comp_assoc d₁.1 d₂.1 d₃.1) (cB.comp_assoc d₁.2 d₂.2 d₃.2)

/-- Non-commutative affine change action on `ℝ`, where `δ = (scale, shift)` acts
by `x ↦ scale * x + shift`, and `comp d₁ d₂` applies `d₁` then `d₂`. -/
def ChangeAction.noncommAffine : ChangeAction ℝ (ℝ × ℝ) where
  zero := (1, 0)
  comp := fun d₁ d₂ => (d₂.1 * d₁.1, d₂.1 * d₁.2 + d₂.2)
  act := fun x d => d.1 * x + d.2
  act_zero := fun x => by ring
  act_comp := fun x d₁ d₂ => by dsimp; ring
  zero_comp := fun d => by ext <;> dsimp <;> ring
  comp_zero := fun d => by ext <;> dsimp <;> ring
  comp_assoc := fun d₁ d₂ d₃ => by ext <;> dsimp <;> ring

theorem noncommAffine_not_comm :
    ∃ d₁ d₂ : ℝ × ℝ,
      ChangeAction.noncommAffine.comp d₁ d₂ ≠ ChangeAction.noncommAffine.comp d₂ d₁ := by
  refine ⟨(2, 0), (1, 1), ?_⟩
  intro h
  have h2 := congrArg Prod.snd h
  dsimp [ChangeAction.noncommAffine] at h2
  norm_num at h2

/-- Irreversible overwrite change action: `none` is no-op (`zero`), `some v` sets state
to `v` regardless of prior state. -/
def ChangeAction.irreversibleOverwrite (A : Type*) : ChangeAction A (Option A) where
  zero := none
  comp := fun d₁ d₂ => match d₂ with | none => d₁ | some v => some v
  act := fun a d => match d with | none => a | some v => v
  act_zero := fun _ => rfl
  act_comp := by
    intro a d₁ d₂
    cases d₂ <;> rfl
  zero_comp := by
    intro d
    cases d <;> rfl
  comp_zero := fun _ => rfl
  comp_assoc := by
    intro d₁ d₂ d₃
    cases d₃ <;> rfl

theorem irreversibleOverwrite_no_inverse :
    ¬ ∃ δ : Option Bool, ∀ a : Bool,
      (ChangeAction.irreversibleOverwrite Bool).act
        ((ChangeAction.irreversibleOverwrite Bool).act a (some true)) δ = a := by
  rintro ⟨δ, h⟩
  cases δ with
  | none =>
    have hfalse := h false
    simp [ChangeAction.irreversibleOverwrite] at hfalse
  | some b =>
    cases b
    · have htrue := h true
      simp [ChangeAction.irreversibleOverwrite] at htrue
    · have hfalse := h false
      simp [ChangeAction.irreversibleOverwrite] at hfalse

/-- Function-space pointwise change action lifting a codomain `ChangeAction`. -/
def ChangeAction.funPointwise (X : Type*) {B ΔB : Type*} (cB : ChangeAction B ΔB) :
    ChangeAction (X → B) (X → ΔB) where
  zero := fun _ => cB.zero
  comp := fun δ₁ δ₂ x => cB.comp (δ₁ x) (δ₂ x)
  act := fun f δ x => cB.act (f x) (δ x)
  act_zero := fun f => funext fun x => cB.act_zero (f x)
  act_comp := fun f δ₁ δ₂ => funext fun x => cB.act_comp (f x) (δ₁ x) (δ₂ x)
  zero_comp := fun δ => funext fun x => cB.zero_comp (δ x)
  comp_zero := fun δ => funext fun x => cB.comp_zero (δ x)
  comp_assoc := fun δ₁ δ₂ δ₃ => funext fun x => cB.comp_assoc (δ₁ x) (δ₂ x) (δ₃ x)

/-- Typed change system assigning each object type a state carrier, a change carrier,
and a `ChangeAction`. -/
structure TypedChangeSystem (Obj : Type*) where
  Carrier : Obj → Type*
  Delta : Obj → Type*
  action : ∀ X : Obj, ChangeAction (Carrier X) (Delta X)

end ChangeActionCore

section ChangeDerivativesAndDiscreteCalc

/-- Change derivative (incremental cocycle) for `f : A → B` with respect to change
actions `cA` and `cB`. -/
structure ChangeDeriv {A ΔA B ΔB : Type*}
    (cA : ChangeAction A ΔA) (cB : ChangeAction B ΔB) (f : A → B) where
  df : A → ΔA → ΔB
  map_zero : ∀ a : A, df a cA.zero = cB.zero
  change_law : ∀ (a : A) (δ : ΔA), f (cA.act a δ) = cB.act (f a) (df a δ)
  map_comp : ∀ (a : A) (δ₁ δ₂ : ΔA),
    df a (cA.comp δ₁ δ₂) = cB.comp (df a δ₁) (df (cA.act a δ₁) δ₂)

/-- Identity change derivative for `id`. -/
def ChangeDeriv.id {A ΔA : Type*} (cA : ChangeAction A ΔA) :
    ChangeDeriv cA cA (fun a : A => a) where
  df := fun _ δ => δ
  map_zero := fun _ => rfl
  change_law := fun _ _ => rfl
  map_comp := fun _ _ _ => rfl

/-- Generalized chain rule for sequential composition of change derivatives. -/
def ChangeDeriv.comp {A ΔA B ΔB C ΔC : Type*}
    {cA : ChangeAction A ΔA} {cB : ChangeAction B ΔB} {cC : ChangeAction C ΔC}
    {f : A → B} {g : B → C}
    (dg : ChangeDeriv cB cC g) (df : ChangeDeriv cA cB f) :
    ChangeDeriv cA cC (g ∘ f) where
  df := fun a δa => dg.df (f a) (df.df a δa)
  map_zero := fun a => by rw [df.map_zero, dg.map_zero]
  change_law := fun a δ => by
    change g (f (cA.act a δ)) = cC.act (g (f a)) (dg.df (f a) (df.df a δ))
    rw [df.change_law, dg.change_law]
  map_comp := fun a δ₁ δ₂ => by
    rw [df.map_comp, dg.map_comp, ← df.change_law]

/-- Morphism in a `TypedChangeSystem` equipped with an explicit change derivative. -/
structure TypedChangeMor {Obj : Type*} (S : TypedChangeSystem Obj) (X Y : Obj) where
  fn : S.Carrier X → S.Carrier Y
  deriv : ChangeDeriv (S.action X) (S.action Y) fn

/-- Function-evaluation change law when both the function `f` (via pointwise `δf`)
and input `a` (via `δa`) change together. -/
theorem eval_change_law {A ΔA B ΔB : Type*}
    {cA : ChangeAction A ΔA} {cB : ChangeAction B ΔB}
    {f : A → B} (df : ChangeDeriv cA cB f)
    (δf : A → ΔB) (a : A) (δa : ΔA) :
    (ChangeAction.funPointwise A cB).act f δf (cA.act a δa) =
      cB.act (f a) (cB.comp (df.df a δa) (δf (cA.act a δa))) := by
  dsimp [ChangeAction.funPointwise]
  rw [df.change_law, ← cB.act_comp]

/-- Second-order / meta-change action: changing learning rules `L : A → ΔA` themselves
when `ΔA` carries its own `ChangeAction ΔA Δ₂A`. -/
def metaChangeAction {A ΔA Δ₂A : Type*} (cΔ : ChangeAction ΔA Δ₂A) :
    ChangeAction (A → ΔA) (A → Δ₂A) :=
  ChangeAction.funPointwise A cΔ

/-- Applying a changed learning rule `L ⊕ δL` produces the exact action composition
of the original update step and the meta-update correction. -/
theorem metaChangeAction_step_compat {A ΔA Δ₂A : Type*}
    (cA : ChangeAction A ΔA) (cΔ : ChangeAction ΔA Δ₂A)
    (L : A → ΔA) (δL : A → Δ₂A) (a : A)
    (hadd : ∀ δ δ₂, cA.comp δ (cΔ.act cA.zero δ₂) = cΔ.act δ δ₂) :
    cA.act a ((metaChangeAction cΔ).act L δL a) =
      cA.act (cA.act a (L a)) (cΔ.act cA.zero (δL a)) := by
  dsimp [metaChangeAction, ChangeAction.funPointwise]
  rw [← cA.act_comp, hadd]

/-- Forward finite difference of a sequence `f : ℕ → ℝ`. -/
def finDiff (f : ℕ → ℝ) (n : ℕ) : ℝ := f (n + 1) - f n

/-- Discrete Fundamental Theorem of Calculus (telescoping sum of finite differences). -/
theorem discrete_ftc (f : ℕ → ℝ) (n : ℕ) :
    (∑ k ∈ Finset.range n, finDiff f k) = f n - f 0 :=
  Finset.sum_range_sub f n

/-- Boolean conjunction on pairs. -/
def boolAnd (p : Bool × Bool) : Bool := p.1 && p.2

/-- Exact joint XOR change of `boolAnd` under joint XOR perturbations `δ = (δ₁, δ₂)`:
includes the first-order cross terms `(p₁ && δ₂) ⊕ (δ₁ && p₂)` and the bilinear
interaction term `(δ₁ && δ₂)`. -/
def boolAndJointDeriv (p δ : Bool × Bool) : Bool :=
  xor (xor (p.1 && δ.2) (δ.1 && p.2)) (δ.1 && δ.2)

/-- Exact joint change law for Boolean conjunction under joint XOR perturbations. -/
theorem bool_and_exact_joint_change (p δ : Bool × Bool) :
    boolAnd (xor p.1 δ.1, xor p.2 δ.2) = xor (boolAnd p) (boolAndJointDeriv p δ) := by
  rcases p with ⟨p1, p2⟩
  rcases δ with ⟨d1, d2⟩
  cases p1 <;> cases p2 <;> cases d1 <;> cases d2 <;> rfl

/-- At `(false, false)`, both marginal Boolean perturbations produce `false`, while the
joint perturbation `(true, true)` produces `true`: joint change is NOT the XOR sum
of single-variable marginals. -/
theorem joint_change_not_sum_of_marginals :
    boolAndJointDeriv (false, false) (true, true) ≠
      xor (boolAndJointDeriv (false, false) (true, false))
          (boolAndJointDeriv (false, false) (false, true)) := by
  decide

end ChangeDerivativesAndDiscreteCalc

section PullbackAndVariational

/-- Contravariant value/credit pullback along a linear tangent map `J : V →ₗ[ℝ] W`
for downstream sensitivity `gW : W →ₗ[ℝ] ℝ`. -/
def pullbackCredit {V W : Type*} [AddCommGroup V] [Module ℝ V]
    [AddCommGroup W] [Module ℝ W]
    (J : V →ₗ[ℝ] W) (gW : W →ₗ[ℝ] ℝ) : V →ₗ[ℝ] ℝ :=
  gW.comp J

/-- Functorial contravariance of credit pullback across composition. -/
theorem pullbackCredit_comp {U V W : Type*}
    [AddCommGroup U] [Module ℝ U]
    [AddCommGroup V] [Module ℝ V]
    [AddCommGroup W] [Module ℝ W]
    (J₁ : U →ₗ[ℝ] V) (J₂ : V →ₗ[ℝ] W) (gW : W →ₗ[ℝ] ℝ) :
    pullbackCredit (J₂.comp J₁) gW = pullbackCredit J₁ (pullbackCredit J₂ gW) := by
  rfl

/-- Local quadratic variational surrogate `⟨g, d⟩ + (1 / (2η)) ‖d‖²` on `Fin n → ℝ`. -/
noncomputable def quadraticSurrogate {n : ℕ} (g d : Fin n → ℝ) (η : ℝ) : ℝ :=
  (∑ i : Fin n, g i * d i) + (1 / (2 * η)) * (∑ i : Fin n, d i ^ 2)

/-- For any positive step size `η > 0`, the negative scaled gradient step `d* = -η g`
strictly minimizes the local quadratic variational surrogate `⟨g, d⟩ + (1 / 2η)‖d‖²`. -/
theorem variational_step_recovers_gd {n : ℕ} (g d : Fin n → ℝ) {η : ℝ} (hη : 0 < η) :
    quadraticSurrogate g (fun i => -η * g i) η ≤ quadraticSurrogate g d η := by
  have hη_ne : η ≠ 0 := ne_of_gt hη
  have h2η_pos : 0 < 2 * η := by positivity
  have hdiff :
      quadraticSurrogate g d η - quadraticSurrogate g (fun i => -η * g i) η =
        (1 / (2 * η)) * ∑ i : Fin n, (d i + η * g i) ^ 2 := by
    unfold quadraticSurrogate
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib,
      ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    field_simp [hη_ne]
    ring
  have hnonneg : 0 ≤ (1 / (2 * η)) * ∑ i : Fin n, (d i + η * g i) ^ 2 := by
    apply mul_nonneg
    · exact one_div_nonneg.mpr (le_of_lt h2η_pos)
    · exact Finset.sum_nonneg fun i _ => sq_nonneg _
  linarith

/-- Discrete variational learning principle: over any nonempty finite candidate set of
changes `S`, a minimizer of the variational objective `Φ` exists. -/
theorem discrete_variational_exists_min {Δ : Type*} (S : Finset Δ) (hS : S.Nonempty)
    (Φ : Δ → ℝ) : ∃ δstar ∈ S, ∀ δ ∈ S, Φ δstar ≤ Φ δ :=
  Finset.exists_min_image S Φ hS

end PullbackAndVariational

section DiscreteExteriorAndHolonomy

/-- 0-cochain discrete exterior derivative `(d0 φ) (u, v) = φ v - φ u`. -/
def d0 {V : Type*} (φ : V → ℝ) (e : V × V) : ℝ :=
  φ e.2 - φ e.1

/-- 1-cochain discrete exterior derivative around directed triangles `(u, v, w)`. -/
def d1 {V : Type*} (ω : V × V → ℝ) (t : V × V × V) : ℝ :=
  ω (t.1, t.2.1) + ω (t.2.1, t.2.2) - ω (t.1, t.2.2)

/-- Exactness `d² = 0`: every exact 1-cochain `d0 φ` has zero discrete curl `d1`. -/
theorem d1_d0_eq_zero {V : Type*} (φ : V → ℝ) : d1 (d0 φ) = 0 := by
  funext ⟨u, v, w⟩
  simp [d1, d0]

/-- Cohomological obstruction: if `d1 ω ≠ 0` on some triangle, `ω` cannot be generated
by any scalar potential `φ`. -/
theorem nonzero_d1_no_potential {V : Type*} (ω : V × V → ℝ)
    (hcurl : ∃ t, d1 ω t ≠ 0) : ¬ ∃ φ : V → ℝ, d0 φ = ω := by
  rintro ⟨φ, hφ⟩
  rcases hcurl with ⟨t, ht⟩
  apply ht
  rw [← hφ]
  exact congrFun (d1_d0_eq_zero φ) t

/-- Noncommutative path-order holonomy gap for a `ChangeAction`. -/
def discreteHolonomy {A ΔA : Type*} (cA : ChangeAction A ΔA) (a : A) (δ₁ δ₂ : ΔA) : Prop :=
  cA.act (cA.act a δ₁) δ₂ ≠ cA.act (cA.act a δ₂) δ₁

/-- A consistent deterministic world modeled by `ChangeAction.noncommAffine` exhibits
nonzero path-order holonomy (noncommutative update commutator) without inconsistency. -/
theorem noncomm_world_consistent_nonzero_commutator :
    ∃ (a : ℝ) (δ₁ δ₂ : ℝ × ℝ),
      discreteHolonomy ChangeAction.noncommAffine a δ₁ δ₂ := by
  refine ⟨1, (2, 0), (1, 1), ?_⟩
  dsimp [discreteHolonomy, ChangeAction.noncommAffine]
  norm_num

end DiscreteExteriorAndHolonomy

section ChangeCompression

/-- Process paired with a certified change derivative that updates outputs directly
from incoming input changes. -/
structure ProcessChangeAction {X ΔX Y ΔY : Type*}
    (cX : ChangeAction X ΔX) (cY : ChangeAction Y ΔY) where
  proc : X → Y
  deriv : ChangeDeriv cX cY proc

theorem processChangeAction_correct {X ΔX Y ΔY : Type*}
    {cX : ChangeAction X ΔX} {cY : ChangeAction Y ΔY}
    (P : ProcessChangeAction cX cY) (x : X) (δx : ΔX) :
    P.proc (cX.act x δx) = cY.act (P.proc x) (P.deriv.df x δx) :=
  P.deriv.change_law x δx

/-- Operations for full array-sum recomputation vs incremental single-delta update. -/
inductive SumUpdateOp
  | readAdd
  | incDelta
  deriving DecidableEq

/-- Algebraic identity enabling incremental change compression for modified array sums. -/
theorem sum_update_add_eq {n m : ℕ} (v : Fin (n + 1) → ZMod (m + 1))
    (k : Fin (n + 1)) (δ : ZMod (m + 1)) :
    (∑ i : Fin (n + 1), Function.update v k (v k + δ) i) =
      (∑ i : Fin (n + 1), v i) + δ := by
  have h1 := Finset.add_sum_erase (Finset.univ : Finset (Fin (n + 1)))
    (Function.update v k (v k + δ)) (Finset.mem_univ k)
  have h2 := Finset.add_sum_erase (Finset.univ : Finset (Fin (n + 1))) v (Finset.mem_univ k)
  have hrest :
      (∑ i ∈ Finset.univ.erase k, Function.update v k (v k + δ) i) =
        ∑ i ∈ Finset.univ.erase k, v i := by
    apply Finset.sum_congr rfl
    intro i hi
    exact Function.update_of_ne (Finset.mem_erase.mp hi).1 _ _
  rw [← h1, Function.update_self, hrest, ← h2]
  ring

private def castTrace {Op State : Type*} {step : Op → State → State}
    {s₁ s₁' s₂ : State} (h : s₁ = s₁') (t : LegalTrace step s₁' s₂) :
    LegalTrace step s₁ s₂ := h ▸ t

private theorem castTrace_steps {Op State : Type*} {step : Op → State → State}
    {s₁ s₁' s₂ : State} (h : s₁ = s₁') (t : LegalTrace step s₁' s₂) :
    (castTrace h t).steps = t.steps := by
  cases h
  rfl

private def fullSumStep (n m : ℕ) :
    SumUpdateOp → ((Fin (n + 1) → ZMod (m + 1)) × ℕ × ZMod (m + 1)) →
      ((Fin (n + 1) → ZMod (m + 1)) × ℕ × ZMod (m + 1))
  | .readAdd, s =>
      if h : s.2.1 < n + 1 then
        (s.1, s.2.1 + 1, s.2.2 + s.1 ⟨s.2.1, h⟩)
      else s
  | .incDelta, s => s

private def fullSumTraceFrom {n m : ℕ} (v' : Fin (n + 1) → ZMod (m + 1)) :
    (rem : ℕ) → (i : ℕ) → (acc : ZMod (m + 1)) → i + rem = n + 1 →
    Σ s_end, LegalTrace (fullSumStep n m) (v', i, acc) s_end
  | 0, i, acc, _ => ⟨(v', i, acc), LegalTrace.halt⟩
  | rem + 1, i, acc, hi =>
    have hlt : i < n + 1 := by omega
    let rest := fullSumTraceFrom v' rem (i + 1) (acc + v' ⟨i, hlt⟩) (by omega)
    have hnext : fullSumStep n m SumUpdateOp.readAdd (v', i, acc) =
        (v', i + 1, acc + v' ⟨i, hlt⟩) := by
      simp [fullSumStep, hlt]
    ⟨rest.1, LegalTrace.cons SumUpdateOp.readAdd (castTrace hnext rest.2)⟩

private theorem fullSumTraceFrom_state_and_steps {n m : ℕ} (v' : Fin (n + 1) → ZMod (m + 1)) :
    ∀ (rem i : ℕ) (acc : ZMod (m + 1)) (hi : i + rem = n + 1),
      (fullSumTraceFrom v' rem i acc hi).1 =
        (v', n + 1, acc + ∑ j : Fin (n + 1), if i ≤ (j : ℕ) then v' j else 0) ∧
      (fullSumTraceFrom v' rem i acc hi).2.steps = rem := by
  intro rem
  induction rem with
  | zero =>
    intro i acc hi
    have hi_eq : i = n + 1 := by omega
    have hzero : (∑ j : Fin (n + 1), if i ≤ (j : ℕ) then v' j else 0) = 0 := by
      apply Finset.sum_eq_zero
      intro j _
      have hj : ¬ i ≤ (j : ℕ) := by
        have := j.isLt
        omega
      simp [hj]
    rw [hzero, add_zero]
    simp only [fullSumTraceFrom, LegalTrace.steps, and_true]
    rw [hi_eq]
  | succ rem ih =>
    intro i acc hi
    have hlt : i < n + 1 := by omega
    rcases ih (i + 1) (acc + v' ⟨i, hlt⟩) (by omega) with ⟨hs, hsteps⟩
    have hpt :
        ∀ j : Fin (n + 1),
          (if i ≤ (j : ℕ) then v' j else 0) =
            (if j = ⟨i, hlt⟩ then v' j else 0) +
              (if i + 1 ≤ (j : ℕ) then v' j else 0) := by
      intro j
      by_cases hj : j = ⟨i, hlt⟩
      · subst hj
        simp
      · have hjne : (j : ℕ) ≠ i := fun h => hj (Fin.ext h)
        by_cases hle : i ≤ (j : ℕ)
        · have hle1 : i + 1 ≤ (j : ℕ) := Nat.lt_of_le_of_ne hle (Ne.symm hjne)
          simp [hle, hle1, hj]
        · have hgt1 : ¬ i + 1 ≤ (j : ℕ) := by omega
          simp [hle, hgt1, hj]
    have htail_split :
        (∑ j : Fin (n + 1), if i ≤ (j : ℕ) then v' j else 0) =
          v' ⟨i, hlt⟩ + ∑ j : Fin (n + 1), if i + 1 ≤ (j : ℕ) then v' j else 0 := by
      calc
        ∑ j : Fin (n + 1), (if i ≤ (j : ℕ) then v' j else 0)
            = ∑ j : Fin (n + 1),
                ((if j = ⟨i, hlt⟩ then v' j else 0) +
                  (if i + 1 ≤ (j : ℕ) then v' j else 0)) := by
              apply Finset.sum_congr rfl
              intro j _; exact hpt j
        _ = (∑ j : Fin (n + 1), if j = ⟨i, hlt⟩ then v' j else 0) +
              (∑ j : Fin (n + 1), if i + 1 ≤ (j : ℕ) then v' j else 0) :=
              Finset.sum_add_distrib
        _ = v' ⟨i, hlt⟩ + ∑ j : Fin (n + 1), if i + 1 ≤ (j : ℕ) then v' j else 0 := by
              simp
    refine ⟨?_, ?_⟩
    · change (fullSumTraceFrom v' rem (i + 1) (acc + v' ⟨i, hlt⟩) _).1 = _
      rw [hs, htail_split]
      refine Prod.ext rfl (Prod.ext rfl ?_)
      ring
    · simp only [fullSumTraceFrom, LegalTrace.steps, castTrace_steps, hsteps]

/-- Full `O(n + 1)` recomputation machine reading every entry of `v' = update v k (v k + δ)`. -/
def fullModSumOpMachine (n m : ℕ) :
    OpStepMachine SumUpdateOp ((Fin (n + 1) → ZMod (m + 1)) × Fin (n + 1) × ZMod (m + 1))
      (ZMod (m + 1)) where
  State := (Fin (n + 1) → ZMod (m + 1)) × ℕ × ZMod (m + 1)
  initState := fun x => (Function.update x.1 x.2.1 (x.1 x.2.1 + x.2.2), 0, 0)
  step := fullSumStep n m
  opCost := fun _ => 1
  opCost_nonneg := fun _ => zero_le_one
  run := fun x =>
    let v' := Function.update x.1 x.2.1 (x.1 x.2.1 + x.2.2)
    ⟨(fullSumTraceFrom v' (n + 1) 0 0 (zero_add (n + 1))).1,
     (fullSumTraceFrom v' (n + 1) 0 0 (zero_add (n + 1))).2⟩
  readout := fun s => ExecOutcome.completed (NoiseDist.dirac s.2.2)

private def incSumStep (m : ℕ) :
    SumUpdateOp → (ZMod (m + 1) × ZMod (m + 1)) → (ZMod (m + 1) × ZMod (m + 1))
  | .incDelta, s => (s.1 + s.2, 0)
  | .readAdd, s => s

/-- Incremental `O(1)` update machine using only the old sum and change `δ`. -/
def incModSumOpMachine (m : ℕ) :
    OpStepMachine SumUpdateOp (ZMod (m + 1) × ZMod (m + 1)) (ZMod (m + 1)) where
  State := ZMod (m + 1) × ZMod (m + 1)
  initState := fun x => x
  step := incSumStep m
  opCost := fun _ => 1
  opCost_nonneg := fun _ => zero_le_one
  run := fun x =>
    ⟨incSumStep m SumUpdateOp.incDelta x,
      LegalTrace.cons SumUpdateOp.incDelta LegalTrace.halt⟩
  readout := fun s => ExecOutcome.completed (NoiseDist.dirac s.1)

/-- Change compression theorem via `OpStepMachine`: given the prior sum `oldSum = ∑ v`,
incremental update `incModSumOpMachine` computes the exact updated sum in `O(1)`
(cost `1`), strictly beating `fullModSumOpMachine` (cost `n + 1`) for every `n ≥ 1`. -/
theorem incModSum_beats_fullModSum {n m : ℕ} (hn : 1 ≤ n)
    (v : Fin (n + 1) → ZMod (m + 1)) (k : Fin (n + 1)) (δ : ZMod (m + 1)) :
    let MF := (fullModSumOpMachine n m).toExecMachine
    let MI := (incModSumOpMachine m).toExecMachine
    MF.readout (MF.run (v, k, δ)) = MI.readout (MI.run (∑ i, v i, δ)) ∧
    MF.readout (MF.run (v, k, δ)) =
      ExecOutcome.completed (NoiseDist.dirac (∑ i, Function.update v k (v k + δ) i)) ∧
    MF.costOn (v, k, δ) = (n + 1 : ℝ) ∧
    MI.costOn (∑ i, v i, δ) = 1 ∧
    MI.costOn (∑ i, v i, δ) < MF.costOn (v, k, δ) := by
  dsimp only
  let v' := Function.update v k (v k + δ)
  have hfull := fullSumTraceFrom_state_and_steps v' (n + 1) 0 0 (zero_add (n + 1))
  have hsum_full :
      0 + (∑ j : Fin (n + 1), if 0 ≤ (j : ℕ) then v' j else 0) = ∑ j, v' j := by
    simp
  have hcostF : (fullModSumOpMachine n m).toExecMachine.costOn (v, k, δ) = (n + 1 : ℝ) := by
    dsimp [ExecMachine.costOn, OpStepMachine.toExecMachine, fullModSumOpMachine]
    rw [LegalTrace.cost_unit _, hfull.2]
    push_cast
    rfl
  have hcostI : (incModSumOpMachine m).toExecMachine.costOn (∑ i, v i, δ) = 1 := by
    simp [ExecMachine.costOn, OpStepMachine.toExecMachine, incModSumOpMachine, LegalTrace.cost]
  refine ⟨?_, ?_, hcostF, hcostI, ?_⟩
  · dsimp [OpStepMachine.toExecMachine, fullModSumOpMachine, incModSumOpMachine, incSumStep]
    rw [show (fullSumTraceFrom v' (n + 1) 0 0 (zero_add (n + 1))).1 = (v', n + 1, ∑ j, v' j) by
      rw [hfull.1, hsum_full]]
    simp [v', sum_update_add_eq]
  · dsimp [OpStepMachine.toExecMachine, fullModSumOpMachine]
    rw [show (fullSumTraceFrom v' (n + 1) 0 0 (zero_add (n + 1))).1 = (v', n + 1, ∑ j, v' j) by
      rw [hfull.1, hsum_full]]
  · rw [hcostI, hcostF]
    have hn_real : (1 : ℝ) ≤ (n : ℝ) := by exact_mod_cast hn
    linarith

end ChangeCompression

section LiftPartMonadClosure

/-- Raw `Part` monad laws underlying `OmegaQBS.liftPart`. -/
theorem part_unit_left {X Y : Type*} (x : X) (f : X → Part Y) :
    (Part.some x).bind f = f x := by
  ext y
  simp

theorem part_unit_right {X : Type*} (m : Part X) :
    m.bind Part.some = m := by
  ext y
  simp

theorem part_bind_assoc {X Y Z : Type*} (m : Part X) (f : X → Part Y) (g : Y → Part Z) :
    (m.bind f).bind g = m.bind (fun x => (f x).bind g) := by
  ext z
  simp only [Part.mem_bind_iff]
  constructor
  · rintro ⟨y, ⟨x, hmx, hfx⟩, hgy⟩
    exact ⟨x, hmx, y, hfx, hgy⟩
  · rintro ⟨x, hmx, y, hfx, hgy⟩
    exact ⟨y, ⟨x, hmx, hfx⟩, hgy⟩

/-- Pointwise Kleisli unit embedding `DiscreteOrder X → Part X` as an `OmegaQBSHom`
into `OmegaQBS.liftPart qX`. -/
def partUnitHom {X : Type*} (qX : QBS X) :
    OmegaQBSHom (OmegaQBS.ofDiscrete qX) (OmegaQBS.liftPart qX) where
  toHom :=
    { toFun := fun x => Part.some x
      monotone' := fun {a b} hab => by
        change a = b at hab
        subst hab
        exact le_rfl
      map_ωSup' := by
        intro c
        have h0 : ωSup c = c 0 := (le_ωSup c 0).symm
        apply le_antisymm
        · rw [h0]
          exact le_ωSup (c.map ⟨fun x => Part.some x, fun a b hab => by
            change a = b at hab; subst hab; exact le_rfl⟩) 0
        · refine ωSup_le _ _ fun i => ?_
          have hi : (c i : DiscreteOrder X) = ωSup c := le_ωSup c i
          exact le_of_eq (congrArg Part.some hi) }
  map_mem := by
    intro α hα
    refine ⟨MeasurableSet.univ, ?_⟩
    intro _
    exact ⟨α, hα, fun _ _ => rfl⟩

/-- `Part.bind` preserves admissibility `(OmegaQBS.liftPart _).M` along any
`OmegaQBSHom (OmegaQBS.ofDiscrete qX) (OmegaQBS.liftPart qY)`. -/
theorem partBind_mem {X Y : Type*} {qX : QBS X} {qY : QBS Y}
    (k : OmegaQBSHom (OmegaQBS.ofDiscrete qX) (OmegaQBS.liftPart qY))
    {α : ℝ → Part X} (hα : α ∈ (OmegaQBS.liftPart qX).M) :
    (fun r => (α r).bind (fun x => k.toHom x)) ∈ (OmegaQBS.liftPart qY).M := by
  by_cases hX : Nonempty X
  · rcases hα with ⟨hDomα, hWitnessα⟩
    rcases hWitnessα hX with ⟨β, hβ, hagreeα⟩
    have hkβ : (fun r => k.toHom (β r)) ∈ (OmegaQBS.liftPart qY).M := k.map_mem hβ
    rcases hkβ with ⟨hDomkβ, hWitnesskβ⟩
    have hDomEq :
        {r | ((α r).bind (fun x => k.toHom x)).Dom} =
          {r | (α r).Dom} ∩ {r | (k.toHom (β r)).Dom} := by
      ext r
      constructor
      · intro hr
        change ∃ hrα : (α r).Dom, (k.toHom ((α r).get hrα)).Dom at hr
        rcases hr with ⟨hrα, hrk⟩
        refine ⟨hrα, ?_⟩
        simpa [hagreeα r hrα] using hrk
      · rintro ⟨hrα, hrk⟩
        change ∃ hrα' : (α r).Dom, (k.toHom ((α r).get hrα')).Dom
        refine ⟨hrα, ?_⟩
        simpa [hagreeα r hrα] using hrk
    refine ⟨?_, ?_⟩
    · rw [hDomEq]
      exact hDomα.inter hDomkβ
    · intro hY
      rcases hWitnesskβ hY with ⟨γ, hγ, hagreeγ⟩
      refine ⟨γ, hγ, ?_⟩
      intro r hr
      have hrα : (α r).Dom := (Part.bind_dom.mp hr).1
      have hrk : (k.toHom ((α r).get hrα)).Dom := (Part.bind_dom.mp hr).2
      have hrkβ : (k.toHom (β r)).Dom := by
        simpa [hagreeα r hrα] using hrk
      calc
        ((α r).bind (fun x => k.toHom x)).get hr
            = (k.toHom ((α r).get hrα)).get hrk := rfl
        _ = (k.toHom (β r)).get hrkβ := by
            congr 1
            · exact congrArg k.toHom (hagreeα r hrα)
        _ = γ r := hagreeγ r hrkβ
  · have hEmptyDom :
        {r | ((α r).bind (fun x => k.toHom x)).Dom} = (∅ : Set ℝ) := by
      ext r
      constructor
      · intro hr
        exact False.elim (hX ⟨(α r).get (Part.bind_dom.mp hr).1⟩)
      · intro hr
        exact False.elim hr
    refine ⟨?_, ?_⟩
    · rw [hEmptyDom]
      exact MeasurableSet.empty
    · intro hY
      rcases hY with ⟨y₀⟩
      refine ⟨fun _ => y₀, qY.const y₀, ?_⟩
      intro r hr
      exact False.elim (hX ⟨(α r).get (Part.bind_dom.mp hr).1⟩)

private theorem part_bind_mono {X Y : Type*} (k : X → Part Y) :
    Monotone (fun m : Part X => m.bind k) := by
  intro m₁ m₂ hm y hy
  rcases Part.mem_bind_iff.mp hy with ⟨x, hxm, hkx⟩
  exact Part.mem_bind_iff.mpr ⟨x, hm x hxm, hkx⟩

private theorem part_mem_ωSup_iff {X : Type*} (c : Chain (Part X)) (x : X) :
    x ∈ ωSup c ↔ ∃ i : ℕ, x ∈ c i := by
  rw [Part.mem_ωSup]
  constructor
  · rintro ⟨i, hi⟩
    refine ⟨i, ?_⟩
    change Part.some x = c i at hi
    exact hi ▸ Part.mem_some x
  · rintro ⟨i, hi⟩
    refine ⟨i, ?_⟩
    exact (Part.eq_some_iff.mpr hi).symm

/-- Kleisli extension of `k : OmegaQBSHom (ofDiscrete qX) (liftPart qY)` to an
`OmegaQBSHom (liftPart qX) (liftPart qY)`. -/
noncomputable def partExtendHom {X Y : Type*} {qX : QBS X} {qY : QBS Y}
    (k : OmegaQBSHom (OmegaQBS.ofDiscrete qX) (OmegaQBS.liftPart qY)) :
    OmegaQBSHom (OmegaQBS.liftPart qX) (OmegaQBS.liftPart qY) where
  toHom :=
    { toFun := fun m => m.bind (fun x => k.toHom x)
      monotone' := part_bind_mono (fun x => k.toHom x)
      map_ωSup' := by
        intro c
        apply le_antisymm
        · intro y hy
          rcases Part.mem_bind_iff.mp hy with ⟨x, hx, hkx⟩
          rcases (part_mem_ωSup_iff c x).mp hx with ⟨i, hci⟩
          have hbind : y ∈ (c i).bind (fun z => k.toHom z) :=
            Part.mem_bind_iff.mpr ⟨x, hci, hkx⟩
          exact le_ωSup
            (c.map ⟨fun m => m.bind (fun z => k.toHom z),
              part_bind_mono (fun z => k.toHom z)⟩) i y hbind
        · exact ωSup_le _ _ fun i => part_bind_mono (fun z => k.toHom z) (le_ωSup c i) }
  map_mem := fun {α} hα => partBind_mem k hα

/-- Kleisli left unit law for `OmegaQBS.liftPart`. -/
theorem partExtend_unit_left {X Y : Type*} {qX : QBS X} {qY : QBS Y}
    (k : OmegaQBSHom (OmegaQBS.ofDiscrete qX) (OmegaQBS.liftPart qY))
    (x : DiscreteOrder X) :
    (partExtendHom k).toHom ((partUnitHom qX).toHom x) = k.toHom x := by
  exact part_unit_left x k.toHom

/-- Kleisli right unit law for `OmegaQBS.liftPart`. -/
theorem partExtend_unit_right {X : Type*} {qX : QBS X} (m : Part X) :
    (partExtendHom (partUnitHom qX)).toHom m = m := by
  exact part_unit_right m

/-- Kleisli associativity law for `OmegaQBS.liftPart`. -/
theorem partExtend_assoc {X Y Z : Type*} {qX : QBS X} {qY : QBS Y} {qZ : QBS Z}
    (f : OmegaQBSHom (OmegaQBS.ofDiscrete qX) (OmegaQBS.liftPart qY))
    (g : OmegaQBSHom (OmegaQBS.ofDiscrete qY) (OmegaQBS.liftPart qZ))
    (m : Part X) :
    (partExtendHom g).toHom ((partExtendHom f).toHom m) =
      m.bind (fun x => (partExtendHom g).toHom (f.toHom x)) := by
  exact part_bind_assoc m (fun x => f.toHom x) (fun y => g.toHom y)

end LiftPartMonadClosure

section InputRestrictedExecution

/-- Execution machine whose initial state is a constant independent of the input table
`x : Idx → Val`, and whose transitions may inspect `x` only one index at a time via
`queryAt : State → Option Idx`. This closes the free-oracle `initState` loophole. -/
structure InputRestrictedMachine (Op Idx Val : Type*) (Y : Type*) [Fintype Y] where
  State : Type*
  initState : State
  queryAt : State → Option Idx
  step : Op → Option Val → State → State
  opCost : Op → ℝ
  opCost_nonneg : ∀ op, 0 ≤ opCost op
  readout : State → ExecOutcome Y

/-- Legal execution trace of an `InputRestrictedMachine` on concrete input table `x`. -/
inductive RestrictedTrace {Op Idx Val Y : Type*} [Fintype Y]
    (M : InputRestrictedMachine Op Idx Val Y) (x : Idx → Val) :
    M.State → M.State → Type _
  | halt {s : M.State} : RestrictedTrace M x s s
  | cons {s₀ s₁ : M.State} (op : Op) :
      RestrictedTrace M x s₀ s₁ →
      RestrictedTrace M x s₀ (M.step op (Option.map x (M.queryAt s₁)) s₁)

/-- Total primitive cost along a `RestrictedTrace`. -/
def RestrictedTrace.cost {Op Idx Val Y : Type*} [Fintype Y]
    {M : InputRestrictedMachine Op Idx Val Y} {x : Idx → Val}
    {s₀ s₁ : M.State} : RestrictedTrace M x s₀ s₁ → ℝ
  | .halt => 0
  | .cons op tr => tr.cost + M.opCost op

theorem RestrictedTrace.cost_nonneg {Op Idx Val Y : Type*} [Fintype Y]
    {M : InputRestrictedMachine Op Idx Val Y} {x : Idx → Val}
    {s₀ s₁ : M.State} (tr : RestrictedTrace M x s₀ s₁) : 0 ≤ tr.cost := by
  induction tr with
  | halt => exact le_rfl
  | cons op _ ih => exact add_nonneg ih (M.opCost_nonneg op)

/-- Number of input-table reads (`queryAt = some _`) performed along a `RestrictedTrace`. -/
def RestrictedTrace.reads {Op Idx Val Y : Type*} [Fintype Y]
    {M : InputRestrictedMachine Op Idx Val Y} {x : Idx → Val}
    {s₀ s₁ : M.State} : RestrictedTrace M x s₀ s₁ → ℕ
  | .halt => 0
  | @RestrictedTrace.cons _ _ _ _ _ _ _ _ s_mid op tr =>
      tr.reads + (match M.queryAt s_mid with | none => 0 | some _ => 1)

private def castRestrictedTrace {Op Idx Val Y : Type*} [Fintype Y]
    {M : InputRestrictedMachine Op Idx Val Y} {x : Idx → Val}
    {s₀ s₁ s₁' : M.State} (h : s₁ = s₁')
    (tr : RestrictedTrace M x s₀ s₁') : RestrictedTrace M x s₀ s₁ :=
  h ▸ tr

private theorem castRestrictedTrace_reads {Op Idx Val Y : Type*} [Fintype Y]
    {M : InputRestrictedMachine Op Idx Val Y} {x : Idx → Val}
    {s₀ s₁ s₁' : M.State} (h : s₁ = s₁')
    (tr : RestrictedTrace M x s₀ s₁') :
    (castRestrictedTrace h tr).reads = tr.reads := by
  cases h; rfl

private theorem castRestrictedTrace_cost {Op Idx Val Y : Type*} [Fintype Y]
    {M : InputRestrictedMachine Op Idx Val Y} {x : Idx → Val}
    {s₀ s₁ s₁' : M.State} (h : s₁ = s₁')
    (tr : RestrictedTrace M x s₀ s₁') :
    (castRestrictedTrace h tr).cost = tr.cost := by
  cases h; rfl

/-- If an `InputRestrictedMachine` trace from `M.initState` uses `0` input reads,
its terminal state (and hence `readout` and cost) can be reproduced identically on ANY
other input table `x₂`, proving constant-output invariance without input access. -/
theorem inputRestricted_zero_reads_constant {Op Idx Val Y : Type*} [Fintype Y]
    (M : InputRestrictedMachine Op Idx Val Y) (x₁ x₂ : Idx → Val)
    {s₁ : M.State} (tr₁ : RestrictedTrace M x₁ M.initState s₁)
    (hzero : tr₁.reads = 0) :
    ∃ tr₂ : RestrictedTrace M x₂ M.initState s₁,
      tr₂.reads = 0 ∧ tr₂.cost = tr₁.cost := by
  induction tr₁ with
  | halt =>
    exact ⟨RestrictedTrace.halt, rfl, rfl⟩
  | @cons s_mid op tr_prev ih =>
    have hq_none : M.queryAt s_mid = none := by
      by_cases hq_eq : M.queryAt s_mid = none
      · exact hq_eq
      · exfalso
        have hpos :
            1 ≤ match M.queryAt s_mid with | none => 0 | some _ => 1 := by
          revert hq_eq
          cases M.queryAt s_mid <;> simp
        dsimp [RestrictedTrace.reads] at hzero
        omega
    have hprev : tr_prev.reads = 0 := by
      dsimp [RestrictedTrace.reads] at hzero
      rw [hq_none] at hzero
      exact hzero
    rcases ih hprev with ⟨tr₂_prev, hr₂, hc₂⟩
    have hstep_eq :
        M.step op (Option.map x₁ (M.queryAt s_mid)) s_mid =
          M.step op (Option.map x₂ (M.queryAt s_mid)) s_mid := by
      rw [hq_none]
      rfl
    refine ⟨castRestrictedTrace hstep_eq (RestrictedTrace.cons op tr₂_prev), ?_, ?_⟩
    · rw [castRestrictedTrace_reads]
      simp [RestrictedTrace.reads, hq_none, hr₂]
    · rw [castRestrictedTrace_cost]
      simp [RestrictedTrace.cost, hc₂]

/-- Deterministic uniqueness corollary: under deterministic zero-read evolution,
no zero-read execution can produce distinct readouts on different inputs `x₁, x₂`. -/
theorem inputRestricted_readout_invariant_under_zero_reads
    {Op Idx Val Y : Type*} [Fintype Y]
    (M : InputRestrictedMachine Op Idx Val Y) (x₁ x₂ : Idx → Val)
    {s₁ : M.State} (_tr₁ : RestrictedTrace M x₁ M.initState s₁)
    (hdet : ∀ s₂, (∃ tr₂ : RestrictedTrace M x₂ M.initState s₂, tr₂.reads = 0) → s₂ = s₁) :
    ∀ {s₂ : M.State} (tr₂ : RestrictedTrace M x₂ M.initState s₂),
      tr₂.reads = 0 → M.readout s₁ = M.readout s₂ := by
  intro s₂ tr₂ hr₂
  rw [hdet s₂ ⟨tr₂, hr₂⟩]

/-- Faithful embedding of a `QueryTree n` into an `InputRestrictedMachine`
where each `branch i f t` issues one `some i` query. -/
def queryTreeMachine {n : ℕ} (t : QueryTree n) :
    InputRestrictedMachine Unit (Fin n) Bool Bool where
  State := QueryTree n
  initState := t
  queryAt := fun s =>
    match s with
    | .leaf _ => none
    | .branch i _ _ => some i
  step := fun _ oval s =>
    match s, oval with
    | .leaf b, _ => .leaf b
    | .branch _ f _, some false => f
    | .branch _ _ t', some true => t'
    | .branch i f t', none => .branch i f t'
  opCost := fun _ => 1
  opCost_nonneg := fun _ => zero_le_one
  readout := fun s =>
    match s with
    | .leaf b => ExecOutcome.completed (NoiseDist.dirac b)
    | .branch _ _ _ => ExecOutcome.abstained

end InputRestrictedExecution

section FactualAbductCounterfactual

private def margNoiseDist {X Y Ω : Type*} [Fintype Ω] [Fintype Y] [DecidableEq Y]
    (μ : NoiseDist Ω) (P : CausalProcess X Y Ω) (x : X) : NoiseDist Y where
  prob := fun y => marg μ P x y
  nonneg := fun y => marg_nonneg μ P x y
  sum_one := marg_sum_one μ P x

private theorem tvDist_pos_of_ne {Y : Type*} [Fintype Y]
    {p q : Y → ℝ} (h : ∃ y, p y ≠ q y) : 0 < tvDist p q := by
  rcases h with ⟨y, hy⟩
  have hterm : 0 < |p y - q y| := abs_pos.mpr (sub_ne_zero.mpr hy)
  have hle : |p y - q y| ≤ ∑ z : Y, |p z - q z| :=
    Finset.single_le_sum (f := fun z => |p z - q z|)
      (fun z _ => abs_nonneg _) (Finset.mem_univ y)
  have hsum : 0 < ∑ z : Y, |p z - q z| := lt_of_lt_of_le hterm hle
  unfold tvDist
  linarith

/-- Level 3B (Factual-Abducted Counterfactual) Realization Contract:
given a structural model `scm`, observed factual action `a` and observed factual outcome
`y` with positive prior evidence probability `hpos`, certifies that an execution machine
approximates the abducted counterfactual distribution `P(Y_{a'} | Y_a = y)` within `ε`. -/
structure CfAbductRealization {A Y Ω : Type*}
    [Fintype Ω] [Fintype Y] [DecidableEq Y]
    (μ : NoiseDist Ω) (scm : TwoVarSCM A Y Ω)
    (a : A) (y : Y)
    (hpos : 0 < μ.eventProb (fun ω => scm.doYProcess.eval a ω = y))
    (a' : A) (B ε : ℝ) where
  machine : ExecMachine Unit Y
  outDist : NoiseDist Y
  completed : machine.readout (machine.run ()) = ExecOutcome.completed outDist
  abduct_fidelity :
    tvDist outDist.prob (marg (μ.abduct (fun ω => scm.doYProcess.eval a ω = y) hpos)
      scm.doYProcess a') ≤ ε
  within_budget : machine.costOn () ≤ B

/-- Factual-abducted counterfactual separation: two `TwoVarSCM`s whose `do(a)` marginal
distributions are identical everywhere (`DoRealization` holds for the exact same machine
at `ε = 0`) can still have strictly separated factual-abducted counterfactual
distributions `P(Y_{a'} | Y_a = true)`. Hence `DoRealization` does NOT imply
`CfAbductRealization` at small `ε`. -/
theorem do_realization_not_implies_abduct_cf_realization :
    ∃ (μ : NoiseDist Bool) (m₁ m₂ : TwoVarSCM Bool Bool Bool)
      (q : CausalQueryContract Bool)
      (_ : DoRealization μ m₁ q)
      (_ : DoRealization μ m₂ q)
      (h1 : 0 < μ.eventProb (fun ω => m₁.doYProcess.eval false ω = true))
      (h2 : 0 < μ.eventProb (fun ω => m₂.doYProcess.eval false ω = true))
      (ε : ℝ),
      0 < ε ∧
      (∀ a y, marg μ m₁.doYProcess a y = marg μ m₂.doYProcess a y) ∧
      Nonempty (CfAbductRealization μ m₁ false true h1 true 1 0) ∧
      ¬ ∃ (out : NoiseDist Bool),
        tvDist out.prob
          (marg (μ.abduct (fun ω => m₁.doYProcess.eval false ω = true) h1)
            m₁.doYProcess true) = 0 ∧
        tvDist out.prob
          (marg (μ.abduct (fun ω => m₂.doYProcess.eval false ω = true) h2)
            m₂.doYProcess true) ≤ ε := by
  let μ : NoiseDist Bool := NoiseDist.uniformBool
  let m₁ : TwoVarSCM Bool Bool Bool := { fX := fun _ => false, fY := fun _ u => u }
  let m₂ : TwoVarSCM Bool Bool Bool := { fX := fun _ => false, fY := fun a u => xor a u }
  let q : CausalQueryContract Bool :=
    { toQueryContract := { input := false, eps := 0, budget := 1 }
      intervene := fun _ => true }
  have h1 : 0 < μ.eventProb (fun ω => m₁.doYProcess.eval false ω = true) := by
    have hmem : true ∈ Finset.univ.filter (fun ω => m₁.doYProcess.eval false ω = true) :=
      Finset.mem_filter.mpr ⟨Finset.mem_univ _, by
        simp [m₁, TwoVarSCM.doYProcess, TwoVarSCM.interveneX, TwoVarSCM.obsProcess]⟩
    have hle : μ.prob true ≤ μ.eventProb (fun ω => m₁.doYProcess.eval false ω = true) :=
      Finset.single_le_sum (fun ω _ => μ.nonneg ω) hmem
    have hpos_t : (0 : ℝ) < μ.prob true := by simp [μ, NoiseDist.uniformBool]
    linarith
  have h2 : 0 < μ.eventProb (fun ω => m₂.doYProcess.eval false ω = true) := by
    have hmem : true ∈ Finset.univ.filter (fun ω => m₂.doYProcess.eval false ω = true) :=
      Finset.mem_filter.mpr ⟨Finset.mem_univ _, by
        simp [m₂, TwoVarSCM.doYProcess, TwoVarSCM.interveneX, TwoVarSCM.obsProcess]⟩
    have hle : μ.prob true ≤ μ.eventProb (fun ω => m₂.doYProcess.eval false ω = true) :=
      Finset.single_le_sum (fun ω _ => μ.nonneg ω) hmem
    have hpos_t : (0 : ℝ) < μ.prob true := by simp [μ, NoiseDist.uniformBool]
    linarith
  let d1 : NoiseDist Bool := margNoiseDist μ m₁.doYProcess true
  let d_cf1 : NoiseDist Bool :=
    margNoiseDist (μ.abduct (fun ω => m₁.doYProcess.eval false ω = true) h1)
      m₁.doYProcess true
  let machDo : ExecMachine Bool Bool :=
    { Trace := Unit
      run := fun _ => ()
      readout := fun _ => ExecOutcome.completed d1
      traceCost := fun _ => 0
      traceCost_nonneg := fun _ => le_rfl }
  have hdo_eq : ∀ a y, marg μ m₁.doYProcess a y = marg μ m₂.doYProcess a y := by
    intro a y
    cases a <;> cases y <;>
      (simp [marg, μ, m₁, m₂, TwoVarSCM.doYProcess, TwoVarSCM.interveneX,
        TwoVarSCM.obsProcess, NoiseDist.uniformBool]; decide)
  let r₁ : DoRealization μ m₁ q :=
    { machine := machDo
      outDist := d1
      completed := rfl
      fidelity := by
        dsimp [d1, margNoiseDist, q]
        rw [tvDist_self]
      within_budget := by
        dsimp [ExecMachine.costOn, machDo, q]
        norm_num }
  let r₂ : DoRealization μ m₂ q :=
    { machine := machDo
      outDist := d1
      completed := rfl
      fidelity := by
        have hd : d1.prob = marg μ m₂.doYProcess (q.intervene q.input) := by
          funext y
          exact hdo_eq (q.intervene q.input) y
        change tvDist (marg μ m₂.doYProcess (q.intervene q.input)) d1.prob ≤ q.eps
        rw [← hd, tvDist_self]
      within_budget := by
        dsimp [ExecMachine.costOn, machDo, q]
        norm_num }
  let machCf₁ : ExecMachine Unit Bool :=
    { Trace := Unit
      run := fun _ => ()
      readout := fun _ => ExecOutcome.completed d_cf1
      traceCost := fun _ => 0
      traceCost_nonneg := fun _ => le_rfl }
  let cf₁ : CfAbductRealization μ m₁ false true h1 true 1 0 :=
    { machine := machCf₁
      outDist := d_cf1
      completed := rfl
      abduct_fidelity := by
        dsimp [d_cf1, margNoiseDist]
        rw [tvDist_self]
      within_budget := by
        dsimp [ExecMachine.costOn, machCf₁]
        norm_num }
  have hcf_ne :
      marg (μ.abduct (fun ω => m₁.doYProcess.eval false ω = true) h1)
        m₁.doYProcess true true ≠
      marg (μ.abduct (fun ω => m₂.doYProcess.eval false ω = true) h2)
        m₂.doYProcess true true := by
    simp [marg, NoiseDist.abduct, NoiseDist.eventProb, μ, m₁, m₂,
      TwoVarSCM.doYProcess, TwoVarSCM.interveneX, TwoVarSCM.obsProcess,
      NoiseDist.uniformBool]
    decide
  have hpos_dist :
      0 < tvDist
        (marg (μ.abduct (fun ω => m₁.doYProcess.eval false ω = true) h1)
          m₁.doYProcess true)
        (marg (μ.abduct (fun ω => m₂.doYProcess.eval false ω = true) h2)
          m₂.doYProcess true) :=
    tvDist_pos_of_ne ⟨true, hcf_ne⟩
  refine ⟨μ, m₁, m₂, q, r₁, r₂, h1, h2,
    tvDist
      (marg (μ.abduct (fun ω => m₁.doYProcess.eval false ω = true) h1)
        m₁.doYProcess true)
      (marg (μ.abduct (fun ω => m₂.doYProcess.eval false ω = true) h2)
        m₂.doYProcess true) / 2,
    by linarith, hdo_eq, ⟨cf₁⟩, ?_⟩
  rintro ⟨out, h0, hle⟩
  have htri := tvDist_triangle
    (marg (μ.abduct (fun ω => m₁.doYProcess.eval false ω = true) h1)
      m₁.doYProcess true)
    out.prob
    (marg (μ.abduct (fun ω => m₂.doYProcess.eval false ω = true) h2)
      m₂.doYProcess true)
  have hsymm :
      tvDist
        (marg (μ.abduct (fun ω => m₁.doYProcess.eval false ω = true) h1)
          m₁.doYProcess true)
        out.prob =
      tvDist out.prob
        (marg (μ.abduct (fun ω => m₁.doYProcess.eval false ω = true) h1)
          m₁.doYProcess true) := by
    unfold tvDist
    congr 1
    apply Finset.sum_congr rfl
    intro y _
    exact abs_sub_comm _ _
  rw [hsymm, h0, zero_add] at htri
  linarith

end FactualAbductCounterfactual

section OmegaQBSChangeCompatibility

/-- A `ChangeAction` compatible with `OmegaQBS`: change application is an internal
`OmegaQBSHom` on `OmegaQBS.prod oA oΔ`. -/
structure OmegaQBSChangeAction (A ΔA : Type*)
    [OmegaCompletePartialOrder A] [OmegaCompletePartialOrder ΔA] where
  oA : OmegaQBS A
  oΔ : OmegaQBS ΔA
  toAction : ChangeAction A ΔA
  actHom : OmegaQBSHom (OmegaQBS.prod oA oΔ) oA
  actHom_eq : ∀ (a : A) (δ : ΔA), actHom.toHom (a, δ) = toAction.act a δ

/-- General lift from any QBS-admissible binary action `QBSHom (qA.prod qΔ) qA` to
`OmegaQBSChangeAction` on discrete `OmegaQBS.ofDiscrete` spaces. -/
def OmegaQBSChangeAction.ofQbsHom {A ΔA : Type*}
    (qA : QBS A) (qΔ : QBS ΔA) (cA : ChangeAction A ΔA)
    (hAct : QBSHom (qA.prod qΔ) qA) (hEq : ∀ a δ, hAct.toFun (a, δ) = cA.act a δ) :
    OmegaQBSChangeAction (DiscreteOrder A) (DiscreteOrder ΔA) :=
  let f : DiscreteOrder A × DiscreteOrder ΔA → DiscreteOrder A := fun p => cA.act p.1 p.2
  { oA := OmegaQBS.ofDiscrete qA
    oΔ := OmegaQBS.ofDiscrete qΔ
    toAction := cA
    actHom :=
      { toHom :=
          { toFun := f
            monotone' := fun {p q} hpq => by
              rcases hpq with ⟨h1, h2⟩
              have hp1 : p.1 = q.1 := h1
              have hp2 : p.2 = q.2 := h2
              have hfp : f p = f q := congrArg f (Prod.ext hp1 hp2)
              exact hfp
            map_ωSup' := by
              intro c
              have h0 : c 0 ≤ ωSup c := le_ωSup c 0
              have hc_eq : ωSup c = c 0 := Prod.ext h0.1.symm h0.2.symm
              have hmap : (c.map ⟨f, fun {p q} h => by
                rcases h with ⟨h1, h2⟩
                have hp1 : p.1 = q.1 := h1
                have hp2 : p.2 = q.2 := h2
                exact congrArg f (Prod.ext hp1 hp2)⟩) 0 =
                ωSup (c.map ⟨f, fun {p q} h => by
                  rcases h with ⟨h1, h2⟩
                  have hp1 : p.1 = q.1 := h1
                  have hp2 : p.2 = q.2 := h2
                  exact congrArg f (Prod.ext hp1 hp2)⟩) :=
                le_ωSup (c.map ⟨f, _⟩) 0
              change f (ωSup c) = ωSup (c.map ⟨f, _⟩)
              rw [hc_eq]
              exact hmap }
        map_mem := by
          intro α hα
          have hmem := hAct.map_mem hα
          have heq_fn : f ∘ α = hAct.toFun ∘ α := by
            funext r
            exact (hEq (α r).1 (α r).2).symm
          change (f ∘ α) ∈ qA.M
          rw [heq_fn]
          exact hmem }
    actHom_eq := fun _ _ => rfl }

/-- Concrete `OmegaQBSChangeAction` for continuous additive `(ℝ, ℝ)` inside
`OmegaQBS.ofMeasurableDiscrete`. -/
def OmegaQBSChangeAction.continuousReal :
    OmegaQBSChangeAction (DiscreteOrder ℝ) (DiscreteOrder ℝ) :=
  OmegaQBSChangeAction.ofQbsHom (QBS.ofMeasurable ℝ) (QBS.ofMeasurable ℝ)
    ChangeAction.continuousReal
    { toFun := fun p : ℝ × ℝ => p.1 + p.2
      map_mem := fun {α} hα => by
        have h1 : Measurable (fun r => (α r).1) := hα.1
        have h2 : Measurable (fun r => (α r).2) := hα.2
        exact h1.add h2 }
    (fun _ _ => rfl)

/-- Concrete `OmegaQBSChangeAction` for discrete Boolean XOR `(Bool, Bool)` inside
`OmegaQBS.ofMeasurableDiscrete`. -/
def OmegaQBSChangeAction.discreteXor :
    OmegaQBSChangeAction (DiscreteOrder Bool) (DiscreteOrder Bool) :=
  letI : MeasurableSpace Bool := ⊤
  OmegaQBSChangeAction.ofQbsHom (QBS.ofMeasurable Bool) (QBS.ofMeasurable Bool)
    ChangeAction.discreteXor
    { toFun := fun p : Bool × Bool => xor p.1 p.2
      map_mem := fun {α} hα => by
        have h1 : Measurable (fun r => (α r).1) := hα.1
        have h2 : Measurable (fun r => (α r).2) := hα.2
        have hxor : Measurable (fun p : Bool × Bool => xor p.1 p.2) := by
          intro s _
          exact (Set.toFinite _).measurableSet
        exact hxor.comp (h1.prodMk h2) }
    (fun _ _ => rfl)

/-- Any ω-least fixed point `a* = oA.omegaQbs_lfp T` preserves zero-change invariance under
a `ChangeAction`. -/
theorem OmegaQBSChangeAction.lfp_zero_change_stable {A ΔA : Type*}
    [OmegaCompletePartialOrder A] [OmegaCompletePartialOrder ΔA] [OrderBot A]
    (C : OmegaQBSChangeAction A ΔA) (T : OmegaQBSHom C.oA C.oA) :
    C.actHom.toHom (C.oA.omegaQbs_lfp T, C.toAction.zero) = C.oA.omegaQbs_lfp T := by
  rw [C.actHom_eq, C.toAction.act_zero]

end OmegaQBSChangeCompatibility

end CGB.GenerativeCausalDomain
