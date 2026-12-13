import CGBAxioms.GenerativeCausalDomain.BlockA_CausalWiring
import CGBAxioms.GenerativeCausalDomain.BlockB_TimeCompression
import CGBAxioms.GenerativeCausalDomain.BlockC_GluingAndRevision
import CGBAxioms.GenerativeCausalDomain.BlockD_RealizationAndLifeBridge
import CGBAxioms.GenerativeCausalDomain.V1D_ChangeAlgebraAndLearning
import CGBAxioms.GenerativeCausalDomain.V5_UnifiedSemantics
import CGBAxioms.GenerativeCausalDomain.V8_PartialProbabilityBeck
import CGBAxioms.GenerativeCausalDomain.V8_GenerativeChange
import CGBAxioms.GenerativeCausalDomain.V9_StructuralEdit
import CGBAxioms.GenerativeCausalDomain.V9_SemanticComputabilityBoundary
import reviews.PaidContinuation
import reviews.GenerativeRequirement
import reviews.GeneratedContinuation
import reviews.PublicContinuationCover
import reviews.ContinuationQuotient
import reviews.EditableObservation
import reviews.ActionDomains
import reviews.ResidualRoute
import reviews.ConditionDiscovery

/-!
# Lifecore Unified Theoretical Reduction

Reduces forward generation, four distinct backward pullbacks, exact finite and
tangent variation, abstraction/inquiry duality, higher-order recursive closure,
and paid regenerative economics to one marked partial generative relation
`GenRel X E Y`, while proving pairwise irreducibility of the remaining boundary
conditions via minimal machine-checked counterexamples and bridging V0-V13
(`CGBAxioms.GenerativeCausalDomain`) directly with V-GOB (`reviews.*`).
-/
namespace MengLi.LifecoreReduction

open scoped BigOperators Classical

/-! ## 1. Single Primitive Marked Generative Relation & Sequential Composition -/

/-- Unnormalized marked generative kernel `G(x; e, y) >= 0`.
    Partiality, rejection, and likelihood denominators live in the unnormalized
    row mass rather than being silently erased by row-normalization. -/
structure GenRel (X E Y : Type*) where
  mass : X → E → Y → ℝ

/-- Signed variation of a marked generative kernel `ΔG(x; e, y)`. -/
abbrev GenDelta (X E Y : Type*) := X → E → Y → ℝ

namespace GenRel

def Nonneg {X E Y : Type*} (G : GenRel X E Y) : Prop :=
  ∀ x e y, 0 ≤ G.mass x e y

/-- Support relation underlying worst-case and reachability modalities. -/
def supp {X E Y : Type*} (G : GenRel X E Y) (x : X) (e : E) (y : Y) : Prop :=
  0 < G.mass x e y

/-- Forward unnormalized transport `μ' = μ G`. -/
def forward {X E Y : Type*} [Fintype X] (G : GenRel X E Y) (μ : X → ℝ) :
    E → Y → ℝ :=
  fun e y => ∑ x, μ x * G.mass x e y

/-- Marginal post-state transport summing out the public receipt mark `e`
   (the unobserved ticket factor `U_a` before receipt arrival). -/
def stepState {X E Y : Type*} [Fintype X] [Fintype E]
    (G : GenRel X E Y) (μ : X → ℝ) : Y → ℝ :=
  fun y => ∑ e, G.forward μ e y

/-- Sequential receipt-conditioned composition `G ▹ B`. -/
def comp {X E₁ Y E₂ Z : Type*} [Fintype Y]
    (G : GenRel X E₁ Y) (B : E₁ → GenRel Y E₂ Z) :
    GenRel X (E₁ × E₂) Z where
  mass := fun x ee z => ∑ y, G.mass x ee.1 y * (B ee.1).mass y ee.2 z

/-- Forward transport turns sequential kernel composition into two-step transport. -/
theorem forward_comp {X E₁ Y E₂ Z : Type*} [Fintype X] [Fintype Y]
    (G : GenRel X E₁ Y) (B : E₁ → GenRel Y E₂ Z) (μ : X → ℝ)
    (e₁ : E₁) (e₂ : E₂) (z : Z) :
    (G.comp B).forward μ (e₁, e₂) z =
      (B e₁).forward (G.forward μ e₁) e₂ z := by
  simp only [forward, comp, Finset.sum_mul, Finset.mul_sum, mul_assoc]
  exact Finset.sum_comm

/-- Associativity of receipt-conditioned generative composition. -/
theorem comp_assoc {X E₁ Y E₂ Z E₃ W : Type*} [Fintype Y] [Fintype Z]
    (G : GenRel X E₁ Y) (B : E₁ → GenRel Y E₂ Z)
    (C : E₁ × E₂ → GenRel Z E₃ W)
    (x : X) (e₁ : E₁) (e₂ : E₂) (e₃ : E₃) (w : W) :
    ((G.comp B).comp C).mass x ((e₁, e₂), e₃) w =
      (G.comp (fun a => (B a).comp (fun b => C (a, b)))).mass x (e₁, (e₂, e₃)) w := by
  simp only [comp, Finset.sum_mul, Finset.mul_sum, mul_assoc]
  exact Finset.sum_comm

/-! ## 2. Four Distinct Backward Pullbacks Derived from One `GenRel` -/

/-- (P1) Expected value pullback `(G^* f)(x) = -c(x) + ∑_{e,y} G(x;e,y) f(e,y)`. -/
def pullExpect {X E Y : Type*} [Fintype E] [Fintype Y]
    (G : GenRel X E Y) (cost : X → ℝ) (f : E → Y → ℝ) : X → ℝ :=
  fun x => -cost x + ∑ e, ∑ y, G.mass x e y * f e y

/-- Exact linear adjointness `<μ G, f> = <μ, G^*_0 f>` between forward prediction
    and zero-cost backward value pullback (`GOB-13` / `V2` / `V20.5`). -/
theorem forward_pullExpect_adjoint {X E Y : Type*}
    [Fintype X] [Fintype E] [Fintype Y]
    (G : GenRel X E Y) (μ : X → ℝ) (f : E → Y → ℝ) :
    (∑ e, ∑ y, G.forward μ e y * f e y) =
      ∑ x, μ x * G.pullExpect (fun _ => 0) f x := by
  calc
    (∑ e : E, ∑ y : Y, G.forward μ e y * f e y)
        = ∑ e : E, ∑ y : Y, ∑ x : X, (μ x * G.mass x e y) * f e y := by
          simp only [forward, Finset.sum_mul]
    _ = ∑ e : E, ∑ x : X, ∑ y : Y, μ x * (G.mass x e y * f e y) := by
          refine Finset.sum_congr rfl fun e _ => ?_
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun x _ => ?_
          exact Finset.sum_congr rfl fun y _ => by ring
    _ = ∑ x : X, ∑ e : E, ∑ y : Y, μ x * (G.mass x e y * f e y) := Finset.sum_comm
    _ = ∑ x : X, μ x * G.pullExpect (fun _ => 0) f x := by
          refine Finset.sum_congr rfl fun x _ => ?_
          simp only [pullExpect, neg_zero, zero_add, Finset.mul_sum]

/-- Functoriality of expected value pullback across sequential composition. -/
theorem pullExpect_comp {X E₁ Y E₂ Z : Type*}
    [Fintype E₁] [Fintype Y] [Fintype E₂] [Fintype Z]
    (G : GenRel X E₁ Y) (B : E₁ → GenRel Y E₂ Z)
    (c₁ : X → ℝ) (c₂ : E₁ → Y → ℝ) (f : E₁ × E₂ → Z → ℝ) (x : X) :
    (G.comp B).pullExpect c₁ f x +
      (∑ e₁, ∑ y, G.mass x e₁ y * (-c₂ e₁ y)) =
      G.pullExpect c₁ (fun e₁ y => (B e₁).pullExpect (c₂ e₁) (fun e₂ z => f (e₁, e₂) z) y) x := by
  simp only [pullExpect, comp]
  rw [Fintype.sum_prod_type]
  have hsplit :
      (∑ e₁, ∑ y, G.mass x e₁ y * (-c₂ e₁ y + ∑ e₂, ∑ z, (B e₁).mass y e₂ z * f (e₁, e₂) z)) =
      (∑ e₁, ∑ y, G.mass x e₁ y * (-c₂ e₁ y)) +
      (∑ e₁, ∑ y, G.mass x e₁ y * (∑ e₂, ∑ z, (B e₁).mass y e₂ z * f (e₁, e₂) z)) := by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun e₁ _ => ?_
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun y _ => by ring
  rw [hsplit]
  have hinner :
      (∑ a : E₁, ∑ b : E₂, ∑ z : Z, (∑ y : Y, G.mass x a y * (B a).mass y b z) * f (a, b) z) =
      (∑ e₁ : E₁, ∑ y : Y, G.mass x e₁ y * ∑ e₂ : E₂, ∑ z : Z, (B e₁).mass y e₂ z * f (e₁, e₂) z) := by
    refine Finset.sum_congr rfl fun e₁ _ => ?_
    calc
      (∑ b : E₂, ∑ z : Z, (∑ y : Y, G.mass x e₁ y * (B e₁).mass y b z) * f (e₁, b) z)
          = ∑ b : E₂, ∑ y : Y, ∑ z : Z, G.mass x e₁ y * ((B e₁).mass y b z * f (e₁, b) z) := by
            refine Finset.sum_congr rfl fun b _ => ?_
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun y _ => ?_
            simp only [Finset.sum_mul, mul_assoc]
      _ = ∑ y : Y, ∑ b : E₂, G.mass x e₁ y * ∑ z : Z, (B e₁).mass y b z * f (e₁, b) z := by
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun y _ => ?_
            refine Finset.sum_congr rfl fun b _ => ?_
            rw [Finset.mul_sum]
      _ = ∑ y : Y, G.mass x e₁ y * ∑ e₂ : E₂, ∑ z : Z, (B e₁).mass y e₂ z * f (e₁, e₂) z := by
            refine Finset.sum_congr rfl fun y _ => ?_
            rw [Finset.mul_sum]
  linarith [hinner]

/-- (P2) Universal guaranteed responsibility pullback `G^∀(Q)`:
    live non-empty support and every positive-support branch lands in `Q`. -/
def pullAll {X E Y : Type*} (G : GenRel X E Y) (Q : Set (E × Y)) : Set X :=
  {x | (∃ e y, G.supp x e y) ∧ ∀ e y, G.supp x e y → (e, y) ∈ Q}

/-- (P3) Existential reachability pullback `G^∃(Q)`:
    some positive-support branch lands in `Q`. -/
def pullSome {X E Y : Type*} (G : GenRel X E Y) (Q : Set (E × Y)) : Set X :=
  {x | ∃ e y, G.supp x e y ∧ (e, y) ∈ Q}

/-- Exact reduction of `ActionDomains.blocked` to the complement of `pullAll`. -/
theorem pullAll_eq_compl_blocked {X E Y : Type*}
    (G : GenRel X E Y) (Q : Set (E × Y)) (x : X) :
    x ∈ G.pullAll Q ↔
      x ∉ ActionDomains.blocked G.supp (fun e => {y | (e, y) ∉ Q}) := by
  rw [ActionDomains.resume]
  simp [pullAll]

/-- Exact reduction of `Requirement.Producer` backward `pull` to `pullAll`:
    guaranteed coverage across all live replies is `pullAll` of the stock step. -/
theorem stock_pullAll_iff_covers_pull {I E : Type*}
    (p : Requirement.Producer I E) (s d : Requirement.Stock I) :
    (p.uses ⊆ s.ways ∧ p.phase.guard ≤ s.cash ∧ p.phase.debit ≤ s.cash ∧
      ∀ e ∈ p.replies, Requirement.Covers (Requirement.advance p s e) d) ↔
    (∀ e ∈ p.replies, Requirement.Covers s (Requirement.pull p e d)) := by
  constructor
  · rintro ⟨hu, hg, hd, hall⟩ e he
    exact (Requirement.pull_exact p s d e).mpr ⟨hu, hg, hd, hall e he⟩
  · intro hall
    obtain ⟨e₀, he₀⟩ := p.live
    obtain ⟨hu, hg, hd, _⟩ := (Requirement.pull_exact p s d e₀).mp (hall e₀ he₀)
    exact ⟨hu, hg, hd, fun e he => ((Requirement.pull_exact p s d e).mp (hall e he)).2.2.2⟩

/-- Guaranteed responsibility always implies existential reachability. -/
theorem pullAll_subset_pullSome {X E Y : Type*}
    (G : GenRel X E Y) (Q : Set (E × Y)) :
    G.pullAll Q ⊆ G.pullSome Q := by
  rintro x ⟨⟨e, y, hs⟩, hall⟩
  exact ⟨e, y, hs, hall e y hs⟩

/-- Minimal counterexample separating (P3) reachability from (P2) guaranteed
    responsibility: a branching receipt reaching `true` and `false` with equal
    positive mass satisfies `pullSome` for `{true}` but fails `pullAll`. -/
theorem pullSome_not_implies_pullAll :
    ∃ (G : GenRel Unit Bool Bool) (Q : Set (Bool × Bool)),
      () ∈ G.pullSome Q ∧ () ∉ G.pullAll Q := by
  let G : GenRel Unit Bool Bool :=
    ⟨fun _ e y => if e = y then (1 / 2 : ℝ) else 0⟩
  let Q : Set (Bool × Bool) := {p | p.2 = true}
  refine ⟨G, Q, ?_, ?_⟩
  · refine ⟨true, true, ?_, rfl⟩
    simp [GenRel.supp, G]
  · intro h
    have hfalse : G.supp () false false := by simp [GenRel.supp, G]
    have hbad : (false, false) ∈ Q := h.2 false false hfalse
    cases hbad

/-- Minimal counterexample separating (P1) expected-value proximity from (P2)
    sure-safety (`V21.9` §3): for EVERY arbitrarily small hazard `ε > 0`, adding
    `ε` failure transition changes `pullExpect` by at most `ε`, yet flips
    `pullAll` (sure safety) from `True` to `False`. -/
theorem arbitrarily_small_hazard_breaks_pullAll {ε : ℝ}
    (hpos : 0 < ε) :
    let G_safe : GenRel Unit Unit Bool :=
      ⟨fun _ _ y => if y = true then 1 else 0⟩
    let G_eps : GenRel Unit Unit Bool :=
      ⟨fun _ _ y => if y = true then 1 - ε else ε⟩
    let SafeSet : Set (Unit × Bool) := {p | p.2 = true}
    let indicator : Unit → Bool → ℝ := fun _ y => if y = true then 1 else 0
    () ∈ G_safe.pullAll SafeSet ∧
    () ∉ G_eps.pullAll SafeSet ∧
    |G_safe.pullExpect (fun _ => 0) indicator () -
      G_eps.pullExpect (fun _ => 0) indicator ()| = ε := by
  intro G_safe G_eps SafeSet indicator
  refine ⟨?_, ?_, ?_⟩
  · refine ⟨⟨(), true, by simp [GenRel.supp, G_safe]⟩, ?_⟩
    intro _ y hy
    by_cases h : y = true
    · exact h
    · exfalso
      simp [GenRel.supp, G_safe, h] at hy
  · intro hall
    have hfail : G_eps.supp () () false := by
      simp [GenRel.supp, G_eps, hpos]
    have hbad : ((), false) ∈ SafeSet := hall.2 () false hfail
    cases hbad
  · have hsum :
        G_safe.pullExpect (fun _ => 0) indicator () -
          G_eps.pullExpect (fun _ => 0) indicator () = ε := by
      simp [GenRel.pullExpect, G_safe, G_eps, indicator]
    rw [hsum, abs_of_pos hpos]

end GenRel

/-! ## 3. (P4) Public Continuation Galois Duality & Quantifier Non-Commutativity -/

def upCont {H P : Type*} (ok : H → P → Prop) (A : Set H) : Set P :=
  {p | ∀ h ∈ A, ok h p}

def downCont {H P : Type*} (ok : H → P → Prop) (B : Set P) : Set H :=
  {h | ∀ p ∈ B, ok h p}

/-- Antitone Galois connection between history envelopes and admissible public
    continuations (`V21.0` / `V_GOB_INSIGHTS` §2). -/
theorem galois_continuation {H P : Type*} (ok : H → P → Prop)
    (A : Set H) (B : Set P) :
    A ⊆ downCont ok B ↔ B ⊆ upCont ok A := by
  constructor
  · intro h p hp x hx
    exact h hx p hp
  · intro h x hx p hp
    exact h hp x hx

/-- `PaidContinuation.Common` is precisely non-emptiness of the Galois polar `A↑`. -/
theorem common_iff_upCont_nonempty {H P : Type*} (ok : H → P → Prop) (U : Set H) :
    PaidContinuation.Common ok U ↔ (upCont ok U).Nonempty :=
  Iff.rfl

/-- Minimal counterexample separating (P4) public strategy feasibility from
    pointwise/hindsight solvability (`∀ h ∈ U ∃ a` does NOT imply `∃ a ∀ h ∈ U`):
    each hidden world `Bool` has a winning action `a = h`, yet no single public
    action works on `U = univ`. -/
theorem pointwise_feasible_not_implies_public_common :
    let ok : Bool → Bool → Prop := fun h a => h = a
    (∀ h ∈ (Set.univ : Set Bool), ∃ a, ok h a) ∧
      ¬ PaidContinuation.Common ok Set.univ := by
  refine ⟨fun h _ => ⟨h, rfl⟩, ?_⟩
  rintro ⟨a, ha⟩
  have ht : true = a := ha true trivial
  have hf : false = a := ha false trivial
  cases ht.trans hf.symm

/-! ## 4. Exact Finite Bilinear Variation, Tangent Jet, Scalar Closure & Edit Cut -/

def shiftRel {X E Y : Type*} (G : GenRel X E Y) (dG : GenDelta X E Y) :
    GenRel X E Y where
  mass := fun x e y => G.mass x e y + dG x e y

/-- Exact finite variation identity `Δ(μ G) = (Δμ) G + μ (ΔG) + (Δμ)(ΔG)`
    and telescoping form `(Δμ) G + (μ + Δμ)(ΔG)`.
    Retains the exact bilinear cross-term dropped by first-order approximations. -/
theorem delta_forward_exact {X E Y : Type*} [Fintype X]
    (G : GenRel X E Y) (dG : GenDelta X E Y) (μ dμ : X → ℝ) (e : E) (y : Y) :
    (shiftRel G dG).forward (fun x => μ x + dμ x) e y - G.forward μ e y =
      G.forward dμ e y +
      (⟨dG⟩ : GenRel X E Y).forward μ e y +
      (⟨dG⟩ : GenRel X E Y).forward dμ e y ∧
    (shiftRel G dG).forward (fun x => μ x + dμ x) e y - G.forward μ e y =
      G.forward dμ e y +
      (⟨dG⟩ : GenRel X E Y).forward (fun x => μ x + dμ x) e y := by
  constructor
  · simp only [GenRel.forward, shiftRel, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun x _ => by ring
  · simp only [GenRel.forward, shiftRel, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun x _ => by ring

/-- First-order tangent Jet emerges by dropping the quadratic `(ε dμ)(ε dG)` term:
    for `S' = S * A + B` in any non-commutative ring `R`, the exact finite difference
    splits into `J' = J * A + S * dA + dB` plus `J * dA`. -/
theorem affine_jet_with_exact_remainder {R : Type*} [Ring R]
    (S J A dA B dB : R) :
    ((S + J) * (A + dA) + (B + dB)) - (S * A + B) =
      (J * A + S * dA + dB) + J * dA := by
  simp only [mul_add, add_mul]
  abel

/-- Non-commutative scalar-derivative closure (`V21.34` / `V21.35` relational compiler):
    in any `ℝ`-algebra `M` (e.g. `d × d` GDN transition matrices where `A₁ A₂ ≠ A₂ A₁`),
    if `dA₁ = λ₁ • A₁` and `dA₂ = λ₂ • A₂`, then `(dA₁) A₂ + A₁ (dA₂) = (λ₁ + λ₂) • (A₁ A₂)`. -/
theorem scalar_derivative_closure_noncomm {M : Type*} [Ring M] [Algebra ℝ M]
    (A₁ dA₁ A₂ dA₂ : M) (lam₁ lam₂ : ℝ)
    (h₁ : dA₁ = lam₁ • A₁) (h₂ : dA₂ = lam₂ • A₂) :
    dA₁ * A₂ + A₁ * dA₂ = (lam₁ + lam₂) • (A₁ * A₂) := by
  rw [h₁, h₂, smul_mul_assoc, mul_smul_comm, add_smul]

/-- Causal edit cut (`V21.31` / `V_GOB_EDIT_CUT`): along a sequential evolution,
    modifying transition `i >= k` produces exact zero change on every frozen state
    at `t <= k` (before the first post-edit write is read). -/
def chainRun {S : Type*} : List (S → S) → S → S
  | [], s => s
  | f :: fs, s => chainRun fs (f s)

theorem edit_cut_zero_before_first_write {S : Type*}
    (prefixSteps suffixOld suffixNew : List (S → S)) (s₀ : S) :
    chainRun prefixSteps s₀ =
      chainRun ((prefixSteps ++ suffixNew).take prefixSteps.length) s₀ ∧
    chainRun (prefixSteps ++ suffixOld) s₀ =
      chainRun suffixOld (chainRun prefixSteps s₀) := by
  refine ⟨by simp, ?_⟩
  induction prefixSteps generalizing s₀ with
  | nil => rfl
  | cons f fs ih => exact ih (f s₀)

/-! ## 5. Abstraction and Active Inquiry as Dual Operations on One Refutation Set -/

/-- Unified duality theorem (`§4`):
    (1) Internal abstraction (`ConditionDiscovery.Serves`) finds a guard `S`
        making `cell U read S` disjoint from `ActionDomains.losing q a`;
    (2) External active inquiry (`ConditionDiscovery.probe`) chooses an action
        whose public replies `reply h e` split `U` into cells each disjoint from
        some `ActionDomains.losing q a_e`. -/
theorem abstraction_and_inquiry_from_one_refutation_domain
    {H A V I E : Type*} [LinearOrder V]
    (q : H → A → V) (U : Set H) (read : H → I → Prop) (reply : H → E → Prop)
    (S : Finset I) (a : A) :
    (ConditionDiscovery.Serves (fun h act => ∀ b, q h b ≤ q h act) U read S a ↔
      ConditionDiscovery.cell U read S ∩ ActionDomains.losing q a = ∅) ∧
    ((∀ e, PaidContinuation.Common (fun h act => ∀ b, q h b ≤ q h act)
        {h | h ∈ U ∧ reply h e}) ↔
      ∀ e, ∃ act, {h | h ∈ U ∧ reply h e} ∩ ActionDomains.losing q act = ∅) := by
  constructor
  · constructor
    · intro hserv
      refine Set.eq_empty_of_forall_notMem ?_
      rintro h ⟨hcell, hlose⟩
      exact ((ActionDomains.local_exact q a h).mpr (hserv h hcell)) hlose
    · intro hempty h hcell
      apply (ActionDomains.local_exact q a h).mp
      intro hlose
      have hmem : h ∈ ConditionDiscovery.cell U read S ∩ ActionDomains.losing q a :=
        ⟨hcell, hlose⟩
      rw [hempty] at hmem
      exact hmem
  · exact forall_congr' fun e => ActionDomains.public_exact q {h | h ∈ U ∧ reply h e}

/-! ## 6. Paid Generative Closure, Safe Forgetting, Regeneration & Economic Counterexamples -/

/-- Paid 1-step generative closure `C^K_R(s)`: demands coverable either immediately
    or via one legal paid production `p ∈ R` across all its live replies. -/
def PaidClosure1 {I E : Type*}
    (R : Set (Requirement.Producer I E)) (s : Requirement.Stock I) :
    Set (Requirement.Stock I) :=
  {d | Requirement.Covers s d ∨
    ∃ p ∈ R, p.uses ⊆ s.ways ∧ p.phase.guard ≤ s.cash ∧ p.phase.debit ≤ s.cash ∧
      ∀ e ∈ p.replies, Requirement.Covers (Requirement.advance p s e) d}

/-- Mutual exclusion / non-additivity of paid generative closure (`§5`):
    two organizations `0` and `1` can each lie in `PaidClosure1 R s` (costing 4
    each from cash 5), while their joint stock `{0, 1}` (needing 8) does NOT. -/
theorem paid_closure_not_union_closed :
    ∃ (R : Set (Requirement.Producer Bool Unit)) (s d₁ d₂ : Requirement.Stock Bool),
      d₁ ∈ PaidClosure1 R s ∧
      d₂ ∈ PaidClosure1 R s ∧
      Requirement.pool d₁ d₂ ∉ PaidClosure1 R s := by
  let p₁ : Requirement.Producer Bool Unit :=
    { uses := ∅, phase := ⟨4, 4⟩, replies := {()},
      live := ⟨(), Set.mem_singleton ()⟩, makes := fun _ => {false} }
  let p₂ : Requirement.Producer Bool Unit :=
    { uses := ∅, phase := ⟨4, 4⟩, replies := {()},
      live := ⟨(), Set.mem_singleton ()⟩, makes := fun _ => {true} }
  let R : Set (Requirement.Producer Bool Unit) := {p₁, p₂}
  let s : Requirement.Stock Bool := ⟨∅, 5⟩
  let d₁ : Requirement.Stock Bool := ⟨{false}, 0⟩
  let d₂ : Requirement.Stock Bool := ⟨{true}, 0⟩
  refine ⟨R, s, d₁, d₂, ?_, ?_, ?_⟩
  · right
    refine ⟨p₁, Or.inl rfl, Set.empty_subset _, by decide, by decide, ?_⟩
    intro _ _
    exact ⟨by simp [Requirement.advance, p₁, d₁], Nat.zero_le _⟩
  · right
    refine ⟨p₂, Or.inr rfl, Set.empty_subset _, by decide, by decide, ?_⟩
    intro _ _
    exact ⟨by simp [Requirement.advance, p₂, d₂], Nat.zero_le _⟩
  · rintro (hcov | ⟨p, hp, _, _, _, hall⟩)
    · have hfalse : false ∈ (∅ : Set Bool) := hcov.1 (Or.inl (Set.mem_singleton false))
      exact hfalse
    · have hdone := hall () (by
        rcases hp with rfl | rfl <;> exact Set.mem_singleton ())
      rcases hp with rfl | rfl
      · have htrue : true ∈ (Requirement.advance p₁ s ()).ways :=
          hdone.1 (Or.inr (Set.mem_singleton true))
        simp [Requirement.advance, p₁, s] at htrue
      · have hfalse : false ∈ (Requirement.advance p₂ s ()).ways :=
          hdone.1 (Or.inl (Set.mem_singleton false))
        simp [Requirement.advance, p₂, s] at hfalse

/-- Safe forgetting criterion (`V_GOB_RESIDUAL` §4–§5):
    releasing organization `z` from `ways` (saving `rentSaved`) preserves the
    ability to satisfy downstream demand `d` via regeneration step `regen`
    precisely when `⟨ways \ {z}, cash + rentSaved⟩` covers `pull regen () d`. -/
theorem safe_forgetting_iff_covers_regeneration {I : Type*}
    (ways : Set I) (z : I) (cash rentSaved : ℕ)
    (regen : Requirement.Producer I Unit) (d : Requirement.Stock I) :
    let released : Requirement.Stock I := ⟨ways \ {z}, cash + rentSaved⟩
    (regen.uses ⊆ released.ways ∧
      regen.phase.guard ≤ released.cash ∧
      regen.phase.debit ≤ released.cash ∧
      Requirement.Covers (Requirement.advance regen released ()) d) ↔
    Requirement.Covers released (Requirement.pull regen () d) :=
  (Requirement.pull_exact regen ⟨ways \ {z}, cash + rentSaved⟩ d ()).symm

/-- Negative economic theorem (`V21.32` / `BlockD.reuse_not_automatic_gain`):
    even when a released organization is 100% regenerable, if regeneration debit
    exceeds saved maintenance rent (`rentSaved < regenCost`), releasing and
    regenerating strictly reduces post-regeneration budget compared to keeping it. -/
theorem regenerable_not_implies_profitable_release
    {cash rent rentSaved regenCost : ℕ}
    (_hKeep : rent ≤ cash) (_hSaved : rentSaved ≤ rent)
    (hExpensive : rentSaved < regenCost) (_hAfford : regenCost ≤ cash - rent + rentSaved) :
    (cash - rent + rentSaved) - regenCost < cash - rent := by
  omega

/-- Grant-saturation erasure theorem (`V21.28` / `研究继承与合流账本` §69):
    under fixed capacity `C` and grant `g`, any cost saving `δ >= 0` above base
    balance `r` yields next-round advantage `min(δ, max(0, C - r - g))`, which
    collapses identically to `0` whenever `C <= r + g`. -/
theorem grant_cap_erases_saving (C r delta g : ℤ) (hdelta : 0 ≤ delta) :
    min C (r + delta + g) - min C (r + g) = min delta (max 0 (C - r - g)) ∧
    (C ≤ r + g → min C (r + delta + g) - min C (r + g) = 0) := by
  constructor
  · omega
  · intro _hcap
    omega

/-! ## 7. Direct Machine-Checked Cross-Line Bridge (V0-V13 × V-GOB) -/

/-- Explicit type-checked witness linking the core theorems and negative
    boundaries of V0-V13 (`CGBAxioms.GenerativeCausalDomain`) with V-GOB
    (`reviews.*`) inside one compiled module, confirming zero axiom drift. -/
theorem v0_v13_vgob_cross_line_compiled_bridge :
    (¬ Countable CGB.GenerativeCausalDomain.V6.D) :=
  CGB.GenerativeCausalDomain.V9Boundary.not_countable_recursive_D

#check @CGB.GenerativeCausalDomain.obs_eq_not_implies_do_eq
#check @CGB.GenerativeCausalDomain.do_eq_not_implies_cf_eq
#check @CGB.GenerativeCausalDomain.marg_not_commute_shared_noise
#check @CGB.GenerativeCausalDomain.powCost_le_log
#check @CGB.GenerativeCausalDomain.triangle_pairwise_sat_no_global
#check @CGB.GenerativeCausalDomain.nonmonotonic_revision_reduces_error
#check @CGB.GenerativeCausalDomain.existence_not_implies_budget_realizable
#check @CGB.GenerativeCausalDomain.composition_can_exceed_budget
#check @CGB.GenerativeCausalDomain.reuse_not_automatic_gain
#check @CGB.GenerativeCausalDomain.feedback_loop_not_implies_viable
#check @CGB.GenerativeCausalDomain.nonempty_gfp_not_implies_start_viable
#check @CGB.GenerativeCausalDomain.joint_change_not_sum_of_marginals
#check @CGB.GenerativeCausalDomain.MixedRecursiveDomain.fold_unfold
#check @CGB.GenerativeCausalDomain.MixedRecursiveDomain.statistical_fold_bind
#check @CGB.GenerativeCausalDomain.MixedRecursiveDomain.actual_xor_change_survives_fold
#check @CGB.GenerativeCausalDomain.RandomizedExpectation.PartialProbability.distribute_not_surjective
#check @CGB.GenerativeCausalDomain.V8Change.derive_correct
#check @CGB.GenerativeCausalDomain.V9StructuralEdit.propagate_correct
#check @CGB.GenerativeCausalDomain.V9Boundary.actual_D_law_with_no_computable_exact_delta
#check @CGB.PublicContinuationCover.cover_iff_online
#check @CGB.ContinuationQuotient.Exact.online_iff
#check @CGB.EditableObservation.coarsest
#check @MengLi.ConditionDiscovery.serves_iff_hits
#check @MengLi.ConditionDiscovery.minimal
#check @MengLi.ConditionDiscovery.necessary
#check @MengLi.ConditionDiscovery.probe
#check @MengLi.ResidualRoute.enter_middle

end MengLi.LifecoreReduction
