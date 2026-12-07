import CGBAxioms.GenerativeCausalDomain.KanLi_Heaven1_CausalOcean
import CGBAxioms.GenerativeCausalDomain.KanLi_Heaven7_FireClosureAndWoodSeed

/-!
# Kan-Li Plastic Process Kernel (`一气流行 · 可塑因果余代数唯一内核`)

Converges Water (`CausalOcean`), Fire (`CausalFire`), Wood (`HigherOrderCombinator`), and Metal
(`MetaRevision / Replacement`) onto **one single bidirectional primitive** `PlasticProcess`:

1. **Port-Typed Boundary Algebra (`PortTag`, `PortType`, `tryCompose`)**:
   Pointing (`need r`), phrasing (`utt r`), and Membrane dispatch (`receipt r`) are port-typed
   processes. Changing the downstream recipient (`mother` -> `calculator`) fails **at composition**
   (`port_mismatch_cannot_compose`), rather than emitting a mismatched action to patch later.
2. **Coinductive Plastic Bisimulation (`IsPlasticBisim`, `PlasticallyEquiv`, $\approx_{\text{plast}}$)**:
   Two implementations `p₁, p₂` are mutually replaceable iff:
   - forward `run` outputs match identically, **and**
   - backward `rev` returns identical upstream feedback `Fb I` and produces plastically
     bisimilar next states (`plasticBisim_refl`, `plasticBisim_symm`, `plasticBisim_trans`).
   Proves algebraic congruence under both sequential composition (`plasticBisim_congr_seq`) and
   parallel tensor (`plasticBisim_congr_par`), and explicitly separates plastic equivalence from
   behavior-only / static compiler equivalence (`behavioral_eq_not_implies_plastic_eq`).
3. **Lazy-Unpack Compiled Replacement (`lazyCompiledProcess`)**:
   Forward execution (`run`) runs strictly the fast compiled carrier (zero cold-provenance calls);
   backward revision (`rev`) preserves exact `PlasticallyEquiv` with the decomposed chain
   (`lazyCompiled_plastically_equiv_composite`), waking cold provenance on structural surprise.
4. **External Membrane Negentropy Gate (`metaReviseGate`) & `Domain B` Closure**:
   Any candidate update to a meta-process ($\mathcal{M}$ or $\mathcal{W}$) caused by `imagined`
   simulation or non-positive real net negentropy (`netNegentropyGain ≤ 0`) leaves the meta-state
   strictly unchanged; only external real Membrane receipts with strictly positive net negentropy
   advance evolution (`positive_real_negentropy_drives_evolution`), and meta-processes reside as
   first-class values inside `V5.Domain B` (`meta_process_closed_in_domain_B`).
-/

noncomputable section
open scoped BigOperators ENNReal
open OmegaCompletePartialOrder

namespace CGB.GenerativeCausalDomain.KanLi

/-! ## 1. Port-Typed Causal Interfaces & Composition Impossibility -/

/-- Fine-grained causal port tag distinguishing recipient-indexed inquiry channels, unified matter `D`,
and higher-order meta processes. -/
inductive PortTag where
  | need (recipient : String)
  | utt (recipient : String)
  | receipt (recipient : String)
  | utf8Bytes
  | matterD
  | metaRule
  | pair (left right : PortTag)
  deriving DecidableEq

/-- Full causal interface type coupling syntactic port identity with Pearl/BlockA validation tier. -/
@[ext]
structure PortType where
  tag : PortTag
  rank : ValidationLevel
  deriving DecidableEq

/-- Parallel tensor interface type. -/
def PortType.tensor (p q : PortType) : PortType :=
  ⟨.pair p.tag q.tag, p.rank⟩

/-! ## 2. Single Irreducible Primitive `PlasticProcess[I, O]` -/

/-- The single causal-matter primitive: forward execution emits a value and an addressed continuation
handle; backward revision consumes that handle together with downstream feedback `Fb O` to emit the
evolved next process state and upstream feedback `Fb I`. -/
structure PlasticProcess
    (I O : PortType) (Val Fb : PortType → Type) (C S : Type) where
  run : S → Val I → Val O × C
  rev : S → C → Fb O → S × Fb I

/-- Sequential composition of two port-compatible plastic processes: forward flow passes intermediate
value `Val M`; backward flow routes downstream feedback `Fb O` through `q.rev` into `Fb M` and
then through `p.rev` into `Fb I`. -/
def seqCompose {I M O : PortType} {Val Fb : PortType → Type} {C₁ C₂ S₁ S₂ : Type}
    (p : PlasticProcess I M Val Fb C₁ S₁)
    (q : PlasticProcess M O Val Fb C₂ S₂) :
    PlasticProcess I O Val Fb (C₁ × C₂) (S₁ × S₂) where
  run s x :=
    let r₁ := p.run s.1 x
    let r₂ := q.run s.2 r₁.1
    (r₂.1, (r₁.2, r₂.2))
  rev s c fbO :=
    let b₂ := q.rev s.2 c.2 fbO
    let b₁ := p.rev s.1 c.1 b₂.2
    ((b₁.1, b₂.1), b₁.2)

/-- Parallel tensor composition: independent forward execution and independent backward revision. -/
def parTensor {I₁ O₁ I₂ O₂ : PortType} {Val Fb : PortType → Type} {C₁ C₂ S₁ S₂ : Type}
    (splitVal : Val (PortType.tensor I₁ I₂) → Val I₁ × Val I₂)
    (outPair : Val O₁ → Val O₂ → Val (PortType.tensor O₁ O₂))
    (fbPair : Fb I₁ → Fb I₂ → Fb (PortType.tensor I₁ I₂))
    (splitFb : Fb (PortType.tensor O₁ O₂) → Fb O₁ × Fb O₂)
    (p : PlasticProcess I₁ O₁ Val Fb C₁ S₁)
    (q : PlasticProcess I₂ O₂ Val Fb C₂ S₂) :
    PlasticProcess (PortType.tensor I₁ I₂) (PortType.tensor O₁ O₂) Val Fb (C₁ × C₂) (S₁ × S₂) where
  run s x :=
    let xs := splitVal x
    let r₁ := p.run s.1 xs.1
    let r₂ := q.run s.2 xs.2
    (outPair r₁.1 r₂.1, (r₁.2, r₂.2))
  rev s c fb :=
    let fbs := splitFb fb
    let b₁ := p.rev s.1 c.1 fbs.1
    let b₂ := q.rev s.2 c.2 fbs.2
    ((b₁.1, b₂.1), fbPair b₁.2 b₂.2)

/-- Exact componentwise independence of parallel tensor revision: revising `s₁` alongside any other
partner `(s₁', c₁')` leaves the second subsystem's updated state and feedback identically equal. -/
theorem parTensor_rev_right_independent {I₁ O₁ I₂ O₂ : PortType} {Val Fb : PortType → Type}
    {C₁ C₂ S₁ S₂ : Type}
    (splitVal : Val (PortType.tensor I₁ I₂) → Val I₁ × Val I₂)
    (outPair : Val O₁ → Val O₂ → Val (PortType.tensor O₁ O₂))
    (fbPair : Fb I₁ → Fb I₂ → Fb (PortType.tensor I₁ I₂))
    (splitFb : Fb (PortType.tensor O₁ O₂) → Fb O₁ × Fb O₂)
    (p : PlasticProcess I₁ O₁ Val Fb C₁ S₁)
    (q : PlasticProcess I₂ O₂ Val Fb C₂ S₂)
    (s₁ s₁' : S₁) (s₂ : S₂) (c₁ c₁' : C₁) (c₂ : C₂) (fb : Fb (PortType.tensor O₁ O₂)) :
    ((parTensor splitVal outPair fbPair splitFb p q).rev (s₁, s₂) (c₁, c₂) fb).1.2 =
    ((parTensor splitVal outPair fbPair splitFb p q).rev (s₁', s₂) (c₁', c₂) fb).1.2 :=
  rfl

/-- Runtime port-checked wrapper demonstrating that recipient mismatch prevents composition structurally. -/
structure TypedProcessBox (Val Fb : PortType → Type) where
  inPort : PortType
  outPort : PortType
  contTy : Type
  stateTy : Type
  proc : PlasticProcess inPort outPort Val Fb contTy stateTy
  initState : stateTy

/-- Dynamic sequential composition only succeeds when `p.outPort = q.inPort`; mismatched ports
cannot compose at all (`none`). -/
def tryCompose {Val Fb : PortType → Type}
    (p q : TypedProcessBox Val Fb) : Option (TypedProcessBox Val Fb) :=
  if h : p.outPort = q.inPort then
    let qCast : PlasticProcess p.outPort q.outPort Val Fb q.contTy q.stateTy :=
      h ▸ q.proc
    some ⟨p.inPort, q.outPort, p.contTy × q.contTy, p.stateTy × q.stateTy,
      seqCompose p.proc qCast, (p.initState, q.initState)⟩
  else
    none

theorem port_mismatch_cannot_compose {Val Fb : PortType → Type}
    (p q : TypedProcessBox Val Fb) (hmis : p.outPort ≠ q.inPort) :
    tryCompose p q = none := by
  simp [tryCompose, hmis]

theorem mother_phrase_calc_send_cannot_compose {Val Fb : PortType → Type}
    (p q : TypedProcessBox Val Fb)
    (hp : p.outPort = ⟨.utt "mother", .interventional⟩)
    (hq : q.inPort = ⟨.utt "calculator", .interventional⟩) :
    tryCompose p q = none := by
  apply port_mismatch_cannot_compose
  intro heq
  rw [hp, hq] at heq
  have htag := congrArg PortType.tag heq
  simp at htag

/-! ## 3. Coinductive Plastic Bisimulation (`≈_plast`), Congruence & Separation -/

/-- `R : S₁ → S₂ → Prop` is a **Plastic Bisimulation** between two implementations of interface
`(I, O)` iff related states produce identical forward outputs and, under arbitrary downstream
feedback `Fb O`, return identical upstream feedback `Fb I` and land in related next states. -/
def IsPlasticBisim {I O : PortType} {Val Fb : PortType → Type} {C₁ C₂ S₁ S₂ : Type}
    (p₁ : PlasticProcess I O Val Fb C₁ S₁)
    (p₂ : PlasticProcess I O Val Fb C₂ S₂)
    (R : S₁ → S₂ → Prop) : Prop :=
  ∀ s₁ s₂, R s₁ s₂ →
    ∀ x : Val I,
      (p₁.run s₁ x).1 = (p₂.run s₂ x).1 ∧
      ∀ fb : Fb O,
        (p₁.rev s₁ (p₁.run s₁ x).2 fb).2 = (p₂.rev s₂ (p₂.run s₂ x).2 fb).2 ∧
        R (p₁.rev s₁ (p₁.run s₁ x).2 fb).1 (p₂.rev s₂ (p₂.run s₂ x).2 fb).1

/-- Existential coinductive plastic equivalence `p₁ @ s₁ ≈_plast p₂ @ s₂`. -/
def PlasticallyEquiv {I O : PortType} {Val Fb : PortType → Type} {C₁ C₂ S₁ S₂ : Type}
    (p₁ : PlasticProcess I O Val Fb C₁ S₁)
    (p₂ : PlasticProcess I O Val Fb C₂ S₂)
    (s₁ : S₁) (s₂ : S₂) : Prop :=
  ∃ R : S₁ → S₂ → Prop, IsPlasticBisim p₁ p₂ R ∧ R s₁ s₂

theorem plasticBisim_refl {I O : PortType} {Val Fb : PortType → Type} {C S : Type}
    (p : PlasticProcess I O Val Fb C S) (s : S) :
    PlasticallyEquiv p p s s := by
  refine ⟨fun a b => a = b, ?_, rfl⟩
  intro s₁ s₂ heq x
  subst heq
  exact ⟨rfl, fun _ => ⟨rfl, rfl⟩⟩

theorem plasticBisim_symm {I O : PortType} {Val Fb : PortType → Type} {C₁ C₂ S₁ S₂ : Type}
    {p₁ : PlasticProcess I O Val Fb C₁ S₁} {p₂ : PlasticProcess I O Val Fb C₂ S₂}
    {s₁ : S₁} {s₂ : S₂} (h : PlasticallyEquiv p₁ p₂ s₁ s₂) :
    PlasticallyEquiv p₂ p₁ s₂ s₁ := by
  rcases h with ⟨R, hR, hs⟩
  refine ⟨fun b a => R a b, ?_, hs⟩
  intro b a hab x
  obtain ⟨hout, hrev⟩ := hR a b hab x
  refine ⟨hout.symm, fun fb => ?_⟩
  obtain ⟨hfb, hnext⟩ := hrev fb
  exact ⟨hfb.symm, hnext⟩

theorem plasticBisim_trans {I O : PortType} {Val Fb : PortType → Type}
    {C₁ C₂ C₃ S₁ S₂ S₃ : Type}
    {p₁ : PlasticProcess I O Val Fb C₁ S₁}
    {p₂ : PlasticProcess I O Val Fb C₂ S₂}
    {p₃ : PlasticProcess I O Val Fb C₃ S₃}
    {s₁ : S₁} {s₂ : S₂} {s₃ : S₃}
    (h₁₂ : PlasticallyEquiv p₁ p₂ s₁ s₂) (h₂₃ : PlasticallyEquiv p₂ p₃ s₂ s₃) :
    PlasticallyEquiv p₁ p₃ s₁ s₃ := by
  rcases h₁₂ with ⟨R₁₂, hR₁₂, hs₁₂⟩
  rcases h₂₃ with ⟨R₂₃, hR₂₃, hs₂₃⟩
  refine ⟨fun a c => ∃ b, R₁₂ a b ∧ R₂₃ b c, ?_, ⟨s₂, hs₁₂, hs₂₃⟩⟩
  intro a c ⟨b, hab, hbc⟩ x
  obtain ⟨hy₁, hr₁⟩ := hR₁₂ a b hab x
  obtain ⟨hy₂, hr₂⟩ := hR₂₃ b c hbc x
  refine ⟨hy₁.trans hy₂, fun fb => ?_⟩
  obtain ⟨hf₁, hn₁⟩ := hr₁ fb
  obtain ⟨hf₂, hn₂⟩ := hr₂ fb
  exact ⟨hf₁.trans hf₂, ⟨(p₂.rev b (p₂.run b x).2 fb).1, hn₁, hn₂⟩⟩

/-- **Congruence under Sequential Composition (`串行合成同余定理`)**: replacing either upstream or
downstream sub-process with a plastically equivalent implementation preserves both forward
behavior and all future revision dynamics of the whole composite pipeline. -/
theorem plasticBisim_congr_seq {I M O : PortType} {Val Fb : PortType → Type}
    {C₁ C₂ D₁ D₂ S₁ S₂ T₁ T₂ : Type}
    {p₁ : PlasticProcess I M Val Fb C₁ S₁} {p₂ : PlasticProcess I M Val Fb C₂ S₂}
    {q₁ : PlasticProcess M O Val Fb D₁ T₁} {q₂ : PlasticProcess M O Val Fb D₂ T₂}
    {s₁ : S₁} {s₂ : S₂} {t₁ : T₁} {t₂ : T₂}
    (hp : PlasticallyEquiv p₁ p₂ s₁ s₂) (hq : PlasticallyEquiv q₁ q₂ t₁ t₂) :
    PlasticallyEquiv (seqCompose p₁ q₁) (seqCompose p₂ q₂) (s₁, t₁) (s₂, t₂) := by
  rcases hp with ⟨Rp, hRp, hsp⟩
  rcases hq with ⟨Rq, hRq, htq⟩
  refine ⟨fun ab₁ ab₂ => Rp ab₁.1 ab₂.1 ∧ Rq ab₁.2 ab₂.2, ?_, ⟨hsp, htq⟩⟩
  intro ⟨a₁, b₁⟩ ⟨a₂, b₂⟩ ⟨ha, hb⟩ x
  obtain ⟨hmid, hrevp⟩ := hRp a₁ a₂ ha x
  have hmidEq : (p₁.run a₁ x).1 = (p₂.run a₂ x).1 := hmid
  obtain ⟨hout, hrevq⟩ := hRq b₁ b₂ hb (p₁.run a₁ x).1
  have hqrun : (q₁.run b₁ (p₁.run a₁ x).1).1 = (q₂.run b₂ (p₂.run a₂ x).1).1 := by
    rw [← hmidEq]; exact hout
  refine ⟨hqrun, fun fbO => ?_⟩
  have hqrev := hrevq fbO
  have hqrev_rw :
      q₂.rev b₂ (q₂.run b₂ (p₁.run a₁ x).1).2 fbO =
      q₂.rev b₂ (q₂.run b₂ (p₂.run a₂ x).1).2 fbO := by
    rw [hmidEq]
  have hfbM :
      (q₁.rev b₁ (q₁.run b₁ (p₁.run a₁ x).1).2 fbO).2 =
      (q₂.rev b₂ (q₂.run b₂ (p₂.run a₂ x).1).2 fbO).2 := by
    simpa [hqrev_rw] using hqrev.1
  have hqstate :
      Rq (q₁.rev b₁ (q₁.run b₁ (p₁.run a₁ x).1).2 fbO).1
         (q₂.rev b₂ (q₂.run b₂ (p₂.run a₂ x).1).2 fbO).1 := by
    simpa [hqrev_rw] using hqrev.2
  obtain ⟨hfbI, hpstate⟩ := hrevp (q₁.rev b₁ (q₁.run b₁ (p₁.run a₁ x).1).2 fbO).2
  have hprev_rw :
      p₂.rev a₂ (p₂.run a₂ x).2 (q₁.rev b₁ (q₁.run b₁ (p₁.run a₁ x).1).2 fbO).2 =
      p₂.rev a₂ (p₂.run a₂ x).2 (q₂.rev b₂ (q₂.run b₂ (p₂.run a₂ x).1).2 fbO).2 := by
    rw [hfbM]
  dsimp [seqCompose]
  refine ⟨?_, ⟨?_, hqstate⟩⟩
  · simpa [hprev_rw] using hfbI
  · simpa [hprev_rw] using hpstate

/-- **Congruence under Parallel Tensor (`并行积同余定理`)**. -/
theorem plasticBisim_congr_par {I₁ O₁ I₂ O₂ : PortType} {Val Fb : PortType → Type}
    {C₁ C₂ D₁ D₂ S₁ S₂ T₁ T₂ : Type}
    (splitVal : Val (PortType.tensor I₁ I₂) → Val I₁ × Val I₂)
    (outPair : Val O₁ → Val O₂ → Val (PortType.tensor O₁ O₂))
    (fbPair : Fb I₁ → Fb I₂ → Fb (PortType.tensor I₁ I₂))
    (splitFb : Fb (PortType.tensor O₁ O₂) → Fb O₁ × Fb O₂)
    {p₁ : PlasticProcess I₁ O₁ Val Fb C₁ S₁} {p₂ : PlasticProcess I₁ O₁ Val Fb C₂ S₂}
    {q₁ : PlasticProcess I₂ O₂ Val Fb D₁ T₁} {q₂ : PlasticProcess I₂ O₂ Val Fb D₂ T₂}
    {s₁ : S₁} {s₂ : S₂} {t₁ : T₁} {t₂ : T₂}
    (hp : PlasticallyEquiv p₁ p₂ s₁ s₂) (hq : PlasticallyEquiv q₁ q₂ t₁ t₂) :
    PlasticallyEquiv
      (parTensor splitVal outPair fbPair splitFb p₁ q₁)
      (parTensor splitVal outPair fbPair splitFb p₂ q₂)
      (s₁, t₁) (s₂, t₂) := by
  rcases hp with ⟨Rp, hRp, hsp⟩
  rcases hq with ⟨Rq, hRq, htq⟩
  refine ⟨fun ab₁ ab₂ => Rp ab₁.1 ab₂.1 ∧ Rq ab₁.2 ab₂.2, ?_, ⟨hsp, htq⟩⟩
  intro ⟨a₁, b₁⟩ ⟨a₂, b₂⟩ ⟨ha, hb⟩ x
  obtain ⟨hy₁, hr₁⟩ := hRp a₁ a₂ ha (splitVal x).1
  obtain ⟨hy₂, hr₂⟩ := hRq b₁ b₂ hb (splitVal x).2
  dsimp [parTensor]
  refine ⟨by rw [hy₁, hy₂], fun fb => ?_⟩
  obtain ⟨hfb₁, hs₁⟩ := hr₁ (splitFb fb).1
  obtain ⟨hfb₂, hs₂⟩ := hr₂ (splitFb fb).2
  exact ⟨by rw [hfb₁, hfb₂], ⟨hs₁, hs₂⟩⟩

/-- **Strict Separation Theorem (`行为等价 ≠ 可塑等价`)**: two processes can match identically on
every observable input at initialization (`run 0 x = run 0 x` for all `x`), yet fail plastic
bisimulation because feedback revision updates their future trajectories differently. -/
theorem behavioral_eq_not_implies_plastic_eq :
    ∃ (I O : PortType) (Val Fb : PortType → Type) (p₁ p₂ : PlasticProcess I O Val Fb ℕ ℕ),
      (∀ x : Val I, (p₁.run 0 x).1 = (p₂.run 0 x).1) ∧
      ¬ PlasticallyEquiv p₁ p₂ 0 0 := by
  let I : PortType := ⟨.matterD, .interventional⟩
  let O : PortType := ⟨.matterD, .interventional⟩
  let Val : PortType → Type := fun _ => ℕ
  let Fb : PortType → Type := fun _ => ℕ
  let p₁ : PlasticProcess I O Val Fb ℕ ℕ :=
    { run := fun s x => (if s = 0 then x else x + 1, x)
      rev := fun s _ fb => (if fb = 0 then s else 1, fb) }
  let p₂ : PlasticProcess I O Val Fb ℕ ℕ :=
    { run := fun _ x => (x, x)
      rev := fun _ _ fb => (0, fb) }
  refine ⟨I, O, Val, Fb, p₁, p₂, fun x => rfl, ?_⟩
  rintro ⟨R, hR, h00⟩
  obtain ⟨_, hrev0⟩ := hR 0 0 h00 0
  have h1 := (hrev0 1).2
  have hrun := (hR 1 0 h1 0).1
  simp [p₁, p₂] at hrun

/-! ## 4. Lazy-Unpack Compiled Replacement (`惰性解包编译替换定理`) -/

/-- State carried by a lazy-compiled fast implementation of a composite chain: active forward calls
hit only `fastState`; `coldState` rests inert until a structural counterexample breaks local
commutation and triggers cold-provenance unpack & re-compilation. -/
structure LazyState (Sf S₁ S₂ : Type) where
  fastState : Sf
  coldState : S₁ × S₂

/-- Constructs a lazy-compiled replacement process wrapping a fast carrier `h` and inert cold
provenance `(p, q)` together with a structural sync witness `sync : S₁ × S₂ → Sf` invoked only when
local commutation breaks during `rev`. Forward `run` NEVER calls `p.run` or `q.run`. -/
def lazyCompiledProcess {I M O : PortType} {Val Fb : PortType → Type}
    {Cf C₁ C₂ Sf S₁ S₂ : Type}
    (p : PlasticProcess I M Val Fb C₁ S₁)
    (q : PlasticProcess M O Val Fb C₂ S₂)
    (h : PlasticProcess I O Val Fb Cf Sf)
    (sync : S₁ × S₂ → Sf) :
    PlasticProcess I O Val Fb (Cf × Val I) (LazyState Sf S₁ S₂) where
  run st x :=
    let rf := h.run st.fastState x
    (rf.1, (rf.2, x))
  rev st cont fb :=
    let revCold := (seqCompose p q).rev st.coldState
      ((p.run st.coldState.1 cont.2).2, (q.run st.coldState.2 (p.run st.coldState.1 cont.2).1).2) fb
    (⟨sync revCold.1, revCold.1⟩, revCold.2)

/-- Forward `run` of `lazyCompiledProcess` depends exclusively on `fastState` (old composite compute
is turned off during forward evaluation). -/
theorem lazyCompiled_run_uses_only_fast {I M O : PortType} {Val Fb : PortType → Type}
    {Cf C₁ C₂ Sf S₁ S₂ : Type}
    (p : PlasticProcess I M Val Fb C₁ S₁)
    (q : PlasticProcess M O Val Fb C₂ S₂)
    (h : PlasticProcess I O Val Fb Cf Sf)
    (sync : S₁ × S₂ → Sf)
    (f : Sf) (c₁ : S₁ × S₂) (x : Val I) :
    ((lazyCompiledProcess p q h sync).run ⟨f, c₁⟩ x).1 = (h.run f x).1 :=
  rfl

/-- **Lazy-Compiled Replacement Soundness (`编译态与原组合链可塑等价`)**: whenever `sync` preserves
forward equivalence `(h.run (sync st) x).1 = ((seqCompose p q).run st x).1`, the compiled fast
process with inert cold provenance is **plastically bisimilar** to the original composite chain! -/
theorem lazyCompiled_plastically_equiv_composite {I M O : PortType} {Val Fb : PortType → Type}
    {Cf C₁ C₂ Sf S₁ S₂ : Type}
    (p : PlasticProcess I M Val Fb C₁ S₁)
    (q : PlasticProcess M O Val Fb C₂ S₂)
    (h : PlasticProcess I O Val Fb Cf Sf)
    (sync : S₁ × S₂ → Sf)
    (hsync : ∀ (st : S₁ × S₂) (x : Val I),
      (h.run (sync st) x).1 = ((seqCompose p q).run st x).1)
    (st₀ : S₁ × S₂) :
    PlasticallyEquiv
      (lazyCompiledProcess p q h sync)
      (seqCompose p q)
      ⟨sync st₀, st₀⟩ st₀ := by
  refine ⟨fun lst cst => lst = ⟨sync cst, cst⟩, ?_, rfl⟩
  intro lst cst hrel x
  subst hrel
  refine ⟨hsync cst x, fun fb => ?_⟩
  dsimp [lazyCompiledProcess, seqCompose]
  exact ⟨rfl, rfl⟩

/-! ## 5. External Membrane Negentropy Gate & `Domain B` Meta-Closure -/

/-- Physical origin of feedback reaching a process across the Membrane boundary. -/
inductive EvidenceOrigin where
  | realMembrane
  | imagined
  | historicalReplay
  deriving DecidableEq

/-- Thermodynamic / epistemic gate outcome carried on meta-process feedback: records evidence
origin (`realMembrane | imagined | historicalReplay`), realized gain, and metabolic cost. -/
structure MetaNegentropySignal where
  origin : EvidenceOrigin
  realizedGain : ℝ
  metabolicCost : ℝ

def MetaNegentropySignal.netNegentropyGain (sig : MetaNegentropySignal) : ℝ :=
  sig.realizedGain - sig.metabolicCost

/-- **External Membrane Negentropy Gate (`外部界膜负熵闸门`)**: a meta-revision / meta-generation
process (`ℳ` or `𝒲`) adopts candidate `cand` iff feedback came from the real external Membrane
(`EvidenceOrigin.realMembrane`) **and** delivered strictly positive net negentropy
(`gain - cost > 0`); otherwise the previous meta-state is preserved verbatim (automatic rollback). -/
def metaReviseGate {M : Type*} (cur cand : M) (sig : MetaNegentropySignal) : M :=
  if sig.origin = .realMembrane ∧ 0 < sig.netNegentropyGain then cand else cur

theorem imagined_meta_edit_zero_effect {M : Type*} (cur cand : M) (sig : MetaNegentropySignal)
    (himg : sig.origin = .imagined) :
    metaReviseGate cur cand sig = cur := by
  unfold metaReviseGate
  split_ifs with h
  · exfalso
    rw [himg] at h
    cases h.1
  · rfl

theorem nonpositive_negentropy_rollback {M : Type*} (cur cand : M) (sig : MetaNegentropySignal)
    (hle : sig.netNegentropyGain ≤ 0) :
    metaReviseGate cur cand sig = cur := by
  unfold metaReviseGate
  split_ifs with h
  · exact absurd h.2 (not_lt_of_ge hle)
  · rfl

theorem positive_real_negentropy_drives_evolution {M : Type*} (cur cand : M)
    (sig : MetaNegentropySignal)
    (hreal : sig.origin = .realMembrane)
    (hpos : 0 < sig.netNegentropyGain) :
    metaReviseGate cur cand sig = cand := by
  unfold metaReviseGate
  split_ifs with h
  · rfl
  · exact absurd ⟨hreal, hpos⟩ h

section MetaDomainBClosure

open MixedRecursiveDomain OrderedPartiality RandomizedExpectation GeneratedOmegaQBS

local instance kernelLiftCPO (X : Type*) [OmegaCompletePartialOrder X] :
    OmegaCompletePartialOrder (WithBot X) := orderedWithBotCPO X
local instance kernelScalarCPO : OmegaCompletePartialOrder ℝ≥0∞ := scalarCPO
local instance kernelCarrierCPO {A : Type*} [OmegaCompletePartialOrder A] (s : Set (ℝ → A)) :
    OmegaCompletePartialOrder (Carrier s) := carrierCPO s

/-- Higher-order Wood generator `𝒲` (`Domain B → (Domain B → Domain B)`) and Metal meta-reviser
`ℳ` embed into and recover losslessly inside the unified `V5.Domain B` reflexive semantic space. -/
def metaEndoInDomain {B : Obj.{u}}
    (metaOp : OmegaQBSHom (domainSpace B) (statisticalSpace (domainSpace B))) : Domain B :=
  (fold B).toHom (.inr (.inr metaOp))

theorem meta_process_closed_in_domain_B {B : Obj.{u}}
    (metaOp : OmegaQBSHom (domainSpace B) (statisticalSpace (domainSpace B))) :
    (unfoldDomain B).toHom (metaEndoInDomain metaOp) = .inr (.inr metaOp) :=
  higherOrder_morphism_embed_recover metaOp

end MetaDomainBClosure

end CGB.GenerativeCausalDomain.KanLi
