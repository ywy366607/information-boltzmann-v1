import CGBAxioms.GenerativeCausalDomain.KanLi_Heaven1_CausalOcean
import CGBAxioms.GenerativeCausalDomain.V11_ProtocolBridge
import CGBAxioms.GenerativeCausalDomain.V12_GoalDirectedTool
import CGBAxioms.GenerativeCausalDomain.V13_ShadowActionContract

/-!
# Kan-Li Heaven 7 (`天七成之`): Feedback Section Closure (`p ∘ k = id_B`), End-to-End 5-Stage Action Continuity & Metabolic Replacement

Completes the Heaven-1 ↔ Earth-6 ↔ Earth-2 ↔ Heaven-7 loop as **one unified closed-loop system**:
1. `FeedbackSectionClosureAndOpenProcess`: defines the addressed epistemic commitment space `B`,
   the dependent action-emission section `k : B → AuthorizedContract`, the Membrane receipt
   retraction `p : VerifiedReceipt → B`, proves control-coalgebra **Feedback Section Closure**
   (`p ∘ k = id_B`), and instantiates the coupled Water–State–Fire body as a `Core.OpenProcess`.
2. `EndToEndFiveStageActionContinuity`: proves in **one single unbroken theorem**
   (`action_continuity_end_to_end`) the full 5-stage causal chain:
     `Unresolved Droplet ⟨c, v⟩ ∈ Ocean₀`
       `→ Conditioned Proposal`
       `→ Authorized Membrane Dispatch to R`
       `→ Async Multi-Span Membrane Arrival (under N blackhole zombies + arbitrary ambient spans)`
       `→ Settled Successor Version ⟨c, v + 1⟩ ∈ Ocean₁`
   guaranteeing zero recipient drift, exact `p ∘ k = id_B` provenance recovery, `LineageClosed`
   preservation, zero unrelated droplet perturbation, ambient-span invariance, and 100% calm-credit
   survival.
3. `IteratedClosedLoopCommutativity`: multi-step transport–revision drift bound and exact zero-drift
   corollary across arbitrary revision horizons.
4. `GenerationAndMetabolicContinuity`: unifies `V4–V5` higher-order statistical composition in
   `Domain B` (`woodComposeNode` + `V5.statistical_fold_bind`) with `BlockD` realization cost
   contraction (`cheaper_realization_preserves_contract` + `reuse_amortization_crossover`), proving
   that learned higher-order compositions legitimately retire expensive brute-force inquiry paths.
-/

noncomputable section
open scoped BigOperators ENNReal
open OmegaCompletePartialOrder

namespace CGB.GenerativeCausalDomain.KanLi

abbrev PortId := ℕ
abbrev ActionId := ℕ

/-! ## 1. Dependent Recipient Fiber & Feedback Section Closure (`p ∘ k = id_B`) -/

/-- Addressed epistemic commitment `B`: binds the originating holon `(cid, ver)` to its conditioned
target recipients, utterance code, and frozen temporal pre-state anchor. -/
@[ext]
structure EpistemicCommitment where
  originVid : VersionId
  recipients : List PortId
  utteranceCode : ℕ
  temporalStateAnchor : ℕ
  deriving DecidableEq

/-- Authorized in-flight Membrane contract emitted into the contact lane. -/
@[ext]
structure AuthorizedContract where
  actionId : ActionId
  originVid : VersionId
  dispatchedRecipients : List PortId
  utteranceCode : ℕ
  temporalStateAnchor : ℕ
  deriving DecidableEq

/-- Verified Membrane receipt pairing an arriving world span with its matched authorized contract. -/
structure VerifiedReceipt (Obs : Type*) where
  contract : AuthorizedContract
  responderPort : PortId
  observation : Obs

/-- Forward dependent action-emission section `k : B → AuthorizedContract` (parameterized by fresh `aid`). -/
def emitContractSection (aid : ActionId) (b : EpistemicCommitment) : AuthorizedContract where
  actionId := aid
  originVid := b.originVid
  dispatchedRecipients := b.recipients
  utteranceCode := b.utteranceCode
  temporalStateAnchor := b.temporalStateAnchor

/-- Backward receipt-settlement projection `p : VerifiedReceipt Obs → B` recovering the exact
epistemic commitment to revise in `ParametricOcean`. -/
def settleCommitmentProj {Obs : Type*} (rec : VerifiedReceipt Obs) : EpistemicCommitment where
  originVid := rec.contract.originVid
  recipients := rec.contract.dispatchedRecipients
  utteranceCode := rec.contract.utteranceCode
  temporalStateAnchor := rec.contract.temporalStateAnchor

/-- **Control-Coalgebra Feedback Section Closure (`p ∘ k = id_B`)**:
For every epistemic commitment `b ∈ B`, emitting an action via `k = emitContractSection aid` and
projecting any verified Membrane receipt back via `p = settleCommitmentProj` recovers `b` identically
(`p ∘ k = id_B`) — same causal identity, same pre-version, same conditioned recipients, same temporal
state anchor. -/
theorem feedback_section_closure {Obs : Type*} (aid : ActionId) (pPort : PortId) (obs : Obs) :
    (fun b : EpistemicCommitment =>
      settleCommitmentProj ⟨emitContractSection aid b, pPort, obs⟩) = id := by
  funext b
  cases b
  rfl

/-- Pointwise form of `p ∘ k = id_B`. -/
theorem feedback_section_closure_apply {Obs : Type*} (aid : ActionId) (b : EpistemicCommitment)
    (pPort : PortId) (obs : Obs) :
    settleCommitmentProj ⟨emitContractSection aid b, pPort, obs⟩ = b := by
  cases b
  rfl

/-- Recipient-conditioned Fire proposal tethered to an Ocean obligation or unresolved holon version. -/
structure FireProposal where
  proposalId : ℕ
  obligationVid : VersionId
  targetRecipients : List PortId
  bindingPayload : VersionId × List PortId × ℕ
  temporalStateAnchor : ℕ := 0
  isImagined : Bool
  actionCost : ℝ

def dependentSectionProposal (pid : ℕ) (obl : OpenObligationNode)
    (recipients : List PortId) (utteranceCode : ℕ) (cost : ℝ) (stateAnchor : ℕ := 0) :
    FireProposal where
  proposalId := pid
  obligationVid := obl.vid
  targetRecipients := recipients
  bindingPayload := (obl.vid, recipients, utteranceCode)
  temporalStateAnchor := stateAnchor
  isImagined := false
  actionCost := cost

/-- Constructs a dependent proposal directly from an unresolved `HolonNode α` in `ParametricOcean α`. -/
def proposeFromHolon {α : Type*} (pid : ℕ) (d : HolonNode α)
    (recipients : List PortId) (utteranceCode : ℕ) (cost : ℝ) (stateAnchor : ℕ := 0) :
    FireProposal where
  proposalId := pid
  obligationVid := d.vid
  targetRecipients := recipients
  bindingPayload := (d.vid, recipients, utteranceCode)
  temporalStateAnchor := stateAnchor
  isImagined := false
  actionCost := cost

def dispatchGateVid (targetVid : VersionId) (budget : ℝ) (prop : FireProposal)
    (actualRecipients : List PortId) : Bool :=
  (!prop.isImagined) &&
    decide (prop.obligationVid = targetVid) &&
    decide (prop.bindingPayload.1 = targetVid) &&
    decide (prop.bindingPayload.2.1 = prop.targetRecipients) &&
    decide (prop.targetRecipients = actualRecipients) &&
    (!actualRecipients.isEmpty) &&
    decide (prop.actionCost ≤ budget)

def dispatchGate (obl : OpenObligationNode) (budget : ℝ) (prop : FireProposal)
    (actualRecipients : List PortId) : Bool :=
  dispatchGateVid obl.vid budget prop actualRecipients

theorem dependent_fire_zero_recipient_drift (pid : ℕ) (obl : OpenObligationNode)
    (recipients actual : List PortId) (utteranceCode : ℕ) (cost budget : ℝ)
    (h : dispatchGate obl budget
      (dependentSectionProposal pid obl recipients utteranceCode cost) actual = true) :
    (dependentSectionProposal pid obl recipients utteranceCode cost).isImagined = false ∧
      actual = recipients ∧
      (dependentSectionProposal pid obl recipients utteranceCode cost).obligationVid = obl.vid ∧
      (dependentSectionProposal pid obl recipients utteranceCode cost).bindingPayload.2.1 =
        actual := by
  unfold dispatchGate dispatchGateVid dependentSectionProposal at h
  simp only [Bool.and_eq_true, decide_eq_true_eq, Bool.not_eq_true'] at h
  rcases h with ⟨⟨⟨⟨⟨⟨_, _⟩, _⟩, _⟩, hrec⟩, _⟩, _⟩
  exact ⟨rfl, hrec.symm, rfl, hrec⟩

theorem imagined_proposal_never_dispatched (obl : OpenObligationNode) (budget : ℝ)
    (prop : FireProposal) (actual : List PortId) (himg : prop.isImagined = true) :
    dispatchGate obl budget prop actual = false := by
  simp [dispatchGate, dispatchGateVid, himg]

structure DecoupledDispatch where
  draftTarget : PortId
  dispatchedTarget : PortId

theorem decoupled_draft_dispatch_admits_mismatch :
    ∃ d : DecoupledDispatch, d.draftTarget ≠ d.dispatchedTarget :=
  ⟨⟨0, 1⟩, by decide⟩

/-! ## 2. Asynchronous Multi-Span Membrane & Blackhole Zombie Immunity -/

inductive LaneEntry where
  | contactOut (aid : ActionId) (settled : Bool)
  | calmIn (did : ActionId)
  deriving DecidableEq

def dropFirstCalmIn : List LaneEntry → List LaneEntry
  | [] => []
  | .calmIn _ :: tl => tl
  | hd :: tl => hd :: dropFirstCalmIn tl

def boundedSharedRecordCalmIn (cap : ℕ) (entries : List LaneEntry) (did : ActionId) :
    List LaneEntry :=
  let kept := if entries.length ≥ cap then dropFirstCalmIn entries else entries
  kept ++ [.calmIn did]

private theorem dropFirstCalmIn_append_calm (xs : List LaneEntry)
    (hnone : ∀ e ∈ xs, ∀ d, e ≠ .calmIn d) (d0 : ActionId) :
    dropFirstCalmIn (xs ++ [.calmIn d0]) = xs := by
  induction xs with
  | nil => simp [dropFirstCalmIn]
  | cons hd tl ih =>
    cases hd with
    | calmIn d => exact absurd rfl (hnone (.calmIn d) List.mem_cons_self d)
    | contactOut a s =>
      simp only [List.cons_append, dropFirstCalmIn]
      congr 1
      exact ih (fun e he d => hnone e (List.mem_cons_of_mem _ he) d)

theorem bounded_shared_fifo_zombie_starvation (zombies : List ActionId) (didNew : ActionId)
    (hne : didNew ≠ 0) :
    let zombieEntries : List LaneEntry := zombies.map (fun a => .contactOut a false)
    let before : List LaneEntry := zombieEntries ++ [.calmIn 0]
    let after := boundedSharedRecordCalmIn zombies.length before didNew
    .calmIn 0 ∈ before ∧ .calmIn 0 ∉ after := by
  intro zombieEntries before after
  have hmem : LaneEntry.calmIn 0 ∈ before := by simp [before]
  have hlen : before.length ≥ zombies.length := by simp [before, zombieEntries]
  have hnone : ∀ e ∈ zombieEntries, ∀ d, e ≠ .calmIn d := by
    intro e he d
    simp only [zombieEntries, List.mem_map] at he
    rcases he with ⟨a, _, rfl⟩
    simp
  have hdrop : dropFirstCalmIn before = zombieEntries :=
    dropFirstCalmIn_append_calm zombieEntries hnone 0
  refine ⟨hmem, ?_⟩
  simp only [after, boundedSharedRecordCalmIn, hlen, ↓reduceIte, hdrop, List.mem_append,
    List.mem_singleton]
  rintro (hbad | hbad2)
  · exact hnone (.calmIn 0) hbad 0 rfl
  · injection hbad2 with hd
    exact hne hd.symm

/-- Dual-lane unbounded Ocean ledger isolating calm attention from external contact contracts. -/
structure OceanLedger where
  calmPending : List ActionId
  contactPool : List (ActionId × List PortId)
  contracts : List AuthorizedContract := []

def insertBlackholeBatch (L : OceanLedger) (zombies : List (ActionId × List PortId)) :
    OceanLedger :=
  { L with contactPool := L.contactPool ++ zombies }

theorem ocean_isolated_lanes_zero_starvation (L : OceanLedger)
    (zombies : List (ActionId × List PortId)) :
    (insertBlackholeBatch L zombies).calmPending = L.calmPending := rfl

/-- Single span inside an asynchronous multi-span `MembraneBatch`, carrying parametric observation `Obs`. -/
structure ParametricSpan (Obs : Type*) where
  eventId : ℕ
  port : PortId
  replyTo : Option ActionId
  obs : Obs

abbrev MembraneSpan := ParametricSpan ℝ

def isTargetParamSpan {Obs : Type*} (aid : ActionId) (p : PortId) (sp : ParametricSpan Obs) : Bool :=
  decide (sp.replyTo = some aid) && decide (sp.port = p)

def isTargetSpan (aid : ActionId) (p : PortId) (sp : MembraneSpan) : Bool :=
  isTargetParamSpan aid p sp

def demuxTargetParamSpans {Obs : Type*} (aid : ActionId) (p : PortId)
    (batch : List (ParametricSpan Obs)) : List (ParametricSpan Obs) :=
  batch.filter (isTargetParamSpan aid p)

def demuxTargetSpans (aid : ActionId) (p : PortId) (batch : List MembraneSpan) :
    List MembraneSpan :=
  demuxTargetParamSpans aid p batch

theorem multispan_demux_ambient_invariance_param {Obs : Type*} (aid : ActionId) (p : PortId)
    (batch : List (ParametricSpan Obs)) :
    demuxTargetParamSpans aid p batch =
      demuxTargetParamSpans aid p (batch.filter (fun sp => sp.replyTo.isSome)) := by
  unfold demuxTargetParamSpans
  rw [List.filter_filter]
  congr 1
  funext sp
  cases hrep : sp.replyTo with
  | none => simp [isTargetParamSpan, hrep]
  | some _ => simp [isTargetParamSpan, hrep]

theorem multispan_demux_ambient_invariance (aid : ActionId) (p : PortId)
    (batch : List MembraneSpan) :
    demuxTargetSpans aid p batch =
      demuxTargetSpans aid p (batch.filter (fun sp => sp.replyTo.isSome)) :=
  multispan_demux_ambient_invariance_param aid p batch

structure MultiContract where
  aid : ActionId
  pending : List PortId
  settled : List PortId

def settlePort (c : MultiContract) (p : PortId) : MultiContract :=
  { c with
    pending := c.pending.filter (fun q => decide (q ≠ p))
    settled := p :: c.settled }

private theorem filter_ne_length_lt {α : Type*} [DecidableEq α] (xs : List α) (p : α)
    (hmem : p ∈ xs) :
    (xs.filter (fun q => decide (q ≠ p))).length < xs.length := by
  induction xs with
  | nil => simp at hmem
  | cons hd tl ih =>
    simp only [List.mem_cons] at hmem
    by_cases h : hd = p
    · subst h
      simp only [List.filter_cons, ne_eq, not_true_eq_false, decide_false, Bool.false_eq_true,
        ↓reduceIte, List.length_cons]
      exact Nat.lt_succ_of_le (List.length_filter_le _ _)
    · have htl : p ∈ tl := hmem.resolve_left (Ne.symm h)
      simp only [List.filter_cons, ne_eq, h, not_false_eq_true, decide_true, ↓reduceIte,
        List.length_cons]
      exact Nat.succ_lt_succ (ih htl)

theorem partial_receipt_monotone (c : MultiContract) (p : PortId) (hp : p ∈ c.pending) :
    (settlePort c p).settled.length = c.settled.length + 1 ∧
      (settlePort c p).pending.length < c.pending.length :=
  ⟨rfl, filter_ne_length_lt c.pending p hp⟩

/-! ## 3. Coupled Body–Membrane `OpenProcess` & Unbroken 5-Stage End-to-End Action Continuity -/

/-- Unified living body state `(ocean, temporalState, ledger)` evolving as a single `Core.OpenProcess`. -/
structure BodyLifeState (α State : Type*) where
  ocean : ParametricOcean α
  temporalState : State
  ledger : OceanLedger

/-- Authorizes a dependent proposal against `targetVid` and budget, emitting an `AuthorizedContract`
via `k = emitContractSection` into `ledger.contracts` when admitted. -/
def authorizeHolonDispatch {α : Type*} (ocean : ParametricOcean α) (L : OceanLedger)
    (targetVid : VersionId) (budget : ℝ) (aid : ActionId)
    (prop : FireProposal) (actualRecipients : List PortId) :
    Option (AuthorizedContract × OceanLedger) :=
  if dispatchGateVid targetVid budget prop actualRecipients &&
      ocean.nodes.any (fun n => decide (n.vid = targetVid)) then
    let commitment : EpistemicCommitment :=
      ⟨prop.obligationVid, actualRecipients, prop.bindingPayload.2.2, prop.temporalStateAnchor⟩
    let contract := emitContractSection aid commitment
    some (contract, { L with
      contactPool := (aid, actualRecipients) :: L.contactPool
      contracts := contract :: L.contracts })
  else
    none

/-- Settles a verified receipt back into `ParametricOcean α` via `p = settleCommitmentProj`:
locates the originating holon `originVid = ⟨c, v⟩`, marks `⟨c, v⟩` superseded by `⟨c, v + 1⟩`,
and appends the revised interventional successor version `⟨c, v + 1⟩` pinned to `⟨c, v⟩`! -/
def settleContractReceiptIntoOcean {α Obs : Type*}
    (revisePayload : α → PortId → Obs → α)
    (ocean : ParametricOcean α) (rec : VerifiedReceipt Obs) : ParametricOcean α :=
  let b := settleCommitmentProj rec
  let oldVid := b.originVid
  let newVid : VersionId := ⟨oldVid.cid, oldVid.ver + 1⟩
  match ocean.nodes.find? (fun n => decide (n.vid = oldVid)) with
  | none => ocean
  | some orig =>
    let supOcean := ocean.supersedeVersion oldVid newVid
    let successor : HolonNode α := {
      vid := newVid
      parents := [oldVid]
      trackingParents := orig.trackingParents
      supersededBy := none
      epistemic := {
        level := .interventional
        supportCount := orig.epistemic.supportCount + 1
        hasCounterexample := orig.epistemic.hasCounterexample
        validTruth := true
      }
      economic := orig.economic
      residency := orig.residency
      payload := revisePayload orig.payload rec.responderPort rec.observation
    }
    supOcean.insertNode successor

/-- Demultiplexes an asynchronous multi-span batch for contract `contract` on responder `pPort`
and settles the first matching directed reply span into `ocean` (leaving `ocean` unchanged if not yet arrived). -/
def settleAsyncBatchForContract {α Obs : Type*}
    (revisePayload : α → PortId → Obs → α)
    (ocean : ParametricOcean α) (contract : AuthorizedContract) (pPort : PortId)
    (batch : List (ParametricSpan Obs)) : ParametricOcean α :=
  match demuxTargetParamSpans contract.actionId pPort batch with
  | [] => ocean
  | sp :: _ => settleContractReceiptIntoOcean revisePayload ocean ⟨contract, pPort, sp.obs⟩

/-- Coupled Body–Membrane single-tick `Core.OpenProcess` advancing `(ocean, temporalState, ledger)`
under incoming multi-span Membrane batches and outgoing contract commands. -/
def kanliCoupledOpenProcess {α State Obs : Type*}
    (stepTemporal : State → List (ParametricSpan Obs) → State)
    (revisePayload : α → PortId → Obs → α) :
    OpenProcess (BodyLifeState α State)
      (AuthorizedContract × PortId × List (ParametricSpan Obs))
      (EpistemicCommitment × State) Unit where
  eval := fun ⟨body, ⟨contract, pPort, batch⟩⟩ _ =>
    let nextState := stepTemporal body.temporalState batch
    let nextOcean := settleAsyncBatchForContract revisePayload body.ocean contract pPort batch
    let recoveredCommitment :=
      settleCommitmentProj (Obs := Option Obs) ⟨contract, pPort, (demuxTargetParamSpans contract.actionId pPort batch).head?.map (·.obs)⟩
    ((recoveredCommitment, nextState), ⟨nextOcean, nextState, body.ledger⟩)

private theorem supersedeVersion_preserves_lineageClosed {α : Type*}
    (ocean : ParametricOcean α) (oldVid newVid : VersionId)
    (hclosed : ocean.LineageClosed) :
    (ocean.supersedeVersion oldVid newVid).LineageClosed := by
  intro m hm
  simp only [ParametricOcean.supersedeVersion, List.mem_map] at hm
  rcases hm with ⟨m0, hm0Mem, rfl⟩
  obtain ⟨hP, hT⟩ := hclosed m0 hm0Mem
  constructor
  · intro p hpMem
    have hp0 : p ∈ m0.parents := by
      by_cases h : m0.vid = oldVid <;> simpa [h] using hpMem
    obtain ⟨q, hqMem, hqEq⟩ := hP p hp0
    refine ⟨if q.vid = oldVid then { q with supersededBy := some newVid } else q,
      List.mem_map.mpr ⟨q, hqMem, rfl⟩, ?_⟩
    split_ifs <;> simp [hqEq]
  · intro c hcMem
    have hc0 : c ∈ m0.trackingParents := by
      by_cases h : m0.vid = oldVid <;> simpa [h] using hcMem
    obtain ⟨q, hqMem, hqEq⟩ := hT c hc0
    refine ⟨if q.vid = oldVid then { q with supersededBy := some newVid } else q,
      List.mem_map.mpr ⟨q, hqMem, rfl⟩, ?_⟩
    split_ifs <;> simp [hqEq]

private theorem find_unique_vid {α : Type*} (nodes : List (HolonNode α)) (d : HolonNode α)
    (hmem : d ∈ nodes) (huniq : ∀ m ∈ nodes, m.vid = d.vid → m = d) :
    nodes.find? (fun n => decide (n.vid = d.vid)) = some d := by
  induction nodes with
  | nil => simp at hmem
  | cons hd tl ih =>
    simp only [List.mem_cons] at hmem
    by_cases hv : hd.vid = d.vid
    · have heq : hd = d := huniq hd List.mem_cons_self hv
      subst heq
      simp [List.find?]
    · rcases hmem with rfl | htl
      · exact absurd rfl hv
      · simp [List.find?, hv]
        exact ih htl (fun m hm hmv => huniq m (List.mem_cons_of_mem hd hm) hmv)

/-- **The Unbroken 5-Stage End-to-End Action Continuity Theorem (`天七成之 · 行动—修订—时间贯通定理`)**:
Starting from an unresolved holon `d₀ = ⟨c, v⟩ ∈ ocean₀` (with unique `VersionId`s and
`ocean₀.LineageClosed`), across:
  (1) Dependent proposal generation `prop = proposeFromHolon pid d₀ recipients utt cost anchor`,
  (2) Membrane authorization & dispatch `authorizeHolonDispatch` (under arbitrary `zombies`),
  (3) Asynchronous multi-span Membrane batch `batch = ambientBefore ++ [replySpan] ++ tailSpans`
      where `ambientBefore` contains arbitrary ambient book spans (`replyTo = none`) or other actions,
  (4) Multi-span demux & Feedback Section Closure `p ∘ k = id_B`,
  (5) Revision settlement into `ocean₁`:
ALL SIX whole-loop invariants hold simultaneously:
  - `(i)` Dispatch succeeds with **zero recipient drift** (`contract.dispatchedRecipients = recipients`);
  - `(ii)` Feedback Section Closure **`p ∘ k = id_B`** recovers exact `⟨d₀.vid, recipients, utt, anchor⟩`;
  - `(iii)` **Zero calm-credit starvation**: `N` blackhole zombies leave `calmPending` 100% intact;
  - `(iv)` **Ambient-span invariance**: prepending/interleaving arbitrary ambient book spans (`replyTo = none`)
           yields the **exact identical settled ocean `ocean₁`**;
  - `(v)` **Exact lineage advancement & `LineageClosed` preservation**: `ocean₁` is `LineageClosed`
          and contains successor `⟨c, v + 1⟩` pinned to `[⟨c, v⟩]` with `interventional` validation and
          revised payload `revisePayload d₀.payload pPort obs`;
  - `(vi)` **Zero unrelated holon perturbation**: every other holon `m ∈ ocean₀.nodes` (`m.vid ≠ d₀.vid`)
           retains its exact `vid`, `epistemic`, `supersededBy`, and `payload` in `ocean₁`! -/
theorem action_continuity_end_to_end {α Obs : Type*}
    (revisePayload : α → PortId → Obs → α)
    (ocean₀ : ParametricOcean α) (L₀ : OceanLedger)
    (d₀ : HolonNode α) (hd₀ : d₀ ∈ ocean₀.nodes)
    (huniq : ∀ m ∈ ocean₀.nodes, m.vid = d₀.vid → m = d₀)
    (hclosed : ocean₀.LineageClosed)
    (pid : ℕ) (aid : ActionId) (recipients : List PortId) (hrec_ne : recipients ≠ [])
    (pPort : PortId) (utt anchor : ℕ) (cost budget : ℝ) (hbud : cost ≤ budget)
    (zombies : List (ActionId × List PortId))
    (ambientSpans : List (ParametricSpan Obs)) (hamb : ∀ sp ∈ ambientSpans, sp.replyTo = none)
    (replySpan : ParametricSpan Obs)
    (hrep_aid : replySpan.replyTo = some aid) (hrep_port : replySpan.port = pPort)
    (tailSpans : List (ParametricSpan Obs)) :
    let prop := proposeFromHolon pid d₀ recipients utt cost anchor
    let Lz := insertBlackholeBatch L₀ zombies
    let expectedCommitment : EpistemicCommitment := ⟨d₀.vid, recipients, utt, anchor⟩
    let contract := emitContractSection aid expectedCommitment
    let batchWithAmbient := ambientSpans ++ (replySpan :: tailSpans)
    let batchClean := replySpan :: tailSpans
    let ocean₁ := settleAsyncBatchForContract revisePayload ocean₀ contract pPort batchWithAmbient
    -- (i) Dispatch gate admits proposal with exact recipient identity
    (∃ L₁, authorizeHolonDispatch ocean₀ Lz d₀.vid budget aid prop recipients = some (contract, L₁) ∧
      contract.dispatchedRecipients = recipients) ∧
    -- (ii) Control-coalgebra Feedback Section Closure (p ∘ k = id_B)
    settleCommitmentProj ⟨contract, pPort, replySpan.obs⟩ = expectedCommitment ∧
    -- (iii) Calm reading credit 100% immune to blackhole zombies
    Lz.calmPending = L₀.calmPending ∧
    -- (iv) Exact invariance to interleaved ambient book spans
    ocean₁ = settleAsyncBatchForContract revisePayload ocean₀ contract pPort batchClean ∧
    -- (v) LineageClosed preserved & exact successor ⟨c, v + 1⟩ settled with revised payload
    ocean₁.LineageClosed ∧
    (∃ succ ∈ ocean₁.nodes,
      succ.vid = ⟨d₀.vid.cid, d₀.vid.ver + 1⟩ ∧
      succ.parents = [d₀.vid] ∧
      succ.epistemic.level = .interventional ∧
      succ.payload = revisePayload d₀.payload pPort replySpan.obs) ∧
    -- (vi) Every unrelated holon in ocean₀ is preserved without payload or supersession drift
    (∀ m ∈ ocean₀.nodes, m.vid ≠ d₀.vid →
      ∃ m' ∈ ocean₁.nodes,
        m'.vid = m.vid ∧ m'.payload = m.payload ∧
        m'.epistemic = m.epistemic ∧ m'.supersededBy = m.supersededBy) := by
  intro prop Lz expectedCommitment contract batchWithAmbient batchClean ocean₁
  have hgate : dispatchGateVid d₀.vid budget prop recipients = true := by
    dsimp only [prop, dispatchGateVid, proposeFromHolon]
    have hnotEmpty : (!recipients.isEmpty) = true := by
      cases recipients with
      | nil => exact absurd rfl hrec_ne
      | cons _ _ => rfl
    simp [hnotEmpty, hbud]
  have hany : ocean₀.nodes.any (fun n => decide (n.vid = d₀.vid)) = true :=
    List.any_eq_true.mpr ⟨d₀, hd₀, decide_eq_true rfl⟩
  have hdemux_amb : demuxTargetParamSpans contract.actionId pPort ambientSpans = [] := by
    unfold demuxTargetParamSpans
    rw [List.filter_eq_nil_iff]
    intro sp hsp
    have hnone := hamb sp hsp
    simp [isTargetParamSpan, hnone]
  have hrep_match : isTargetParamSpan contract.actionId pPort replySpan = true := by
    dsimp only [contract, isTargetParamSpan, emitContractSection]
    simp [hrep_aid, hrep_port]
  have hdemux_full :
      demuxTargetParamSpans contract.actionId pPort batchWithAmbient =
        replySpan :: demuxTargetParamSpans contract.actionId pPort tailSpans := by
    unfold demuxTargetParamSpans at hdemux_amb ⊢
    rw [List.filter_append, hdemux_amb, List.nil_append, List.filter_cons_of_pos hrep_match]
  have hdemux_clean :
      demuxTargetParamSpans contract.actionId pPort batchClean =
        replySpan :: demuxTargetParamSpans contract.actionId pPort tailSpans := by
    unfold demuxTargetParamSpans
    rw [List.filter_cons_of_pos hrep_match]
  have hfind : ocean₀.nodes.find? (fun n => decide (n.vid = d₀.vid)) = some d₀ :=
    find_unique_vid ocean₀.nodes d₀ hd₀ huniq
  have hocean₁_eq :
      ocean₁ = settleContractReceiptIntoOcean revisePayload ocean₀ ⟨contract, pPort, replySpan.obs⟩ := by
    dsimp only [ocean₁, settleAsyncBatchForContract]
    rw [hdemux_full]
  refine ⟨?_, ?_, rfl, ?_, ?_, ?_, ?_⟩
  · -- (i) Dispatch succeeds with zero recipient drift
    refine ⟨{ Lz with
        contactPool := (aid, recipients) :: Lz.contactPool
        contracts := contract :: Lz.contracts }, ?_, rfl⟩
    unfold authorizeHolonDispatch
    have hcond : (dispatchGateVid d₀.vid budget prop recipients &&
        ocean₀.nodes.any (fun n => decide (n.vid = d₀.vid))) = true := by
      simp [hgate, hany]
    rw [if_pos hcond]
    rfl
  · -- (ii) p ∘ k = id_B
    exact feedback_section_closure_apply aid expectedCommitment pPort replySpan.obs
  · -- (iv) Ambient invariance
    dsimp only [ocean₁, settleAsyncBatchForContract]
    rw [hdemux_full, hdemux_clean]
  · -- (v.a) ocean₁.LineageClosed
    rw [hocean₁_eq]
    unfold settleContractReceiptIntoOcean
    have hb : (settleCommitmentProj ⟨contract, pPort, replySpan.obs⟩).originVid = d₀.vid := rfl
    simp only [hb, hfind]
    have hsupClosed :
        (ocean₀.supersedeVersion d₀.vid ⟨d₀.vid.cid, d₀.vid.ver + 1⟩).LineageClosed :=
      supersedeVersion_preserves_lineageClosed ocean₀ d₀.vid ⟨d₀.vid.cid, d₀.vid.ver + 1⟩ hclosed
    apply insert_preserves_lineageClosed_parametric _ _ hsupClosed
    · intro p hpMem
      simp only [List.mem_singleton] at hpMem
      subst hpMem
      left
      refine ⟨{ d₀ with supersededBy := some ⟨d₀.vid.cid, d₀.vid.ver + 1⟩ }, ?_, rfl⟩
      exact List.mem_map.mpr ⟨d₀, hd₀, by simp⟩
    · intro c hcMem
      obtain ⟨_, hT₀⟩ := hclosed d₀ hd₀
      obtain ⟨q, hqMem, hqCid⟩ := hT₀ c hcMem
      left
      refine ⟨if q.vid = d₀.vid then { q with supersededBy := some ⟨d₀.vid.cid, d₀.vid.ver + 1⟩ } else q,
        List.mem_map.mpr ⟨q, hqMem, rfl⟩, ?_⟩
      split_ifs <;> simp [hqCid]
  · -- (v.b) Exact successor ⟨c, v + 1⟩ exists with revised payload
    rw [hocean₁_eq]
    unfold settleContractReceiptIntoOcean
    have hb : (settleCommitmentProj ⟨contract, pPort, replySpan.obs⟩).originVid = d₀.vid := rfl
    simp only [hb, hfind, ParametricOcean.insertNode]
    exact ⟨_, List.mem_cons_self, rfl, rfl, rfl, rfl⟩
  · -- (vi) Unrelated holons strictly untouched
    intro m hm hne
    rw [hocean₁_eq]
    unfold settleContractReceiptIntoOcean
    have hb : (settleCommitmentProj ⟨contract, pPort, replySpan.obs⟩).originVid = d₀.vid := rfl
    simp only [hb, hfind, ParametricOcean.insertNode, ParametricOcean.supersedeVersion]
    refine ⟨m, List.mem_cons_of_mem _ ?_, rfl, rfl, rfl, rfl⟩
    refine List.mem_map.mpr ⟨m, hm, ?_⟩
    simp [hne]

/-! ## 4. Iterated Multi-Step Closed-Loop Transport—Revision Commutation -/

private theorem revSeqD_nonexpansive {X₁ X₂ D E : Type*} (B : CarrierBridge X₁ X₂ D E)
    (hL : ∀ e, B.L e ≤ 1) (evs : List E) :
    ∀ d₁ d₂ : D, B.pm.d (evs.foldl B.revD d₁) (evs.foldl B.revD d₂) ≤ B.pm.d d₁ d₂ := by
  induction evs with
  | nil => intro d₁ d₂; simp
  | cons e tl ih =>
    intro d₁ d₂
    simp only [List.foldl_cons]
    have hstep := B.h_lipD d₁ d₂ e
    have hle := mul_le_mul_of_nonneg_right (hL e) (B.pm.d_nonneg d₁ d₂)
    rw [one_mul] at hle
    exact le_trans (ih _ _) (le_trans hstep hle)

private theorem revSeq1_defect {X₁ X₂ D E : Type*} (B : CarrierBridge X₁ X₂ D E)
    (hL : ∀ e, B.L e ≤ 1) (evs : List E) :
    ∀ r : X₁,
      B.pm.d (B.ρ₁ (evs.foldl B.rev₁ r)) (evs.foldl B.revD (B.ρ₁ r)) ≤
        (evs.length : ℝ) * B.δ_rev1 := by
  induction evs with
  | nil => intro r; simp [B.pm.d_self]
  | cons e tl ih =>
    intro r
    simp only [List.foldl_cons, List.length_cons]
    have h1 := ih (B.rev₁ r e)
    have h2 := le_trans
      (revSeqD_nonexpansive B hL tl (B.ρ₁ (B.rev₁ r e)) (B.revD (B.ρ₁ r) e))
      (B.h_rev1 r e)
    have htri := B.pm.d_triangle
      (B.ρ₁ (tl.foldl B.rev₁ (B.rev₁ r e)))
      (tl.foldl B.revD (B.ρ₁ (B.rev₁ r e)))
      (tl.foldl B.revD (B.revD (B.ρ₁ r) e))
    push_cast
    linarith

private theorem revSeq2_defect {X₁ X₂ D E : Type*} (B : CarrierBridge X₁ X₂ D E)
    (hL : ∀ e, B.L e ≤ 1) (evs : List E) :
    ∀ r' : X₂,
      B.pm.d (B.ρ₂ (evs.foldl B.rev₂ r')) (evs.foldl B.revD (B.ρ₂ r')) ≤
        (evs.length : ℝ) * B.δ_rev2 := by
  induction evs with
  | nil => intro r'; simp [B.pm.d_self]
  | cons e tl ih =>
    intro r'
    simp only [List.foldl_cons, List.length_cons]
    have h1 := ih (B.rev₂ r' e)
    have h2 := le_trans
      (revSeqD_nonexpansive B hL tl (B.ρ₂ (B.rev₂ r' e)) (B.revD (B.ρ₂ r') e))
      (B.h_rev2 r' e)
    have htri := B.pm.d_triangle
      (B.ρ₂ (tl.foldl B.rev₂ (B.rev₂ r' e)))
      (tl.foldl B.revD (B.ρ₂ (B.rev₂ r' e)))
      (tl.foldl B.revD (B.revD (B.ρ₂ r') e))
    push_cast
    linarith

theorem iterated_transport_revision_bound {X₁ X₂ D E : Type*}
    (B : CarrierBridge X₁ X₂ D E) (hL : ∀ e, B.L e ≤ 1) (r : X₁) (evs : List E) :
    B.pm.d (B.ρ₂ (B.T₁₂ (evs.foldl B.rev₁ r))) (B.ρ₂ (evs.foldl B.rev₂ (B.T₁₂ r))) ≤
      2 * B.δ_trans + (evs.length : ℝ) * (B.δ_rev1 + B.δ_rev2) := by
  have h1 := B.h_trans (evs.foldl B.rev₁ r)
  have h2 := revSeq1_defect B hL evs r
  have h3a : B.pm.d (B.ρ₁ r) (B.ρ₂ (B.T₁₂ r)) ≤ B.δ_trans := by
    rw [B.pm.d_symm]; exact B.h_trans r
  have h3 := le_trans (revSeqD_nonexpansive B hL evs (B.ρ₁ r) (B.ρ₂ (B.T₁₂ r))) h3a
  have h4 := revSeq2_defect B hL evs (B.T₁₂ r)
  rw [B.pm.d_symm (B.ρ₂ (evs.foldl B.rev₂ (B.T₁₂ r)))] at h4
  have ht1 := B.pm.d_triangle
    (B.ρ₂ (B.T₁₂ (evs.foldl B.rev₁ r)))
    (B.ρ₁ (evs.foldl B.rev₁ r))
    (B.ρ₂ (evs.foldl B.rev₂ (B.T₁₂ r)))
  have ht2 := B.pm.d_triangle
    (B.ρ₁ (evs.foldl B.rev₁ r))
    (evs.foldl B.revD (B.ρ₁ r))
    (B.ρ₂ (evs.foldl B.rev₂ (B.T₁₂ r)))
  have ht3 := B.pm.d_triangle
    (evs.foldl B.revD (B.ρ₁ r))
    (evs.foldl B.revD (B.ρ₂ (B.T₁₂ r)))
    (B.ρ₂ (evs.foldl B.rev₂ (B.T₁₂ r)))
  linarith

theorem iterated_exact_bridge_zero_drift {X₁ X₂ D E : Type*}
    (B : CarrierBridge X₁ X₂ D E) (hL : ∀ e, B.L e ≤ 1)
    (ht : B.δ_trans = 0) (hr1 : B.δ_rev1 = 0) (hr2 : B.δ_rev2 = 0)
    (r : X₁) (evs : List E) :
    B.pm.d (B.ρ₂ (B.T₁₂ (evs.foldl B.rev₁ r))) (B.ρ₂ (evs.foldl B.rev₂ (B.T₁₂ r))) = 0 := by
  have hle := iterated_transport_revision_bound B hL r evs
  rw [ht, hr1, hr2] at hle
  simp only [mul_zero, add_zero] at hle
  exact le_antisymm hle (B.pm.d_nonneg _ _)

/-! ## 5. Generation & Metabolic Continuity (`生成连续性 + 时间代谢替代`) -/

theorem first_order_inquiry_lower_bound (M : ℕ) (qs : List (Fin M)) (hlt : qs.length < M) :
    ∃ (t₁ t₂ : Fin M → Bool),
      (∀ q ∈ qs, t₁ q = t₂ q) ∧ ∃ j : Fin M, t₁ j ≠ t₂ j := by
  have hcard : qs.toFinset.card < (Finset.univ : Finset (Fin M)).card := by
    have hle : qs.toFinset.card ≤ qs.length := List.toFinset_card_le qs
    rw [Finset.card_fin]
    exact lt_of_le_of_lt hle hlt
  obtain ⟨j, _, hj⟩ := Finset.exists_mem_notMem_of_card_lt_card hcard
  have hjList : j ∉ qs := fun hmem => hj (List.mem_toFinset.mpr hmem)
  refine ⟨(fun _ => false), (fun i => if i = j then true else false), ?_, j, ?_⟩
  · intro q hq
    have hneq : q ≠ j := fun heq => hjList (heq ▸ hq)
    simp [hneq]
  · simp

section WoodAndMetabolicReplacement

open MixedRecursiveDomain OrderedPartiality RandomizedExpectation GeneratedOmegaQBS

local instance heaven7LiftCPO (X : Type*) [OmegaCompletePartialOrder X] :
    OmegaCompletePartialOrder (WithBot X) := orderedWithBotCPO X
local instance heaven7ScalarCPO : OmegaCompletePartialOrder ℝ≥0∞ := scalarCPO
local instance heaven7CarrierCPO {A : Type*} [OmegaCompletePartialOrder A] (s : Set (ℝ → A)) :
    OmegaCompletePartialOrder (Carrier s) := carrierCPO s

def composeStatisticalMorphs {B : Obj.{u}}
    (f g : OmegaQBSHom (domainSpace B) (statisticalSpace (domainSpace B))) :
    OmegaQBSHom (domainSpace B) (statisticalSpace (domainSpace B)) :=
  (statisticalExtend g).comp f

def woodComposeNode {B : Obj.{u}}
    (f g : OmegaQBSHom (domainSpace B) (statisticalSpace (domainSpace B))) : Domain B :=
  (fold B).toHom (.inr (.inr (composeStatisticalMorphs f g)))

theorem higher_order_wood_collapses_inquiry_cost {B : Obj.{u}} (M : ℕ)
    (fs : Fin M → OmegaQBSHom (domainSpace B) (statisticalSpace (domainSpace B)))
    (g h : OmegaQBSHom (domainSpace B) (statisticalSpace (domainSpace B))) :
    (∀ m : Fin M,
      (unfoldDomain B).toHom (woodComposeNode (fs m) g) =
        .inr (.inr (composeStatisticalMorphs (fs m) g))) ∧
    (∀ m : Fin M,
      composeStatisticalMorphs (composeStatisticalMorphs (fs m) g) h =
        composeStatisticalMorphs (fs m) (composeStatisticalMorphs g h)) := by
  constructor
  · intro m
    exact higherOrder_morphism_embed_recover (composeStatisticalMorphs (fs m) g)
  · intro m
    apply OmegaQBSHom.ext
    intro x
    exact congrArg (fun k : OmegaQBSHom (statisticalSpace (domainSpace B))
      (statisticalSpace (domainSpace B)) => k.toHom ((fs m).toHom x))
      (statisticalExtend_assoc g h)

/-- **Unified Generation & Metabolic Continuity Theorem (`生成连续性 + 代谢退场定理`)**:
1. Inside `Domain B`, folding a `V4` statistical bind commutes identically with folding its
   continuation (`statistical_fold_bind`);
2. Replacing an expensive brute-force/external-inquiry realization `R_old` with a cheaper
   composed/crystallized realization `R_comp` preserves the exact `QueryContract` TV fidelity bound
   while strictly lowering execution cost (`R_comp.paidCost < R_old.paidCost`);
3. Past a finite reuse crossover `N₀`, retiring `R_old` in favor of `R_comp` achieves strictly
   positive full-lifecycle metabolic net gain (`0 < reuseNetGain`)! -/
theorem composed_holon_metabolic_replacement {B : Obj.{u}}
    {X Y Ω : Type*} [Fintype Ω] [Fintype Y] [DecidableEq Y]
    (k : OmegaQBSHom (domainSpace B) (statisticalSpace (generatedDomainSpace B)))
    (μ : NoiseDist Ω) (P : CausalProcess X Y Ω) (q : QueryContract X)
    (R_old R_comp : Realization μ P q) (hcheap : R_comp.paidCost < R_old.paidCost)
    (cDiscover mMaint : ℝ) (cMaint : ℕ → ℝ)
    (hm_lt : mMaint < R_old.paidCost - R_comp.paidCost)
    (hm_bound : ∀ n, cMaint n ≤ mMaint * (n : ℝ)) :
    (statisticalMap (fold B)).comp (statisticalExtend k) =
      statisticalExtend ((statisticalMap (fold B)).comp k) ∧
    (tvDist (marg μ P q.input) R_comp.outDist.prob ≤ q.eps ∧
      R_comp.paidCost ≤ q.budget ∧ R_comp.paidCost < R_old.paidCost) ∧
    (∃ N₀ : ℕ, ∀ n ≥ N₀,
      0 < reuseNetGain (fun _ => R_old.paidCost) (fun _ => R_comp.paidCost)
        cDiscover cMaint n) := by
  refine ⟨statistical_fold_bind B k,
    cheaper_realization_preserves_contract μ P q R_old R_comp hcheap, ?_⟩
  exact reuse_amortization_crossover
    (fun _ => R_old.paidCost) (fun _ => R_comp.paidCost)
    cDiscover (R_old.paidCost - R_comp.paidCost) mMaint cMaint
    hm_lt (fun _ => le_rfl) hm_bound

end WoodAndMetabolicReplacement

end CGB.GenerativeCausalDomain.KanLi
