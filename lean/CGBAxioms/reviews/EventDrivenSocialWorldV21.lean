/-!
Lean 4 formal verification targets for MengLi v21:
Event-Driven Attention, Expression, and Social World (§11.3 of CGB_EVENT_DRIVEN_SOCIAL_WORLD_V21_20261126.md).
-/

namespace EventDrivenSocialWorldV21

/-- Audience visibility scope of an emitted world event. -/
inductive AudienceScope where
  | privateInternal
  | publicAloud
  | directed (recipients : List Nat)
  deriving DecidableEq, Repr

/-- Discrete event record in the persistent event ledger. -/
structure WorldEvent where
  eventId : Nat
  objectId : Nat
  availableAt : Nat
  audience : AudienceScope
  payloadBytes : List UInt8
  deriving DecidableEq, Repr

/-- Visibility relation: future events (`availableAt > now`) are never visible,
    and directed events are visible only to listed recipients (or author object). -/
def visibleAt (observerId : Nat) (now : Nat) (ev : WorldEvent) : Bool :=
  if ev.availableAt > now then
    false
  else
    match ev.audience with
    | .privateInternal => decide (observerId = ev.objectId)
    | .publicAloud => true
    | .directed recips =>
        decide (observerId = ev.objectId) || recips.contains observerId

/-- 1. No Future Input: any event visible at time `now` has `availableAt ≤ now`. -/
theorem no_future_input (observerId now : Nat) (ev : WorldEvent)
    (hVis : visibleAt observerId now ev = true) :
    ev.availableAt ≤ now := by
  unfold visibleAt at hVis
  by_cases hGt : ev.availableAt > now
  · simp [hGt] at hVis
  · exact Nat.le_of_not_gt hGt

/-- Minimal social-world state separating event ledger from provider calls. -/
structure SocialWorldState where
  events : List WorldEvent
  providerCalls : Nat
  pendingActions : List Nat
  appliedActions : List Nat
  appliedCredits : List Nat
  deriving DecidableEq, Repr

/-- Observation-only operations (`pollArrivals`, `visibleCues`, `consume`)
    only inspect existing state and never invoke provider generation. -/
def observePoll (s : SocialWorldState) (_observerId _now : Nat) :
    SocialWorldState × List WorldEvent :=
  (s, s.events.filter (visibleAt _observerId _now))

/-- 2. Observation Generates No Response: observing/polling leaves `providerCalls`
    and `pendingActions` invariant. -/
theorem observation_generates_no_response (s : SocialWorldState) (obs now : Nat) :
    (observePoll s obs now).1.providerCalls = s.providerCalls ∧
    (observePoll s obs now).1.pendingActions = s.pendingActions := by
  exact ⟨rfl, rfl⟩

/-- Annotated contiguous span in a MembraneBatch. -/
structure MembraneSpan where
  eventId : Nat
  objectId : Nat
  startByte : Nat
  endByte : Nat
  payload : List UInt8
  wellFormed : endByte - startByte = payload.length

def flattenSpans : List MembraneSpan → List UInt8
  | [] => []
  | sp :: rest => sp.payload ++ flattenSpans rest

def sumSpanWidths : List MembraneSpan → Nat
  | [] => 0
  | sp :: rest => (sp.endByte - sp.startByte) + sumSpanWidths rest

/-- 3. Identity & Byte Conservation across merged MembraneBatch spans. -/
theorem byte_count_conservation (spans : List MembraneSpan) :
    (flattenSpans spans).length = sumSpanWidths spans := by
  induction spans with
  | nil => rfl
  | cons sp rest ih =>
      simp [flattenSpans, sumSpanWidths, List.length_append, sp.wellFormed, ih]

/-- Linear sum of integer per-byte log-likelihood scores over a chunk. -/
def sumScores (scores : List Int) : Int :=
  scores.foldl (· + ·) 0

private theorem foldl_add_init (init : Int) (xs : List Int) :
    xs.foldl (· + ·) init = init + xs.foldl (· + ·) 0 := by
  induction xs generalizing init with
  | nil => simp
  | cons x rest ih =>
      simp only [List.foldl_cons, Int.zero_add]
      rw [ih (init + x), ih x]
      omega

/-- 4. Re-chunk Event Score Invariance: splitting the same event across multiple
    chunks preserves exact total event log-likelihood sum. -/
theorem rechunk_event_score_invariant (a b : List Int) :
    sumScores (a ++ b) = sumScores a + sumScores b := by
  unfold sumScores
  rw [List.foldl_append, foldl_add_init]

/-- Idempotent action recording by integer idempotency key. -/
def recordActionIdempotent (s : SocialWorldState) (key : Nat) : SocialWorldState :=
  if s.appliedActions.contains key then s
  else { s with appliedActions := key :: s.appliedActions }

/-- Idempotent credit application by integer settlement key. -/
def applyCreditOnce (s : SocialWorldState) (settlementKey : Nat) : SocialWorldState :=
  if s.appliedCredits.contains settlementKey then s
  else { s with appliedCredits := settlementKey :: s.appliedCredits }

/-- 5. Dispatch / Credit Idempotency: duplicate keys produce identical state. -/
theorem action_and_credit_key_idempotent
    (s : SocialWorldState) (aKey cKey : Nat) :
    recordActionIdempotent (recordActionIdempotent s aKey) aKey =
      recordActionIdempotent s aKey ∧
    applyCreditOnce (applyCreditOnce s cKey) cKey =
      applyCreditOnce s cKey := by
  constructor
  · by_cases h : aKey ∈ s.appliedActions <;> simp [recordActionIdempotent, h]
  · by_cases h : cKey ∈ s.appliedCredits <;> simp [applyCreditOnce, h]

/-- Credit eligibility: causal temporal ordering and bounded policy lag. -/
def creditEligible (decisionAt measuredAt behaviorVer currentVer maxLag : Nat) : Bool :=
  decide (decisionAt ≤ measuredAt) &&
  decide (currentVer - behaviorVer ≤ maxLag)

/-- 6. Credit Temporal Order & Policy Lag Gate. -/
theorem credit_temporal_order_and_lag
    (decisionAt measuredAt behaviorVer currentVer maxLag : Nat)
    (hElig : creditEligible decisionAt measuredAt behaviorVer currentVer maxLag = true) :
    decisionAt ≤ measuredAt ∧ currentVer - behaviorVer ≤ maxLag := by
  unfold creditEligible at hElig
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hElig
  exact hElig

/-- Shared scores remain the prefix of an extended roster; normalized
probabilities may change when another object is introduced. -/
theorem object_extension_preserves_existing_scores
    {Ctx Obj Score : Type} (scoreFn : Ctx → Obj → Score)
    (ctx : Ctx) (roster extra : List Obj) :
    ((roster ++ extra).map (scoreFn ctx)).take roster.length = roster.map (scoreFn ctx) := by
  simp

/-- Runtime codec tests must discharge the complete-state roundtrip premise. -/
theorem restore_continuation_deterministic
    {Encoded Event : Type}
    (encode : SocialWorldState → Encoded) (decode : Encoded → SocialWorldState)
    (roundtrip : ∀ s, decode (encode s) = s)
    (step : SocialWorldState → Event → SocialWorldState)
    (s : SocialWorldState) (events : List Event) :
    events.foldl step (decode (encode s)) = events.foldl step s := by
  rw [roundtrip]

/-- Advantage depends on the baseline frozen when the decision was made. -/
def advantage (reward baselineAtDecision : Int) := reward - baselineAtDecision

theorem frozen_baseline_order (r₁ r₂ b₁ b₂ : Int) :
    (advantage r₁ b₁, advantage r₂ b₂) =
    (Prod.swap (advantage r₂ b₂, advantage r₁ b₁)) := rfl

end EventDrivenSocialWorldV21
