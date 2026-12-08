/-! The observable commitment lifecycle factors through evidence and time.
    Residency is a choice of implementation. A censored audit withholds
    evidence, and a late receipt is still a new observation. -/

namespace SharedCommitmentEvents

inductive Status
  | pending | expired | settled | censored
  deriving DecidableEq

inductive Input
  | park | mount | advance (tick : Nat) | receipt | withhold

structure Commitment where
  deadline : Nat
  status : Status
  resident : Bool

def nextStatus (deadline : Nat) (status : Status) (input : Input) : Status :=
  match input, status with
  | .advance tick, .pending => if deadline ≤ tick then .expired else .pending
  | .receipt, .pending | .receipt, .expired => .settled
  | .withhold, .pending | .withhold, .expired => .censored
  | _, status => status

def step (c : Commitment) (input : Input) : Commitment :=
  { c with
    status := nextStatus c.deadline c.status input
    resident := match input with
      | .park => false
      | .mount => true
      | _ => c.resident }

def trace (deadline : Nat) (status : Status) : List Input → List Status
  | [] => []
  | input :: rest =>
      let next := nextStatus deadline status input
      next :: trace deadline next rest

def observedTrace : Commitment → List Input → List Status
  | _, [] => []
  | c, input :: rest => (step c input).status :: observedTrace (step c input) rest

theorem trace_factors_through_lifecycle (c : Commitment) (inputs : List Input) :
    observedTrace c inputs = trace c.deadline c.status inputs := by
  induction inputs generalizing c with
  | nil => rfl
  | cons input rest ih =>
      simp only [observedTrace, trace, ih]
      rfl

theorem park_preserves_condition (c : Commitment) :
    (step c .park).status = c.status := by
  cases c with
  | mk deadline status resident => cases status <;> rfl

theorem deadline_is_independent_of_residency (deadline tick : Nat) (resident : Bool)
    (onTime : deadline ≤ tick) :
    (step ⟨deadline, .pending, resident⟩ (.advance tick)).status = .expired := by
  simp [step, nextStatus, onTime]

theorem late_receipt_still_settles (deadline : Nat) (resident : Bool) :
    (step ⟨deadline, .expired, resident⟩ .receipt).status = .settled := rfl

end SharedCommitmentEvents
