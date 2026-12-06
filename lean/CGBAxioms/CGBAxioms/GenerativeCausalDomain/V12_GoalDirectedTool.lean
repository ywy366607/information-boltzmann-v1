import CGBAxioms.GenerativeCausalDomain.V11_ProtocolBridge

/-! A contingent tool plan on a scoped, paid interface. The executor checks
the allowed action and remaining budget before stepping. Success is a goal
observation produced by an actual step, not an inferred goal label.
Proof statements do not assume an unknown provider is in a finite model prior. -/
namespace CGB.GenerativeCausalDomain.V12

universe u v w
inductive Plan (Act : Type u) (Obs : Type v)
  | defer
  | step (a : Act) (after : Obs → Plan Act Obs)

structure ScopedTool (Act : Type u) (Obs : Type v) (State : Type w) where
  allowed : Act → Bool
  transact : State → Act → State × Obs
  goal : Obs → Bool

variable {Act : Type u} {Obs : Type v} {State : Type w}

def execute (t : ScopedTool Act Obs State) :
    Nat → Plan Act Obs → State → Option (List Act × Obs)
  | 0, _, _ => none
  | _+1, .defer, _ => none
  | n+1, .step a k, s =>
    if t.allowed a then
      let (s',o) := t.transact s a
      if t.goal o then some ([a],o)
      else ((execute t n (k o) s').map fun (as,y) => (a :: as,y))
    else none

/-- A certificate for a particular represented initial state. The runtime
will independently enforce action scope and budget even outside the model. -/
def Certified (t : ScopedTool Act Obs State) :
    Nat → Plan Act Obs → State → Prop
  | 0, _, _ => False
  | _+1, .defer, _ => False
  | n+1, .step a k, s =>
    t.allowed a = true ∧
      (t.goal (t.transact s a).2 = true ∨
        Certified t n (k (t.transact s a).2) (t.transact s a).1)

/-- A trace of actual transitions; the final answer is an observation
from the last action, not a prediction from the plan. -/
inductive Observed (t : ScopedTool Act Obs State) :
    State → List Act → Obs → Prop
  | last (s : State) (a : Act) : Observed t s [a] (t.transact s a).2
  | cons (s : State) (a : Act) (tail : List Act) (o : Obs) :
      Observed t (t.transact s a).1 tail o → Observed t s (a :: tail) o

theorem success_is_observed_scoped_and_paid (t : ScopedTool Act Obs State)
    (n : Nat) (p : Plan Act Obs) (s : State) {ans : List Act × Obs}
    (h : execute t n p s = some ans) :
    ans.1.length ≤ n ∧ (∀ a ∈ ans.1, t.allowed a = true) ∧
    t.goal ans.2 = true ∧ Observed t s ans.1 ans.2 := by
  induction n generalizing p s ans with
  | zero => simp [execute] at h
  | succ n ih =>
    cases p with
    | defer => simp [execute] at h
    | step a k =>
      by_cases scope : t.allowed a = true
      · by_cases done : t.goal (t.transact s a).2 = true
        · simp only [execute, scope, done, ite_true, Option.some.injEq] at h
          subst ans
          exact ⟨by simp, by simpa using scope, done, .last s a⟩
        · simp only [execute, scope, done, ite_true, ite_false] at h
          cases e : execute t n (k (t.transact s a).2) (t.transact s a).1 with
          | none => simp [e] at h
          | some r =>
            simp only [e, Option.map_some, Bool.false_eq_true, ite_false, Option.some.injEq] at h
            subst ans
            obtain ⟨hn,ha,hg,ht⟩ := ih (k (t.transact s a).2) (t.transact s a).1 e
            refine ⟨Nat.succ_le_succ hn, ?_, hg, .cons s a _ _ ht⟩
            intro z hz
            rcases List.mem_cons.mp hz with rfl | rest
            · exact scope
            · exact ha z rest
      · simp [execute,scope] at h

theorem certificate_gives_success (t : ScopedTool Act Obs State)
    (n : Nat) (p : Plan Act Obs) (s : State) (h : Certified t n p s) :
    ∃ ans, execute t n p s = some ans := by
  induction n generalizing p s with
  | zero => exact (show False from h).elim
  | succ n ih =>
    cases p with
    | defer => exact (show False from h).elim
    | step a k =>
      obtain ⟨hs, hd⟩ := h
      by_cases goal : t.goal (t.transact s a).2 = true
      · exact ⟨([a], (t.transact s a).2), by simp [execute,hs,goal]⟩
      · have continuation :=  hd.resolve_left goal
        obtain ⟨ans, eq⟩ := ih (k (t.transact s a).2) (t.transact s a).1 continuation
        exact ⟨(a :: ans.1, ans.2), by simp [execute,hs,goal,eq]⟩

theorem first_action_outside_scope_never_invoked (t : ScopedTool Act Obs State)
    (n : Nat) (a : Act) (k : Obs → Plan Act Obs) (s : State) (h : t.allowed a = false) :
    execute t (n+1) (.step a k) s = none := by
  simp [execute,h]

end CGB.GenerativeCausalDomain.V12
