import CGBAxioms.GenerativeCausalDomain.V10_CapabilityRouting

/-! Data-to-code boundary for a discovered finite protocol. The learner may
be untrusted; the adapter compiler's meaning is proved for every table.
It does not turn unexplored actions into successful provider outcomes. -/
namespace CGB.GenerativeCausalDomain.V11
open V8Change V10

structure Edge where
  state : Int
  action : Int
  next : Int
  output : Int

abbrev Query := Ty.prod .int .int
abbrev Observation := Ty.prod .int .int
abbrev ABI := Ty.arr Query (.weighted Observation)

def lookup (state action : Int) : List Edge → Option (Int × Int)
  | [] => none
  | e :: es =>
    if state = e.state then
      if action = e.action then some (e.next,e.output) else lookup state action es
    else lookup state action es

def result : Option (Int × Int) → (Int × Int) × Nat
  | none => ((0,0),0)
  | some x => (x,1)

def compileTable : List Edge → Unary Query (.weighted Observation)
  | [] => .score 0 (.pure (.pair (.lit 0) (.lit 0)))
  | e :: es =>
    let otherwise := compileTable es
    .ifZero (.add (.fst (.var .here)) (.lit (-e.state)))
      (.ifZero (.add (.snd (.var .here)) (.lit (-e.action)))
        (.pure (.pair (.lit e.next) (.lit e.output))) otherwise)
      otherwise

theorem compiled_table_correct (table : List Edge) (state action : Int) (s : Seed) :
    run (compileTable table) (state,action) s = result (lookup state action table) := by
  induction table with
  | nil => rfl
  | cons e es ih =>
    have hs : state + -e.state = 0 ↔ state = e.state := by
      change state - e.state = 0 ↔ _
      exact sub_eq_zero
    have ha : action + -e.action = 0 ↔ action = e.action := by
      change action - e.action = 0 ↔ _
      exact sub_eq_zero
    change ((if state + -e.state = 0 then
      if action + -e.action = 0 then (fun _ : Seed => ((e.next,e.output),(1 : Nat)))
      else run (compileTable es) (state,action)
      else run (compileTable es) (state,action)) s) =
        result (lookup state action (e :: es))
    by_cases H : state = e.state
    · rw [if_pos (hs.mpr H)]
      by_cases K : action = e.action
      · rw [if_pos (ha.mpr K)]
        simp only [lookup,H,K,ite_true]
        rfl
      · simpa only [if_neg (ha.not.mpr K),lookup,H,K,ite_true,ite_false] using ih
    · simpa only [if_neg (hs.not.mpr H),lookup,H,ite_false] using ih

def tablePort (table : List Edge) : ObjectPort ABI :=
  ⟨[], ABI, .lam (compileTable table), emptyEnv10, .var .here⟩

def client (state action : Int) : Unary ABI (.weighted Observation) :=
  .app (.var .here) (.pair (.lit state) (.lit action))

theorem registered_protocol_step [DecidableEq K] (r : Capabilities K) (i : K)
    (name : String) (table : List Edge) (state action : Int) (s : Seed) :
    (callCapability (register r i name ABI (tablePort table)) i name ABI
      (client state action)).map (· s) = some (result (lookup state action table)) := by
  unfold callCapability
  rw [resolve_registered]
  change some (run (compileTable table) (state, action) s) = _
  rw [compiled_table_correct]

theorem registered_step_unknown_mass_zero [DecidableEq K] (r : Capabilities K) (i : K)
    (name : String) (table : List Edge) (state action : Int) (s : Seed)
    (h : lookup state action table = none) :
    (callCapability (register r i name ABI (tablePort table)) i name ABI
      (client state action)).map (· s) = some ((0,0),0) := by
  rw [registered_protocol_step,h]
  rfl

/-- If the *entire permitted transcript* is equal, any resolver using just
that transcript (and the same fixed random seed, if any) must fail on at
least one incompatible required behavior. -/
theorem same_transcript_no_universal_resolver {World Evidence Answer : Type*} (obs : World → Evidence)
    (need : World → Answer) (x y : World) (same : obs x = obs y)
    (different : need x ≠ need y) (resolve : Evidence → Answer) :
    ¬ (resolve (obs x) = need x ∧ resolve (obs y) = need y) := by
  rintro ⟨hx,hy⟩
  exact different (hx.symm.trans ((congrArg resolve same).trans hy))

end CGB.GenerativeCausalDomain.V11
