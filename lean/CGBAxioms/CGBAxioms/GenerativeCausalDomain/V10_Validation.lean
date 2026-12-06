import CGBAxioms.GenerativeCausalDomain.V10_DomainBridge
import CGBAxioms.GenerativeCausalDomain.V10_Budget
import CGBAxioms.GenerativeCausalDomain.V10_CapabilityRouting

namespace CGB.GenerativeCausalDomain.V10.Validation
open V8Change

abbrev Ctx := [Ty.int, Ty.int, Ty.int]
def scene (minute event provenance : Int) : Env Ctx :=
  consEnv minute (consEnv event (consEnv provenance emptyEnv10))
def oldClock : Term Ctx .int := .var .here
def oldTest : Unary .int .int := .lit 0
def idInt : Unary .int .int := .var .here
def rawEvent : Feature Ctx := ⟨.int,.var (.there .here),.lit 0,1⟩
def rawSource : Feature Ctx := ⟨.int,.var (.there (.there .here)),.lit 0,1⟩
def recipe : Recipe := ⟨[.int,.int],.int,.add (.var .here) (.var (.there .here)),idInt,1⟩
def evidence : List (Row Ctx) :=
  [⟨scene 30 0 0,0⟩,⟨scene 30 1 0,1⟩,⟨scene 30 0 1,1⟩,⟨scene 30 1 1,2⟩]
def pool := generate [recipe] [rawEvent,rawSource] 1
def picked : List (Feature Ctx) :=
  (learnSignature oldClock oldTest evidence [recipe] [rawEvent,rawSource] 1).getD []

theorem cannot_invent_from_only_primitive_observers :
    (learnSignature oldClock oldTest evidence [recipe] [rawEvent,rawSource] 0).isNone = true := by decide

theorem compiled_signature_invents_one_composition : picked.length = 1 ∧ bill picked = 3 := by decide

theorem calibrated_cap_controls_schema_repair :
    (inventBounded oldClock oldTest (contrasts evidence) pool 2).isNone = true ∧
    ((inventBounded oldClock oldTest (contrasts evidence) pool 3).map bill) = some 3 := by decide

def forecast (m e p : Int) (s : Seed) :=
  run (induce oldClock oldTest picked evidence) (eval (pack oldClock picked) (scene m e p)) s

theorem held_out_duration_with_legacy_and_prediction :
    run (legacyPort .int picked) (eval (pack oldClock picked) (scene 71 1 0)) = 71 ∧
    forecast 71 1 0 0 = (1,1) ∧ forecast 4 1 1 1 = (2,1) ∧
    forecast 72 0 1 2 = (1,1) ∧ forecast 71 3 3 0 = (0,0) := by decide

def historicalClient : Unary .int (.arr .int (.weighted .int)) :=
  .lam (.bind (.score 3 (.draw fun s => s.val))
    (.score 2 (.pure (.add (.var (.there (.there .here)))
        (.add (.var .here) (.var (.there .here)))))))

theorem migrated_higher_order_weighted_same_seed :
    run (rewrittenClient picked historicalClient) (eval (pack oldClock picked) (scene 71 1 0))
      10 2 = (83,6) := by decide

def blankRegistry : Registry Nat LawTy := fun _ => none
def newObject (j : Nat) : ObjectPort LawTy :=
  lawObject (.lam (.score (j % 3 + 1) (.pure (.add (.var .here) (.lit j))))) emptyEnv10

def grow (r : Registry Nat LawTy) : Nat → Registry Nat LawTy
  | 0 => r
  | n + 1 => install (grow r n) (n+1) (newObject (n+1))

theorem growth_preserves_objects_above_inserted_range (r : Registry Nat LawTy) (n i : Nat)
    (h : n < i) : grow r n i = r i := by
  induction n with
  | zero => rfl
  | succ n ih =>
    change install (grow r n) (n+1) _ i = _
    have ne : i ≠ n+1 := by omega
    simp [install,ne,ih (by omega)]

def call (q : Int) : Unary LawTy (.weighted .int) := .app (.var .here) (.lit q)

def objects0 : Capabilities Nat := fun _ _ => none
def clockObject : ObjectPort .int := objectOn oldClock picked (scene 71 1 0)
def withClock := register objects0 17 "clock" .int clockObject
def withBoth := register withClock 17 "forecast" LawTy (newObject 17)
def withNewReader := register withBoth 9001 "forecast" LawTy (newObject 9001)

theorem heterogeneous_capability_compatibility :
    callCapability withNewReader 17 "clock" .int idInt = some 71 ∧
    (callCapability withNewReader 17 "forecast" LawTy (call 7)).map (· 1) = some (24,3) ∧
    (callCapability withNewReader 9001 "forecast" LawTy (call 1)).map (· 2) =
      some (9002,2) ∧
    (resolve withNewReader 17 "clock" LawTy).isNone = true := by decide

abbrev DoubleInt := Ty.prod .int .int
def extraInt : Retraction .int DoubleInt := Retraction.addField (.lit 99)
def upgradedHigherOrder : Retraction (Ty.arr .int (.weighted .int))
    (Ty.arr DoubleInt (.weighted DoubleInt)) :=
  Retraction.arrow extraInt (Retraction.weighted extraInt)
def routeClock : Sub [.int] [DoubleInt] := single (.fst (.var .here))
def upgradedClient : Term [DoubleInt] (.arr DoubleInt (.weighted DoubleInt)) :=
  migrate upgradedHigherOrder routeClock historicalClient

theorem real_input_and_result_signature_migration :
    eval upgradedClient (consEnv (71,44) emptyEnv10) (10,1234) 2 = ((83,99),6) ∧
    run upgradedHigherOrder.recover (eval upgradedClient (consEnv (71,44) emptyEnv10))
      10 2 = (83,6) := by decide

def wideBudgetCheck : Bool :=
  let decoys : List (Feature Ctx) := (List.range 96).map fun j =>
    ⟨.int,.lit j,idInt,4⟩
  (inventBounded oldClock oldTest (contrasts evidence) (decoys ++ pool) 3).map bill == some 3

#eval wideBudgetCheck

def loadCheck : Bool :=
  let r := grow blankRegistry 2048
  (List.range 2048).all (fun k =>
    let n := k + 1
    ((invoke r n (call 7)).map (fun f => f 2)) == some (Int.ofNat n + 7,n % 3 + 1))
  && (invoke r 2049 (call 7)).isNone

#eval loadCheck

end CGB.GenerativeCausalDomain.V10.Validation
