import CGBAxioms.GenerativeCausalDomain.V10_DomainBridge

/-! A capability name is independent of an object's identity. Each entry
may expose a different type. Discovery of a new type can add a capability
without changing any existing data or client program. Type mismatches are
checked before a client executes. -/
namespace CGB.GenerativeCausalDomain.V10
open V8Change

abbrev Capability := Sigma ObjectPort
abbrev Capabilities (K : Type*) := K → String → Option Capability

def register [DecidableEq K] (r : Capabilities K) (i : K) (name : String)
    (a : Ty) (p : ObjectPort a) : Capabilities K :=
  fun j key => if j = i ∧ key = name then some ⟨a,p⟩ else r j key

def resolve (r : Capabilities K) (i : K) (name : String) (expected : Ty) :
    Option (ObjectPort expected) :=
  match r i name with
  | none => none
  | some found =>
    if h : found.1 = expected then some (h ▸ found.2) else none

def callCapability {out : Ty} (r : Capabilities K) (i : K) (name : String)
    (expected : Ty) (client : Unary expected out) : Option (Val out) :=
  (resolve r i name expected).map (fun p => run client p.read)

theorem resolve_registered [DecidableEq K] (r : Capabilities K) (i : K)
    (name : String) (p : ObjectPort a) :
    resolve (register r i name a p) i name a = some p := by
  simp [resolve,register]

theorem resolve_wrong_type [DecidableEq K] (r : Capabilities K) (i : K)
    (name : String) (p : ObjectPort a) (h : a ≠ b) :
    resolve (register r i name a p) i name b = none := by
  simp [resolve,register,h]

theorem call_disjoint_registration {expected out : Ty} [DecidableEq K] (r : Capabilities K)
    (i j : K) (name old : String) (p : ObjectPort a)
    (client : Unary expected out) (h : ¬ (j = i ∧ old = name)) :
    callCapability (register r i name a p) j old expected client =
      callCapability r j old expected client := by
  simp [callCapability,resolve,register,h]

/-- Choose a type and compile its predictor from the evidence. The public
legacy port is automatically generated from the same dependent layout. -/
structure Synthesis (Γ : List Ty) (a : Ty) where
  fields : List (Feature Γ)
  predict : Unary (Layout a fields) (.weighted .int)
  legacy : Unary (Layout a fields) a

def synthesize (base : Term Γ a) (p : Unary a .int) (rows : List (Row Γ))
    (recipes : List Recipe) (seed : List (Feature Γ)) (depth : Nat) :
    Option (Synthesis Γ a) :=
  (learnSignature base p rows recipes seed depth).map (fun fs =>
    ⟨fs,induce base p fs rows,legacyPort a fs⟩)

theorem synthesize_fit_and_keep {base : Term Γ a} {p : Unary a .int}
    {rows : List (Row Γ)} {recipes : List Recipe} {seed : List (Feature Γ)}
    {depth : Nat} {s : Synthesis Γ a}
    (h : synthesize base p rows recipes seed depth = some s) :
    (∀ (ρ : Env Γ), run s.legacy (eval (pack base s.fields) ρ) = eval base ρ) ∧
    (∀ r ∈ rows, ∀ k, run s.predict (eval (pack base s.fields) r.world) k = (r.label,1)) := by
  unfold synthesize at h
  cases hq : learnSignature base p rows recipes seed depth with
  | none => simp [hq] at h
  | some fs =>
    simp only [hq, Option.map_some, Option.some.injEq] at h
    subst s
    exact ⟨run_legacyPort base fs, fun r hr k => induced_fits hq r hr k⟩

end CGB.GenerativeCausalDomain.V10
