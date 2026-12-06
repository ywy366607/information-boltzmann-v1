import CGBAxioms.GenerativeCausalDomain.V10_CompositionalInterfaces

/-! Open object identities with typed providers and a stable observation
surface. Registry insertion is data, and a schema upgrade is code. The
definition makes neither operation a network-weight training event. -/
namespace CGB.GenerativeCausalDomain.V10
open V8Change

/-- Internal provider type and captured environment are private to each
entry. Clients use the declared public port, not casts or tags. -/
structure ObjectPort (a : Ty) where
  ctx : List Ty
  internal : Ty
  provider : Term ctx internal
  captured : Env ctx
  port : Unary internal a

def ObjectPort.read (o : ObjectPort a) : Val a :=
  run o.port (eval o.provider o.captured)

def objectOn (base : Term Γ a) (fs : List (Feature Γ)) (ρ : Env Γ) : ObjectPort a :=
  ⟨Γ, Layout a fs, pack base fs, ρ, legacyPort a fs⟩

theorem objectOn_reads_legacy (base : Term Γ a) (fs : List (Feature Γ)) (ρ : Env Γ) :
    (objectOn base fs ρ).read = eval base ρ := run_legacyPort base fs ρ

/-- Install only if evidence permits a signature. The richer underlying
object and the interface proof refer to the same searched fields. -/
def discoverObject (base : Term Γ a) (p : Unary a .int) (ev : List (Contrast Γ))
    (catalogue : List (Feature Γ)) (ρ : Env Γ) : Option (ObjectPort a) :=
  (invent base p ev catalogue).map (fun fs => objectOn base fs ρ)

theorem discoverObject_compat {base : Term Γ a} {p : Unary a .int}
    {ev : List (Contrast Γ)} {catalogue : List (Feature Γ)} {ρ : Env Γ}
    {o : ObjectPort a} (h : discoverObject base p ev catalogue ρ = some o) :
    o.read = eval base ρ := by
  unfold discoverObject at h
  cases hq : invent base p ev catalogue with
  | none => simp [hq] at h
  | some fs =>
    simp only [hq,Option.map_some,Option.some.injEq] at h
    rw [← h,objectOn_reads_legacy]

abbrev Registry (KeyType : Type*) (a : Ty) := KeyType → Option (ObjectPort a)
variable {KeyType : Type*}

def install [DecidableEq KeyType] (r : Registry KeyType a) (i : KeyType) (o : ObjectPort a) : Registry KeyType a :=
  fun j => if j = i then some o else r j

def invoke (r : Registry KeyType a) (i : KeyType) (client : Unary a b) : Option (Val b) :=
  (r i).map (fun o => run client o.read)

theorem invoke_install_here [DecidableEq KeyType] (r : Registry KeyType a) (i : KeyType) (o : ObjectPort a)
    (client : Unary a b) :
    invoke (install r i o) i client = some (run client o.read) := by
  simp [invoke,install]

theorem invoke_install_other [DecidableEq KeyType] (r : Registry KeyType a) (i j : KeyType)
    (o : ObjectPort a) (client : Unary a b) (h : j ≠ i) :
    invoke (install r i o) j client = invoke r j client := by
  simp [invoke,install,h]

theorem invoke_absent (r : Registry KeyType a) (i : KeyType) (client : Unary a b) (h : r i = none) :
    invoke r i client = none := by simp [invoke,h]

theorem install_commute [DecidableEq KeyType] (r : Registry KeyType a) (i j : KeyType)
    (a₁ a₂ : ObjectPort a) (h : i ≠ j) :
    install (install r i a₁) j a₂ = install (install r j a₂) i a₁ := by
  funext k
  by_cases h₁ : k = i
  · subst k
    simp [install,h]
  · by_cases h₂ : k = j <;> simp [install,h₁,h₂,Ne.symm h]

theorem migrate_registered_client [DecidableEq KeyType] (r : Registry KeyType a) (i : KeyType)
    (base : Term Γ a) (p : Unary a .int) (ev : List (Contrast Γ))
    (cat : List (Feature Γ)) (ρ : Env Γ) (o : ObjectPort a)
    (h : discoverObject base p ev cat ρ = some o) (client : Unary a b) :
    invoke (install r i o) i client = some (run client (eval base ρ)) := by
  rw [invoke_install_here,discoverObject_compat h]

end CGB.GenerativeCausalDomain.V10
