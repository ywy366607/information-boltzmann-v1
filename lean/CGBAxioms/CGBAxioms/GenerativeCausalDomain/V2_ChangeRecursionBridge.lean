import CGBAxioms.GenerativeCausalDomain.V1D_ChangeAlgebraAndLearning
import CGBAxioms.GenerativeCausalDomain.V2_OrderedRecursionBridge

/-! Candidate: extend V1D rather than create a second change-action interface.
Nonlinear credit, source/target dependent edits, and a precise reuse theorem
for recursive approximation. No claim of efficient search for arbitrary edits. -/
noncomputable section
namespace CGB.GenerativeCausalDomain
open OmegaCompletePartialOrder

namespace ChangeDeriv

/-- General value pullback on the change carrier itself, not just its linear
cotangent approximation. The value can be nonlinear and non-additive. -/
def pullbackValue {A ΔA B ΔB : Type*}
    {cA : ChangeAction A ΔA} {cB : ChangeAction B ΔB} {f : A → B}
    (df : ChangeDeriv cA cB f) (a : A) (V : ΔB → ℝ) : ΔA → ℝ :=
  fun δ => V (df.df a δ)

 theorem pullbackValue_comp {A ΔA B ΔB C ΔC : Type*}
    {cA : ChangeAction A ΔA} {cB : ChangeAction B ΔB} {cC : ChangeAction C ΔC}
    {f : A → B} {g : B → C}
    (df : ChangeDeriv cA cB f) (dg : ChangeDeriv cB cC g)
    (a : A) (V : ΔC → ℝ) :
    (dg.comp df).pullbackValue a V = df.pullbackValue a (dg.pullbackValue (f a) V) := rfl

/-- Exact downstream loss difference (not a linearization) is preserved by
pullback through a regular finite-change derivative. -/
theorem pullback_loss_exact {A ΔA B ΔB : Type*}
    {cA : ChangeAction A ΔA} {cB : ChangeAction B ΔB} {f : A → B}
    (df : ChangeDeriv cA cB f) (a : A) (L : B → ℝ) (δ : ΔA) :
    df.pullbackValue a (fun db => L (cB.act (f a) db) - L (f a)) δ =
      L (f (cA.act a δ)) - L (f a) := by
  change L (cB.act (f a) (df.df a δ)) - L (f a) = L (f (cA.act a δ)) - L (f a)
  rw [← df.change_law]

end ChangeDeriv

/-- State-dependent edits with distinct source and target. An edge may be
impossible, noninvertible or change an object's type. -/
inductive TypedEditPath {A : Type*} (Edge : A → A → Type*) : A → A → Type _
  | nil (x : A) : TypedEditPath Edge x x
  | cons {x y z : A} : Edge x y → TypedEditPath Edge y z → TypedEditPath Edge x z

namespace TypedEditPath

def append {A : Type*} {E : A → A → Type*} {x y z : A} :
    TypedEditPath E x y → TypedEditPath E y z → TypedEditPath E x z
  | .nil _, q => q
  | .cons e p, q => .cons e (append p q)

 theorem append_nil {A : Type*} {E : A → A → Type*} {x y : A}
    (p : TypedEditPath E x y) : append p (.nil y) = p := by
  induction p with
  | nil => rfl
  | cons e p ih => simp only [append, ih]

 theorem append_assoc {A : Type*} {E : A → A → Type*} {x y z w : A}
    (p : TypedEditPath E x y) (q : TypedEditPath E y z) (r : TypedEditPath E z w) :
    append (append p q) r = append p (append q r) := by
  induction p with
  | nil => rfl
  | cons e p ih => simp only [append, ih]

/-- A semantic map must transport each *legal* edit between its actual endpoints. -/
def transport {A B : Type*} {E : A → A → Type*} {F : B → B → Type*}
    (f : A → B) (onEdge : ∀ {x y}, E x y → F (f x) (f y))
    {x y : A} : TypedEditPath E x y → TypedEditPath F (f x) (f y)
  | .nil x => .nil (f x)
  | .cons e p => .cons (onEdge e) (transport f onEdge p)

 theorem transport_append {A B : Type*} {E : A → A → Type*} {F : B → B → Type*}
    (f : A → B) (onEdge : ∀ {x y}, E x y → F (f x) (f y))
    {x y z : A} (p : TypedEditPath E x y) (q : TypedEditPath E y z) :
    transport f onEdge (append p q) = append (transport f onEdge p) (transport f onEdge q) := by
  induction p with
  | nil => rfl
  | cons e p ih => simp only [append, transport, ih]

/-- V1D ordinary change actions embed as legal arrows between values. This
forgets no endpoint conditions; different changes may have the same endpoints. -/
def actionEdge {A Δ : Type*} (c : ChangeAction A Δ) (x y : A) :=
  {δ : Δ // c.act x δ = y}

/-- Realize the regular derivative as a transport of legal change paths. -/
def derivativeEdge {A ΔA B ΔB : Type*}
    {cA : ChangeAction A ΔA} {cB : ChangeAction B ΔB} {f : A → B}
    (df : ChangeDeriv cA cB f) {x y : A} (e : actionEdge cA x y) :
    actionEdge cB (f x) (f y) :=
  ⟨df.df x e.val, by rw [← df.change_law, e.property]⟩

/-- An edit on the total family of V1D object types. The endpoint types may be
*different*. Edges describe allowed changes, not arbitrary replacement. -/
abbrev TypedState (Obj : Type*) (S : TypedChangeSystem Obj) := Sigma S.Carrier

/-- A simple concrete cross-type edit: extend a one-bit structure by a second
bit. Unlike a fixed-type monoid action, the source and target signatures differ. -/
inductive BitSchema
  | unary
  | binary

def BitCarrier : BitSchema → Type
  | .unary => Bool
  | .binary => Bool × Bool

inductive BitSchemaEdit : Sigma BitCarrier → Sigma BitCarrier → Type
  | addPort (b c : Bool) : BitSchemaEdit ⟨.unary, b⟩ ⟨.binary, (b,c)⟩
  | dropPort (b c : Bool) : BitSchemaEdit ⟨.binary, (b,c)⟩ ⟨.unary, b⟩

def addPortPath (b c : Bool) : TypedEditPath BitSchemaEdit ⟨.unary,b⟩ ⟨.binary,(b,c)⟩ :=
  .cons (.addPort b c) (.nil _)

end TypedEditPath

/-- Exact incremental recursion: if a new generator is pointwise above the old
one, its least fixed point can be obtained by starting from the old least fixed
point. This is semantic reuse, not a complexity bound. -/
theorem omegaLfp_restart_monotone {X : Type*} [OmegaCompletePartialOrder X] [OrderBot X]
    (oX : OmegaQBS X) (f g : OmegaQBSHom oX oX) (h : f ≤ g) :
    let old := OmegaQBS.omegaQbs_lfp oX f
    let hstep : old ≤ g.toHom old := by
      calc
        old = f.toHom old := (OmegaQBS.omegaQbs_lfp_sound oX f).1.symm
        _ ≤ g.toHom old := h old
    ωSup (fixedPoints.iterateChain g.toHom.toOrderHom old hstep) = OmegaQBS.omegaQbs_lfp oX g := by
  dsimp only
  let old := OmegaQBS.omegaQbs_lfp oX f
  have hs : old ≤ g.toHom old := by
    calc
      old = f.toHom old := (OmegaQBS.omegaQbs_lfp_sound oX f).1.symm
      _ ≤ g.toHom old := h old
  change ωSup (fixedPoints.iterateChain g.toHom.toOrderHom old hs) = _
  let c := fixedPoints.iterateChain g.toHom.toOrderHom old hs
  have hfix := (fixedPoints.ωSup_iterate_mem_fixedPoint g.toHom old hs).eq
  apply le_antisymm
  · exact fixedPoints.ωSup_iterate_le_prefixedPoint g.toHom old hs
      (OmegaQBS.omegaQbs_lfp_sound oX g).1.le (omegaLfp_mono_generator oX h)
  · exact (OmegaQBS.omegaQbs_lfp_sound oX g).2.1 _ hfix.le

end CGB.GenerativeCausalDomain
