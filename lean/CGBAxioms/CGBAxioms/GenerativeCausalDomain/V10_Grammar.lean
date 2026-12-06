import CGBAxioms.GenerativeCausalDomain.V10_EvidenceCompiler

/-! Bounded typed feature invention. Productions can use any existing
generator term at any arity and output type, including closures, effects,
and finite iterators. The engine enumerates compatible wires rather than
requiring an author to list each concrete feature expression. -/
namespace CGB.GenerativeCausalDomain.V10
open V8Change

deriving instance DecidableEq for Ty

structure Recipe where
  inputs : List Ty
  output : Ty
  body : Term inputs output
  probe : Unary output .int
  overhead : Nat

inductive Wires (Γ : List Ty) : List Ty → Type
  | nil : Wires Γ []
  | cons {as : List Ty} : Term Γ a → Nat → Wires Γ as → Wires Γ (a :: as)

def Wires.route : Wires Γ Δ → Sub Δ Γ
  | .nil, _, v => nomatch v
  | .cons t _ _, _, .here => t
  | .cons _ _ ws, _, .there v => ws.route v

def Wires.cost : Wires Γ Δ → Nat
  | .nil => 0
  | .cons _ c ws => c + ws.cost

def Wires.env : Wires Γ Δ → Env Γ → Env Δ
  | .nil, _ => emptyEnv10
  | .cons t _ ws, ρ => consEnv (eval t ρ) (ws.env ρ)

theorem wires_route_env (w : Wires Γ Δ) (ρ : Env Γ) {a : Ty} (v : Var Δ a) :
    subEnv w.route ρ v = w.env ρ v := by
  induction w with
  | nil => nomatch v
  | cons t c ws ih =>
    cases v with
    | here => rfl
    | there v => exact ih v

def Recipe.emit (r : Recipe) (w : Wires Γ r.inputs) : Feature Γ :=
  ⟨r.output,rewrite w.route r.body,r.probe,r.overhead + w.cost⟩

theorem emit_read (r : Recipe) (w : Wires Γ r.inputs) (ρ : Env Γ) :
    (r.emit w).read ρ = observe r.probe (eval r.body (w.env ρ)) := by
  change observe _ (eval (rewrite w.route r.body) ρ) = _
  rw [eval_rewrite]
  congr 1
  congr 1
  funext a v
  exact wires_route_env w ρ v

def choices (pool : List (Feature Γ)) (a : Ty) : List (Term Γ a × Nat) :=
  pool.filterMap (fun f =>
    if h : f.ty = a then some (h ▸ f.field,f.cost) else none)

def allWires (pool : List (Feature Γ)) : (Δ : List Ty) → List (Wires Γ Δ)
  | [] => [.nil]
  | a :: as => (choices pool a).flatMap (fun (t,c) =>
    (allWires pool as).map (fun w => .cons t c w))

theorem choice_present (pool : List (Feature Γ)) (f : Feature Γ) (h : f ∈ pool) :
    (f.field,f.cost) ∈ choices pool f.ty := by
  apply List.mem_filterMap.mpr
  exact ⟨f,h,by simp⟩

theorem wire_present (pool : List (Feature Γ)) (a : Ty) (Δ : List Ty)
    (t : Term Γ a) (cost : Nat) (w : Wires Γ Δ)
    (h : (t,cost) ∈ choices pool a) (hw : w ∈ allWires pool Δ) :
    .cons t cost w ∈ allWires pool (a :: Δ) := by
  exact List.mem_flatMap.mpr ⟨(t,cost),h,List.mem_map.mpr ⟨w,hw,rfl⟩⟩

def expansion (recipes : List Recipe) (pool : List (Feature Γ)) : List (Feature Γ) :=
  recipes.flatMap (fun r => (allWires pool r.inputs).map r.emit)

def generate (recipes : List Recipe) (seed : List (Feature Γ)) : Nat → List (Feature Γ)
  | 0 => seed
  | n+1 => let pool := generate recipes seed n; pool ++ expansion recipes pool

theorem generated_step (recipes : List Recipe) (seed : List (Feature Γ)) (n : Nat)
    (r : Recipe) (hr : r ∈ recipes) (w : Wires Γ r.inputs)
    (hw : w ∈ allWires (generate recipes seed n) r.inputs) :
    r.emit w ∈ generate recipes seed (n+1) := by
  apply List.mem_append_right
  exact List.mem_flatMap.mpr ⟨r,hr,List.mem_map.mpr ⟨w,hw,rfl⟩⟩

/-- Evidence selection can now prefer a synthesized expression: neither
the final field nor the final interface signature is prescribed. -/
def learnSignature (base : Term Γ a) (p : Unary a .int) (rows : List (Row Γ))
    (recipes : List Recipe) (seed : List (Feature Γ)) (depth : Nat) :=
  invent base p (contrasts rows) (generate recipes seed depth)

end CGB.GenerativeCausalDomain.V10
