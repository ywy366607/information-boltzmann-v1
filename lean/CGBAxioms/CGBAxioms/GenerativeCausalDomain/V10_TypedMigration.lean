import CGBAxioms.GenerativeCausalDomain.V8_GenerativeChange

/-! Capture-avoiding, simultaneous, typed call-site migration. Unlike V9
edits the caller's context and interface types need not be the same. -/
namespace CGB.GenerativeCausalDomain.V10
open V8Change

abbrev Ren (Γ Δ : List Ty) := ∀ {a}, Var Γ a → Var Δ a
abbrev Sub (Γ Δ : List Ty) := ∀ {a}, Var Γ a → Term Δ a

def liftRen (r : Ren Γ Δ) : Ren (b :: Γ) (b :: Δ)
  | _, .here => .here
  | _, .there v => .there (r v)

def rename (r : Ren Γ Δ) : Term Γ a → Term Δ a
  | .var v => .var (r v)
  | .lit n => .lit n
  | .add f g => .add (rename r f) (rename r g)
  | .ifZero c f g => .ifZero (rename r c) (rename r f) (rename r g)
  | .pair f g => .pair (rename r f) (rename r g)
  | .fst f => .fst (rename r f)
  | .snd f => .snd (rename r f)
  | .lam f => .lam (rename (liftRen r) f)
  | .app f g => .app (rename r f) (rename r g)
  | .loop n f g => .loop n (rename r f) (rename (liftRen r) g)
  | .pure f => .pure (rename r f)
  | .draw row => .draw row
  | .score n f => .score n (rename r f)
  | .bind f g => .bind (rename r f) (rename (liftRen r) g)

def renEnv (r : Ren Γ Δ) (ρ : Env Δ) : Env Γ := fun v => ρ (r v)
def subEnv (s : Sub Γ Δ) (ρ : Env Δ) : Env Γ := fun v => eval (s v) ρ

@[simp] theorem renEnv_lift (r : Ren Γ Δ) (ρ : Env Δ) (x : Val b) :
    @renEnv (b :: Γ) (b :: Δ) (liftRen r) (consEnv x ρ) =
      @consEnv b Γ x (renEnv r ρ) := by
  funext a v
  cases v <;> rfl

theorem eval_rename (t : Term Γ a) (r : Ren Γ Δ) (ρ : Env Δ) :
    eval (rename r t) ρ = eval t (renEnv r ρ) := by
  induction t generalizing Δ <;> simp [rename, eval, renEnv, *]

def liftSub (s : Sub Γ Δ) : Sub (b :: Γ) (b :: Δ)
  | _, .here => .var .here
  | _, .there v => rename (fun w => .there w) (s v)

@[simp] theorem subEnv_lift (s : Sub Γ Δ) (ρ : Env Δ) (x : Val b) :
    @subEnv (b :: Γ) (b :: Δ) (liftSub s) (consEnv x ρ) =
      @consEnv b Γ x (subEnv s ρ) := by
  funext a v
  cases v with
  | here => rfl
  | there v =>
    change eval (rename (fun w => .there w) (s v)) (consEnv x ρ) = eval (s v) ρ
    rw [eval_rename]
    rfl

def rewrite (s : Sub Γ Δ) : Term Γ a → Term Δ a
  | .var v => s v
  | .lit n => .lit n
  | .add f g => .add (rewrite s f) (rewrite s g)
  | .ifZero c f g => .ifZero (rewrite s c) (rewrite s f) (rewrite s g)
  | .pair f g => .pair (rewrite s f) (rewrite s g)
  | .fst f => .fst (rewrite s f)
  | .snd f => .snd (rewrite s f)
  | .lam f => .lam (rewrite (liftSub s) f)
  | .app f g => .app (rewrite s f) (rewrite s g)
  | .loop n f g => .loop n (rewrite s f) (rewrite (liftSub s) g)
  | .pure f => .pure (rewrite s f)
  | .draw row => .draw row
  | .score n f => .score n (rewrite s f)
  | .bind f g => .bind (rewrite s f) (rewrite (liftSub s) g)

theorem eval_rewrite (t : Term Γ a) (s : Sub Γ Δ) (ρ : Env Δ) :
    eval (rewrite s t) ρ = eval t (subEnv s ρ) := by
  induction t generalizing Δ <;> simp [rewrite, eval, subEnv, *]

def single (t : Term Δ a) : Sub [a] Δ
  | _, .here => t

def inline (consumer : Term [a] b) (producer : Term Γ a) : Term Γ b :=
  rewrite (single producer) consumer

theorem eval_inline (consumer : Term [a] b) (producer : Term Γ a) (ρ : Env Γ)
    (empty : Env []) :
    eval (inline consumer producer) ρ = eval consumer (consEnv (eval producer ρ) empty) := by
  rw [inline, eval_rewrite]
  congr 1
  funext c v
  cases v with
  | here => rfl
  | there v => nomatch v

end CGB.GenerativeCausalDomain.V10
