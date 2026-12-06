
import Mathlib.Tactic

/-! A finite executable generation language with a compositional discrete
derivative. The weighted effect is a shared finite scenario semantics, not
an assertion that contextual effects commute or that all of D is executable. -/
namespace CGB.GenerativeCausalDomain.V8Change

inductive Ty where
  | int
  | prod (a b : Ty)
  | arr (a b : Ty)
  | weighted (a : Ty)

abbrev Seed := Fin 4

@[reducible] def Val : Ty → Type
  | .int => Int
  | .prod a b => Val a × Val b
  | .arr a b => Val a → Val b
  | .weighted a => Seed → Val a × Nat

@[reducible] def Delta : Ty → Type
  | .int => Int
  | .prod a b => Delta a × Delta b
  | .arr a b => Val a → Delta a → Delta b
  | .weighted a => Seed → Delta a × Option Nat

structure ChangeOps (A DA : Type) where
  patch : A → DA → A
  diff : A → A → DA

def ops : (t : Ty) → ChangeOps (Val t) (Delta t)
  | .int => ⟨Int.add, fun x y => y - x⟩
  | .prod a b =>
    let A := ops a
    let B := ops b
    ⟨fun x d => (A.patch x.1 d.1,B.patch x.2 d.2),
      fun x y => (A.diff x.1 y.1,B.diff x.2 y.2)⟩
  | .arr a b =>
    let A := ops a
    let B := ops b
    ⟨fun f df x => B.patch (f x) (df x (A.diff x x)),
      fun f g x dx => B.diff (f x) (g (A.patch x dx))⟩
  | .weighted a =>
    let A := ops a
    ⟨fun x d s => (A.patch (x s).1 (d s).1,(d s).2.getD (x s).2),
      fun x y s => (A.diff (x s).1 (y s).1,some (y s).2)⟩

abbrev patch (t : Ty) := (ops t).patch
abbrev diff (t : Ty) := (ops t).diff

/-- The higher-order clause is stronger than pointwise equality at an
unchanged argument: it also certifies correctly changed arguments. -/
def Valid : (t : Ty) → Val t → Delta t → Val t → Prop
  | .int,x,d,y => x+d=y
  | .prod a b,x,d,y => Valid a x.1 d.1 y.1 ∧ Valid b x.2 d.2 y.2
  | .arr a b,f,df,g => ∀ x dx y, Valid a x dx y → Valid b (f x) (df x dx) (g y)
  | .weighted a,x,d,y => ∀ s, Valid a (x s).1 (d s).1 (y s).1 ∧
      (d s).2.getD (x s).2 = (y s).2

theorem changeOps_correct (t : Ty) :
    (∀ x d y, Valid t x d y → patch t x d = y) ∧
    (∀ x y, Valid t x (diff t x y) y) := by
  induction t with
  | int =>
    constructor
    · exact fun _ _ _ h => h
    · intro x y
      change x + (y - x) = y
      rw [Int.add_comm x, Int.sub_add_cancel]
  | prod a b ha hb =>
    constructor
    · intro x d y h
      exact Prod.ext (ha.1 _ _ _ h.1) (hb.1 _ _ _ h.2)
    · intro x y
      exact ⟨ha.2 _ _,hb.2 _ _⟩
  | arr a b ha hb =>
    constructor
    · intro f df g h
      funext x
      exact hb.1 _ _ _ (h x (diff a x x) x (ha.2 x x))
    · intro f g x dx y hv
      have e := ha.1 x dx y hv
      change Valid b (f x) (diff b (f x) (g (patch a x dx))) (g y)
      rw [e]
      exact hb.2 _ _
  | weighted a ha =>
    constructor
    · intro x d y h
      funext s
      exact Prod.ext (ha.1 _ _ _ (h s).1) (h s).2
    · intro x y s
      exact ⟨ha.2 _ _,rfl⟩

theorem patch_eq {t : Ty} {x : Val t} {d : Delta t} {y : Val t}
    (h : Valid t x d y) : patch t x d = y := (changeOps_correct t).1 x d y h

inductive Var : List Ty → Ty → Type
  | here : Var (a :: Γ) a
  | there : Var Γ a → Var (b :: Γ) a

inductive Term : List Ty → Ty → Type
  | var : Var Γ a → Term Γ a
  | lit : Int → Term Γ .int
  | add : Term Γ .int → Term Γ .int → Term Γ .int
  | ifZero : Term Γ .int → Term Γ a → Term Γ a → Term Γ a
  | pair : Term Γ a → Term Γ b → Term Γ (.prod a b)
  | fst : Term Γ (.prod a b) → Term Γ a
  | snd : Term Γ (.prod a b) → Term Γ b
  | lam : Term (a :: Γ) b → Term Γ (.arr a b)
  | app : Term Γ (.arr a b) → Term Γ a → Term Γ b
  | loop : Nat → Term Γ a → Term (a :: Γ) a → Term Γ a
  | pure : Term Γ a → Term Γ (.weighted a)
  | draw : (Seed → Int) → Term Γ (.weighted .int)
  | score : Nat → Term Γ (.weighted a) → Term Γ (.weighted a)
  | bind : Term Γ (.weighted a) → Term (a :: Γ) (.weighted b) → Term Γ (.weighted b)

abbrev Env (Γ : List Ty) := ∀ {a}, Var Γ a → Val a
abbrev DEnv (Γ : List Ty) := ∀ {a}, Var Γ a → Delta a

def consEnv (x : Val a) (ρ : Env Γ) : Env (a :: Γ)
  | _,.here => x
  | _,.there v => ρ v

def consDEnv (dx : Delta a) (dρ : DEnv Γ) : DEnv (a :: Γ)
  | _,.here => dx
  | _,.there v => dρ v

abbrev EnvValid (ρ : Env Γ) (dρ : DEnv Γ) (σ : Env Γ) :=
  ∀ {a} (v : Var Γ a), Valid a (ρ v) (dρ v) (σ v)

theorem consValid {ρ : Env Γ} {dρ : DEnv Γ} {σ : Env Γ}
    (h : EnvValid ρ dρ σ) {x : Val a} {dx : Delta a} {y : Val a}
    (hx : Valid a x dx y) :
    EnvValid (consEnv x ρ) (consDEnv dx dρ) (consEnv y σ) := by
  intro b v
  cases v with
  | here => exact hx
  | there v => exact h v

def iter (f : A → A) : Nat → A → A
  | 0,x => x
  | n+1,x => iter f n (f x)

def iterDelta (f : Val a → Val a) (df : Val a → Delta a → Delta a) :
    Nat → Val a → Delta a → Delta a
  | 0,_,dx => dx
  | n+1,x,dx => iterDelta f df n (f x) (df x dx)

theorem iterDelta_correct {a : Ty} (f g : Val a → Val a)
    (df : Val a → Delta a → Delta a)
    (h : ∀ x dx y, Valid a x dx y → Valid a (f x) (df x dx) (g y)) :
    ∀ n x dx y, Valid a x dx y →
      Valid a (iter f n x) (iterDelta f df n x dx) (iter g n y) := by
  intro n
  induction n with
  | zero => exact fun _ _ _ hxy => hxy
  | succ n ih => exact fun x dx y hxy => ih _ _ _ (h x dx y hxy)

def eval : Term Γ a → Env Γ → Val a
  | .var v,ρ => ρ v
  | .lit k,_ => k
  | .add e f,ρ => eval e ρ + eval f ρ
  | .ifZero g e f,ρ => if eval g ρ = 0 then eval e ρ else eval f ρ
  | .pair e f,ρ => (eval e ρ,eval f ρ)
  | .fst e,ρ => (eval e ρ).1
  | .snd e,ρ => (eval e ρ).2
  | .lam e,ρ => fun x => eval e (consEnv x ρ)
  | .app e f,ρ => eval e ρ (eval f ρ)
  | .loop n seed body,ρ => iter (fun x => eval body (consEnv x ρ)) n (eval seed ρ)
  | .pure e,ρ => fun _ => (eval e ρ,1)
  | .draw row,_ => fun s => (row s,1)
  | .score k e,ρ => fun s => let r := eval e ρ s; (r.1,k*r.2)
  | .bind e body,ρ => fun s =>
    let r := eval e ρ s
    let q := eval body (consEnv r.1 ρ) s
    (q.1,r.2*q.2)

/-- Compiler by syntax recursion. An addition compiles to an addition of
deltas, not to full evaluation of a changed expression. The closure rule
transports the captured environment and the argument together. -/
def derive : Term Γ a → Env Γ → DEnv Γ → Delta a
  | .var v,_,dρ => dρ v
  | .lit _,_,_ => 0
  | .add e f,ρ,dρ => derive e ρ dρ + derive f ρ dρ
  | .ifZero g e f,ρ,dρ =>
    let old := eval g ρ = 0
    let new := eval g ρ + derive g ρ dρ = 0
    if old then
      if new then derive e ρ dρ
      else diff _ (eval e ρ) (patch _ (eval f ρ) (derive f ρ dρ))
    else
      if new then diff _ (eval f ρ) (patch _ (eval e ρ) (derive e ρ dρ))
      else derive f ρ dρ
  | .pair e f,ρ,dρ => (derive e ρ dρ,derive f ρ dρ)
  | .fst e,ρ,dρ => (derive e ρ dρ).1
  | .snd e,ρ,dρ => (derive e ρ dρ).2
  | .lam e,ρ,dρ => fun x dx => derive e (consEnv x ρ) (consDEnv dx dρ)
  | .app e f,ρ,dρ => derive e ρ dρ (eval f ρ) (derive f ρ dρ)
  | .loop n seed body,ρ,dρ => iterDelta
    (fun x => eval body (consEnv x ρ))
    (fun x dx => derive body (consEnv x ρ) (consDEnv dx dρ))
    n (eval seed ρ) (derive seed ρ dρ)
  | .pure e,ρ,dρ => fun _ => (derive e ρ dρ,none)
  | .draw _,_,_ => fun _ => (0,none)
  | .score k e,ρ,dρ => fun s =>
    let dr := derive e ρ dρ s
    (dr.1, dr.2.map (k * ·))
  | .bind e body,ρ,dρ => fun s =>
    let r := eval e ρ s
    let dr := derive e ρ dρ s
    let q := eval body (consEnv r.1 ρ) s
    let dq := derive body (consEnv r.1 ρ) (consDEnv dr.1 dρ) s
    (dq.1, some (dr.2.getD r.2 * dq.2.getD q.2))

theorem derive_valid (t : Term Γ a) (ρ : Env Γ) (dρ : DEnv Γ) (σ : Env Γ)
    (h : EnvValid ρ dρ σ) : Valid a (eval t ρ) (derive t ρ dρ) (eval t σ) := by
  induction t with
  | var v => exact h v
  | lit k => exact Int.add_zero k
  | add e f he hf =>
    have h₁ := he ρ dρ σ h
    have h₂ := hf ρ dρ σ h
    change eval e ρ + derive e ρ dρ = eval e σ at h₁
    change eval f ρ + derive f ρ dρ = eval f σ at h₂
    change eval e ρ + eval f ρ + (derive e ρ dρ + derive f ρ dρ) = eval e σ + eval f σ
    rw [add_add_add_comm, h₁, h₂]
  | ifZero g e f hg he hf =>
    have h₀ := hg ρ dρ σ h
    change eval g ρ + derive g ρ dρ = eval g σ at h₀
    have he' := he ρ dρ σ h
    have hf' := hf ρ dρ σ h
    by_cases ho : eval g ρ = 0 <;> by_cases hn : eval g σ = 0
    · simpa only [eval, derive, h₀, if_pos ho, if_pos hn] using he'
    · simp only [eval, derive, h₀, if_pos ho, if_neg hn, patch_eq hf']
      apply (changeOps_correct _).2
    · simp only [eval, derive, h₀, if_neg ho, if_pos hn, patch_eq he']
      apply (changeOps_correct _).2
    · simpa only [eval, derive, h₀, if_neg ho, if_neg hn] using hf'
  | pair e f he hf => exact ⟨he ρ dρ σ h,hf ρ dρ σ h⟩
  | fst e he => exact (he ρ dρ σ h).1
  | snd e he => exact (he ρ dρ σ h).2
  | lam e he =>
    intro x dx y hx
    exact he _ _ _ (consValid h hx)
  | app e f he hf => exact he ρ dρ σ h _ _ _ (hf ρ dρ σ h)
  | loop n initial body he hb =>
    exact iterDelta_correct _ _ _ (fun x dx y hxy => hb _ _ _ (consValid h hxy))
      n _ _ _ (he ρ dρ σ h)
  | pure e he =>
    exact fun _ => ⟨he ρ dρ σ h,rfl⟩
  | draw row => exact fun s => ⟨Int.add_zero (row s),rfl⟩
  | score k e he =>
    intro s
    obtain ⟨hv,hw⟩ := he ρ dρ σ h s
    refine ⟨hv,?_⟩
    change ((derive e ρ dρ s).2.map (k * ·)).getD (k * (eval e ρ s).2) =
      k * (eval e σ s).2
    rw [← hw]
    cases (derive e ρ dρ s).2 <;> rfl
  | bind e body he hb =>
    intro s
    obtain ⟨hv,hw⟩ := he ρ dρ σ h s
    obtain ⟨kb,kw⟩ := hb _ _ _ (consValid h hv) s
    refine ⟨kb,?_⟩
    change (derive e ρ dρ s).2.getD (eval e ρ s).2 *
        (derive body _ _ s).2.getD (eval body _ s).2 =
      (eval e σ s).2 * (eval body _ s).2
    rw [hw,kw]

theorem derive_correct (t : Term Γ a) (ρ : Env Γ) (dρ : DEnv Γ) (σ : Env Γ)
    (h : EnvValid ρ dρ σ) : patch a (eval t ρ) (derive t ρ dρ) = eval t σ :=
  patch_eq (derive_valid t ρ dρ σ h)

/-- Unlike just comparing functions at unchanged arguments, the
synthesized closure change is certified under simultaneous environment
and argument changes. -/
theorem higher_order_change_correct (t : Term Γ (.arr a b))
    (ρ : Env Γ) (dρ : DEnv Γ) (σ : Env Γ) (h : EnvValid ρ dρ σ)
    (x : Val a) (dx : Delta a) (y : Val a) (hx : Valid a x dx y) :
    patch b (eval t ρ x) (derive t ρ dρ x dx) = eval t σ y :=
  patch_eq (derive_valid t ρ dρ σ h x dx y hx)

abbrev testCtx : List Ty := [.int]

def testFn : Term testCtx (.arr .int .int) :=
  .lam (.loop 3 (.var .here) (.add (.var .here) (.var (.there (.there .here)))))

def testArg : Term testCtx .int := .add (.var .here) (.lit 2)

def testProgram : Term testCtx (.weighted (.prod .int .int)) :=
  .bind (.score 2 (.draw (fun s => s.val))) (.pure (.pair
    (.app (.lam (.loop 3 (.var .here) (.add (.var .here) (.var (.there (.there (.there .here)))))))
      (.add (.var (.there .here)) (.lit 2)))
    (.var .here)))

def testEnv (n : Int) : Env testCtx
  | _,.here => n
  | _,.there v => nomatch v

def testDelta (d : Int) : DEnv testCtx
  | _,.here => d
  | _,.there v => nomatch v

/-- Both the captured input and the application argument change. Recursion
propagates the same closure edit through three iterations. -/
theorem closure_delta_example :
    eval (.app testFn testArg) (testEnv 10) = 42 ∧
    derive (.app testFn testArg) (testEnv 10) (testDelta 3) = 12 ∧
    eval (.app testFn testArg) (testEnv 13) = 54 := by decide

theorem weighted_change_example :
    patch _ (eval testProgram (testEnv 10)) (derive testProgram (testEnv 10) (testDelta 3)) 2 =
      (((54,2),2) : (Int × Int) × Nat) := by decide

end CGB.GenerativeCausalDomain.V8Change

