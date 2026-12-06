import CGBAxioms.GenerativeCausalDomain.V10_InstitutiveSchema

/-! Executable adapter algebra for changing both input and output types.
A retraction states an exact backward-compatibility law, not a claim that
either interface can reconstruct information that was never captured. -/
namespace CGB.GenerativeCausalDomain.V10
open V8Change

abbrev Unary (a b : Ty) := Term [a] b
def run (t : Unary a b) (x : Val a) : Val b := eval t (consEnv x emptyEnv10)

theorem eval_call (t : Unary a b) (s : Term Γ a) (ρ : Env Γ) :
    eval (inline t s) ρ = run t (eval s ρ) :=
  eval_inline t s ρ emptyEnv10

structure Retraction (a b : Ty) where
  upgrade : Unary a b
  recover : Unary b a
  roundTrip : ∀ x, run recover (run upgrade x) = x

def Retraction.refl (a : Ty) : Retraction a a :=
  ⟨.var .here, .var .here, fun _ => rfl⟩

def Retraction.then (f : Retraction a b) (g : Retraction b c) : Retraction a c where
  upgrade := inline g.upgrade f.upgrade
  recover := inline f.recover g.recover
  roundTrip x := by
    simp only [run, eval_call]
    change run f.recover (run g.recover (run g.upgrade (run f.upgrade x))) = x
    rw [g.roundTrip, f.roundTrip]

def pairAdapt (f : Unary a c) (g : Unary b d) : Unary (.prod a b) (.prod c d) :=
  .pair (inline f (.fst (.var .here))) (inline g (.snd (.var .here)))

theorem run_pairAdapt (f : Unary a c) (g : Unary b d) (v : Val (.prod a b)) :
    run (pairAdapt f g) v = (run f v.1, run g v.2) := by
  simp [run, pairAdapt, eval, eval_call, consEnv]

def Retraction.prod (f : Retraction a b) (g : Retraction c d) :
    Retraction (.prod a c) (.prod b d) where
  upgrade := pairAdapt f.upgrade g.upgrade
  recover := pairAdapt f.recover g.recover
  roundTrip x := by rw [run_pairAdapt,run_pairAdapt,f.roundTrip,g.roundTrip]

/-- The parameter path of an arrow is contravariant. The output path is
covariant; even a function passed as a value may be adapted this way. -/
def arrowAdapt (argument : Unary a' a) (result : Unary b b') :
    Unary (.arr a b) (.arr a' b') :=
  .lam (inline result (.app (.var (.there .here)) (inline argument (.var .here))))

theorem run_arrowAdapt (argument : Unary a' a) (result : Unary b b')
    (f : Val (.arr a b)) (x : Val a') :
    run (arrowAdapt argument result) f x = run result (f (run argument x)) := by
  simp [run, arrowAdapt, eval, eval_call, consEnv]

def Retraction.arrow (arg : Retraction a a') (res : Retraction b b') :
    Retraction (.arr a b) (.arr a' b') where
  upgrade := arrowAdapt arg.recover res.upgrade
  recover := arrowAdapt arg.upgrade res.recover
  roundTrip f := by
    funext x
    rw [run_arrowAdapt,run_arrowAdapt,arg.roundTrip,res.roundTrip]

/-- The adapter neither draws another exogenous seed nor renormalizes. -/
def weightedAdapt (f : Unary a b) : Unary (.weighted a) (.weighted b) :=
  .bind (.var .here) (.pure (inline f (.var .here)))

theorem run_weightedAdapt (f : Unary a b) (m : Val (.weighted a)) (s : Seed) :
    run (weightedAdapt f) m s = (run f (m s).1,(m s).2) := by
  simp [run, weightedAdapt, eval, eval_call, consEnv]

def Retraction.weighted (f : Retraction a b) : Retraction (.weighted a) (.weighted b) where
  upgrade := weightedAdapt f.upgrade
  recover := weightedAdapt f.recover
  roundTrip m := by
    funext s
    rw [run_weightedAdapt,run_weightedAdapt,f.roundTrip]

/-- This constructor needs a *declared* default for a legacy producer.
Evidence-driven packing of an actual rich environment does not use it. -/
def Retraction.addField (default : Unary a b) : Retraction a (.prod a b) :=
  ⟨.pair (.var .here) default, .fst (.var .here), fun _ => rfl⟩

/-- Generates syntax at a new output type and a new whole input context. -/
def migrate (result : Retraction a b) (route : Sub Γ Δ) (old : Term Γ a) : Term Δ b :=
  inline result.upgrade (rewrite route old)

theorem migrate_roundtrip (result : Retraction a b) (route : Sub Γ Δ)
    (old : Term Γ a) (ρ : Env Δ) :
    run result.recover (eval (migrate result route old) ρ) = eval old (subEnv route ρ) := by
  rw [migrate,eval_call,eval_rewrite,result.roundTrip]

/-- The synthesizer generates the projection itself. Legacy callers are
rewritten under all syntax forms using the same migration compiler. -/
def legacyPort (a : Ty) (fs : List (Feature Γ)) : Unary (Layout a fs) a :=
  forget fs (.var .here)

def forgetVal (fs : List (Feature Γ)) (v : Val (Layout a fs)) : Val a :=
  match fs with
  | [] => v
  | _ :: fs => forgetVal fs v.1

theorem eval_forget (fs : List (Feature Γ)) (t : Term Δ (Layout a fs)) (ρ : Env Δ) :
    eval (forget fs t) ρ = forgetVal fs (eval t ρ) := by
  induction fs with
  | nil => rfl
  | cons f fs ih => exact ih (.fst t)

theorem run_legacyPort (base : Term Γ a) (fs : List (Feature Γ)) (ρ : Env Γ) :
    run (legacyPort a fs) (eval (pack base fs) ρ) = eval base ρ := by
  unfold run legacyPort
  rw [eval_forget]
  change forgetVal fs (eval (pack base fs) ρ) = _
  rw [← eval_forget,eval_forget_pack]

def rewrittenClient (fs : List (Feature Γ)) (client : Unary a b) : Unary (Layout a fs) b :=
  inline client (legacyPort a fs)

theorem rewrittenClient_on_new_provider (base : Term Γ a) (fs : List (Feature Γ))
    (client : Unary a b) (ρ : Env Γ) :
    run (rewrittenClient fs client) (eval (pack base fs) ρ) =
      run client (eval base ρ) := by
  change eval (inline client (legacyPort a fs)) _ = _
  rw [eval_call]
  change run client (run (legacyPort a fs) (eval (pack base fs) ρ)) = _
  rw [run_legacyPort]

end CGB.GenerativeCausalDomain.V10
