import CGBAxioms.GenerativeCausalDomain.V8_GenerativeChange

/-! Typed edits of V8 generated programs. This changes syntax (including
under binders); it is not the V8 environment-only compiler. -/
namespace CGB.GenerativeCausalDomain.V9StructuralEdit
open V8Change

/-- Each edit is indexed by its source tree, context, and result type.
The indices rule out edits at nonexistent child positions and wrong types. -/
inductive Edit : {Γ : List Ty} → {a : Ty} → Term Γ a → Type
  | keep {Γ a} {t : Term Γ a} : Edit t
  | replace {Γ a} {t : Term Γ a} (new : Term Γ a) : Edit t
  | literal {Γ} {old : Int} (new : Int) : Edit ((Term.lit old) : Term Γ .int)
  | add {Γ} {e f : Term Γ .int} (de : Edit e) (df : Edit f) : Edit (Term.add e f)
  | branch {Γ a} {g : Term Γ .int} {e f : Term Γ a}
      (dg : Edit g) (de : Edit e) (df : Edit f) : Edit (Term.ifZero g e f)
  | pair {Γ a b} {e : Term Γ a} {f : Term Γ b}
      (de : Edit e) (df : Edit f) : Edit (Term.pair e f)
  | fst {Γ a b} {e : Term Γ (.prod a b)} (de : Edit e) : Edit (Term.fst e)
  | snd {Γ a b} {e : Term Γ (.prod a b)} (de : Edit e) : Edit (Term.snd e)
  | lam {Γ a b} {e : Term (a :: Γ) b} (de : Edit e) : Edit (Term.lam e)
  | app {Γ a b} {e : Term Γ (.arr a b)} {f : Term Γ a}
      (de : Edit e) (df : Edit f) : Edit (Term.app e f)
  | loop {Γ a n} {seed : Term Γ a} {body : Term (a :: Γ) a}
      (ds : Edit seed) (db : Edit body) : Edit (Term.loop n seed body)
  | resize {Γ a n} {seed : Term Γ a} {body : Term (a :: Γ) a}
      (newCount : Nat) (ds : Edit seed) (db : Edit body) : Edit (Term.loop n seed body)
  | pure {Γ a} {e : Term Γ a} (de : Edit e) : Edit (Term.pure e)
  | score {Γ a old} {e : Term Γ (.weighted a)} (new : Nat) (de : Edit e) :
      Edit (Term.score old e)
  | bind {Γ a b} {e : Term Γ (.weighted a)} {body : Term (a :: Γ) (.weighted b)}
      (de : Edit e) (db : Edit body) : Edit (Term.bind e body)

/-- Executable patch of the source tree. -/
def target : {t : Term Γ a} → Edit t → Term Γ a
  | t, .keep => t
  | _, .replace new => new
  | _, .literal new => .lit new
  | _, .add de df => .add (target de) (target df)
  | _, .branch dg de df => .ifZero (target dg) (target de) (target df)
  | _, .pair de df => .pair (target de) (target df)
  | _, .fst de => .fst (target de)
  | _, .snd de => .snd (target de)
  | _, .lam de => .lam (target de)
  | _, .app de df => .app (target de) (target df)
  | _, @Edit.loop _ _ n _ _ ds db => .loop n (target ds) (target db)
  | _, .resize newCount ds db => .loop newCount (target ds) (target db)
  | _, .pure de => .pure (target de)
  | _, .score new de => .score new (target de)
  | _, .bind de db => .bind (target de) (target db)

def patchEnv (ρ : Env Γ) (dρ : DEnv Γ) : Env Γ :=
  fun {a} v => V8Change.patch a (ρ v) (dρ v)

theorem patchEnv_eq {ρ : Env Γ} {dρ : DEnv Γ} {σ : Env Γ} (h : EnvValid ρ dρ σ) :
    (patchEnv ρ dρ : Env Γ) = (@σ : Env Γ) := by
  funext a v
  exact patch_eq (h v)

/-- Syntax edit and environment edit travel together, including across
closures. A replaced subtree or resized loop is a localized recomputation.
A guard flip compares the previously active result with the newly active
result; it does not evaluate the newly inactive branch. -/
def propagate : {Γ : List Ty} → {a : Ty} → {t : Term Γ a} → Edit t → Env Γ → DEnv Γ → Delta a
  | _, _, t, .keep, ρ, dρ => derive t ρ dρ
  | _, _, t, .replace new, ρ, dρ => diff _ (eval t ρ) (eval new (patchEnv ρ dρ))
  | _, _, _, @Edit.literal _ old new, _, _ => new - old
  | _, _, _, .add de df, ρ, dρ => propagate de ρ dρ + propagate df ρ dρ
  | _, _, _, @Edit.branch _ _ g e f dg de df, ρ, dρ =>
    let old := eval g ρ = 0
    let new := eval g ρ + propagate dg ρ dρ = 0
    if old then
      if new then propagate de ρ dρ
      else diff _ (eval e ρ) (eval (target df) (patchEnv ρ dρ))
    else
      if new then diff _ (eval f ρ) (eval (target de) (patchEnv ρ dρ))
      else propagate df ρ dρ
  | _, _, _, .pair de df, ρ, dρ => (propagate de ρ dρ, propagate df ρ dρ)
  | _, _, _, .fst de, ρ, dρ => (propagate de ρ dρ).1
  | _, _, _, .snd de, ρ, dρ => (propagate de ρ dρ).2
  | _, _, _, .lam de, ρ, dρ =>
    fun x dx => propagate de (consEnv x ρ) (consDEnv dx dρ)
  | _, _, _, @Edit.app _ _ _ _ f de df, ρ, dρ => propagate de ρ dρ (eval f ρ) (propagate df ρ dρ)
  | _, _, _, @Edit.loop _ _ n seed body ds db, ρ, dρ => iterDelta
      (fun x => eval body (consEnv x ρ))
      (fun x dx => propagate db (consEnv x ρ) (consDEnv dx dρ))
      n (eval seed ρ) (propagate ds ρ dρ)
  | _, _, _, @Edit.resize _ _ n seed body newCount ds db, ρ, dρ =>
    diff _ (eval (.loop n seed body) ρ)
      (eval (.loop newCount (target ds) (target db)) (patchEnv ρ dρ))
  | _, _, _, .pure de, ρ, dρ => fun _ => (propagate de ρ dρ, none)
  | _, _, _, @Edit.score _ _ _ e new de, ρ, dρ => fun s =>
    let dr := propagate de ρ dρ s
    (dr.1, some (new * dr.2.getD (eval e ρ s).2))
  | _, _, _, @Edit.bind _ _ _ e body de db, ρ, dρ => fun s =>
    let r := eval e ρ s
    let dr := propagate de ρ dρ s
    let q := eval body (consEnv r.1 ρ) s
    let dq := propagate db (consEnv r.1 ρ) (consDEnv dr.1 dρ) s
    (dq.1, some (dr.2.getD r.2 * dq.2.getD q.2))

theorem propagate_valid {t : Term Γ a} (d : Edit t) (ρ : Env Γ)
    (dρ : DEnv Γ) (σ : Env Γ) (h : EnvValid ρ dρ σ) :
    Valid a (eval t ρ) (propagate d ρ dρ) (eval (target d) σ) := by
  induction d with
  | keep => exact derive_valid _ _ _ _ h
  | replace new =>
    simp only [propagate, target, patchEnv_eq h]
    exact (changeOps_correct _).2 _ _
  | @literal _ old new => exact (changeOps_correct .int).2 old new
  | add de df he hf =>
    have h₁ := he ρ dρ σ h
    have h₂ := hf ρ dρ σ h
    simp only [Valid] at h₁ h₂
    simp only [eval, target, propagate, Valid]
    rw [add_add_add_comm, h₁, h₂]
  | @branch _ _ g e f dg de df hg he hf =>
    have hg' := hg ρ dρ σ h
    have he' := he ρ dρ σ h
    have hf' := hf ρ dρ σ h
    simp only [Valid] at hg'
    by_cases ho : eval g ρ = 0 <;> by_cases hn : eval (target dg) σ = 0
    · simpa only [eval, target, propagate, hg', ite_eq_left ho, ite_eq_left hn] using he'
    · simp only [eval, target, propagate, hg', ite_eq_left ho, ite_eq_right hn, patchEnv_eq h]
      exact (changeOps_correct _).2 _ _
    · simp only [eval, target, propagate, hg', ite_eq_right ho, ite_eq_left hn, patchEnv_eq h]
      exact (changeOps_correct _).2 _ _
    · simpa only [eval, target, propagate, hg', ite_eq_right ho, ite_eq_right hn] using hf'
  | pair de df he hf => exact ⟨he ρ dρ σ h, hf ρ dρ σ h⟩
  | fst de he => exact (he ρ dρ σ h).1
  | snd de he => exact (he ρ dρ σ h).2
  | lam de he =>
    intro x dx y hx
    exact he _ _ _ (consValid h hx)
  | app de df he hf => exact he ρ dρ σ h _ _ _ (hf ρ dρ σ h)
  | loop ds db hs hb =>
    exact iterDelta_correct _ _ _ (fun x dx y hxy => hb _ _ _ (consValid h hxy))
      _ _ _ _ (hs ρ dρ σ h)
  | resize n ds db hs hb =>
    simp only [propagate, target, patchEnv_eq h]
    exact (changeOps_correct _).2 _ _
  | pure de he => exact fun _ => ⟨he ρ dρ σ h, rfl⟩
  | score new de he =>
    intro s
    obtain ⟨hv, hw⟩ := he ρ dρ σ h s
    exact ⟨hv, congrArg (new * ·) hw⟩
  | bind de db he hb =>
    intro s
    obtain ⟨hv, hw⟩ := he ρ dρ σ h s
    obtain ⟨kb, kw⟩ := hb _ _ _ (consValid h hv) s
    exact ⟨kb, congrArg₂ Nat.mul hw kw⟩

theorem propagate_correct {t : Term Γ a} (d : Edit t) (ρ : Env Γ)
    (dρ : DEnv Γ) (σ : Env Γ) (h : EnvValid ρ dρ σ) :
    patch a (eval t ρ) (propagate d ρ dρ) = eval (target d) σ :=
  patch_eq (propagate_valid d ρ dρ σ h)

/-- Higher-order correctness also holds when the argument changes. -/
theorem propagate_application {t : Term Γ (.arr a b)} (d : Edit t)
    (ρ : Env Γ) (dρ : DEnv Γ) (σ : Env Γ) (h : EnvValid ρ dρ σ)
    (x : Val a) (dx : Delta a) (y : Val a) (hx : Valid a x dx y) :
    patch b (eval t ρ x) (propagate d ρ dρ x dx) = eval (target d) σ y :=
  patch_eq (propagate_valid d ρ dρ σ h x dx y hx)

end CGB.GenerativeCausalDomain.V9StructuralEdit
