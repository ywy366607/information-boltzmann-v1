import CGBAxioms.GenerativeCausalDomain.V10_TypedMigration
import Mathlib.Data.List.Sublists

/-! The search synthesizes a product signature from an arbitrary finite
catalogue of typed executable fields. No candidate schema or preferred
direction of change is supplied. Evidence and the subsequent compiler use
the same fields, not unrelated names. -/
namespace CGB.GenerativeCausalDomain.V10
open V8Change

def emptyEnv10 : Env [] := fun v => nomatch v

structure Feature (Γ : List Ty) where
  ty : Ty
  field : Term Γ ty
  probe : Term [ty] .int
  cost : Nat

def observe (probe : Term [a] .int) (x : Val a) : Int :=
  eval probe (consEnv x emptyEnv10)

def Feature.read (f : Feature Γ) (ρ : Env Γ) : Int :=
  observe f.probe (eval f.field ρ)

structure Contrast (Γ : List Ty) where
  left : Env Γ
  right : Env Γ
  targetLeft : Int
  targetRight : Int

def mandatory (legacy : Term Γ a) (p : Term [a] .int) (e : Contrast Γ) : Bool :=
  (observe p (eval legacy e.left) == observe p (eval legacy e.right)) &&
    !(e.targetLeft == e.targetRight)

def separates (fs : List (Feature Γ)) (e : Contrast Γ) : Bool :=
  fs.any (fun f => !(f.read e.left == f.read e.right))

def covers (legacy : Term Γ a) (p : Term [a] .int) (evidence : List (Contrast Γ))
    (fs : List (Feature Γ)) : Bool :=
  evidence.all (fun e => !(mandatory legacy p e) || separates fs e)

def bill (fs : List (Feature Γ)) : Nat := (fs.map Feature.cost).sum

/-- A total minimum over a finite generated set. Ties retain the earlier
candidate; empty input yields absence rather than a fabricated edit. -/
def cheapest (cost : X → Nat) : List X → Option X
  | [] => none
  | x :: xs =>
    match cheapest cost xs with
    | none => some x
    | some y => if cost x ≤ cost y then some x else some y

theorem cheapest_spec (cost : X → Nat) (xs : List X) :
    match cheapest cost xs with
    | none => xs = []
    | some x => x ∈ xs ∧ ∀ y ∈ xs, cost x ≤ cost y := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    cases h : cheapest cost xs with
    | none =>
      simp only [h] at ih
      subst xs
      simp [cheapest]
    | some z =>
      simp only [h] at ih
      simp only [cheapest,h]
      by_cases hx : cost x ≤ cost z
      · rw [if_pos hx]
        exact ⟨List.mem_cons_self, fun y hy => by
          rcases List.mem_cons.mp hy with rfl | hy
          · exact Nat.le_refl _
          · exact hx.trans (ih.2 _ hy)⟩
      · rw [if_neg hx]
        exact ⟨List.mem_cons_of_mem _ ih.1, fun y hy => by
          rcases List.mem_cons.mp hy with rfl | hy
          · exact Nat.le_of_lt (Nat.lt_of_not_le hx)
          · exact ih.2 _ hy⟩

def admissible (legacy : Term Γ a) (p : Term [a] .int) (evidence : List (Contrast Γ))
    (catalogue : List (Feature Γ)) :=
  catalogue.sublists.filter (covers legacy p evidence)

def invent (legacy : Term Γ a) (p : Term [a] .int) (evidence : List (Contrast Γ))
    (catalogue : List (Feature Γ)) :=
  cheapest bill (admissible legacy p evidence catalogue)

theorem invent_minimum {legacy : Term Γ a} {p : Term [a] .int}
    {evidence : List (Contrast Γ)} {catalogue fs : List (Feature Γ)}
    (h : invent legacy p evidence catalogue = some fs) :
    List.Sublist fs catalogue ∧ covers legacy p evidence fs = true ∧
    ∀ gs, List.Sublist gs catalogue → covers legacy p evidence gs = true → bill fs ≤ bill gs := by
  have H := cheapest_spec bill (admissible legacy p evidence catalogue)
  change cheapest bill (admissible legacy p evidence catalogue) = some fs at h
  rw [h] at H
  have Hmem := List.mem_filter.mp H.1
  exact ⟨List.mem_sublists.mp Hmem.1, Hmem.2,
    fun gs hs hg => H.2 gs (List.mem_filter.mpr ⟨List.mem_sublists.mpr hs,hg⟩)⟩

theorem invent_defer_iff (legacy : Term Γ a) (p : Term [a] .int)
    (evidence : List (Contrast Γ)) (catalogue : List (Feature Γ)) :
    invent legacy p evidence catalogue = none ↔
      ¬ ∃ fs, List.Sublist fs catalogue ∧ covers legacy p evidence fs = true := by
  constructor
  · intro hn ⟨fs,hs,hc⟩
    have H := cheapest_spec bill (admissible legacy p evidence catalogue)
    change cheapest bill (admissible legacy p evidence catalogue) = none at hn
    rw [hn] at H
    have hm : fs ∈ admissible legacy p evidence catalogue :=
      List.mem_filter.mpr ⟨List.mem_sublists.mpr hs,hc⟩
    simp [H] at hm
  · intro hn
    cases h : invent legacy p evidence catalogue with
    | none => rfl
    | some fs =>
      have H := invent_minimum h
      exact (hn ⟨fs,H.1,H.2.1⟩).elim

/-- A difference required by two records cannot be predicted from the
legacy observation alone. This concerns exactly that observation, not
hidden inputs the predictor might access by another route. -/
theorem legacy_collision {legacy : Term Γ a} {p : Term [a] .int} {e : Contrast Γ}
    (h : mandatory legacy p e = true) :
    ¬ ∃ predict : Int → Int,
      predict (observe p (eval legacy e.left)) = e.targetLeft ∧
      predict (observe p (eval legacy e.right)) = e.targetRight := by
  simp [mandatory] at h
  rintro ⟨f,h₁,h₂⟩
  exact h.2 (h₁.symm.trans ((congrArg f h.1).trans h₂))

/-- Typed output signature: the retained channel is nested under only the
selected heterogeneous fields, with no extra unselected state. -/
def Layout (a : Ty) : List (Feature Γ) → Ty
  | [] => a
  | f :: fs => .prod (Layout a fs) f.ty

def pack (base : Term Γ a) : (fs : List (Feature Γ)) → Term Γ (Layout a fs)
  | [] => base
  | f :: fs => .pair (pack base fs) f.field

def forget (fs : List (Feature Γ)) (t : Term Δ (Layout a fs)) : Term Δ a :=
  match fs with
  | [] => t
  | _ :: fs => forget fs (.fst t)

theorem eval_forget_pack (base : Term Γ a) (fs : List (Feature Γ)) (ρ : Env Γ) :
    eval (forget fs (pack base fs)) ρ = eval base ρ := by
  induction fs with
  | nil => rfl
  | cons f fs ih =>
    have generalForget (s t : Term Γ (Layout a fs)) (hs : eval s ρ = eval t ρ) :
        eval (forget fs s) ρ = eval (forget fs t) ρ := by
      clear ih f
      induction fs with
      | nil => exact hs
      | cons g gs hg => exact hg (.fst s) (.fst t) (congrArg Prod.fst hs)
    exact (generalForget (.fst (pack base (f :: fs))) (pack base fs) rfl).trans ih

def fingerprints (fs : List (Feature Γ)) (v : Val (Layout a fs)) : List Int :=
  match fs with
  | [] => []
  | f :: fs => observe f.probe v.2 :: fingerprints fs v.1

theorem fingerprints_pack (base : Term Γ a) (fs : List (Feature Γ)) (ρ : Env Γ) :
    fingerprints fs (eval (pack base fs) ρ) = fs.map (fun f => f.read ρ) := by
  induction fs with
  | nil => rfl
  | cons f fs ih =>
    change f.read ρ :: fingerprints fs (eval (pack base fs) ρ) = _
    rw [ih,List.map_cons]

theorem separates_fingerprint {base : Term Γ a} {fs : List (Feature Γ)}
    {e : Contrast Γ} (h : separates fs e = true) :
    fingerprints fs (eval (pack base fs) e.left) ≠
      fingerprints fs (eval (pack base fs) e.right) := by
  rw [fingerprints_pack,fingerprints_pack]
  induction fs with
  | nil => simp [separates] at h
  | cons f fs ih =>
    simp only [separates, List.any_cons, Bool.or_eq_true] at h
    intro he
    have hc := List.cons.inj he
    rcases h with head | tail
    · simpa [hc.1] using head
    · exact ih tail hc.2

/-- Every historical contrast rejected by the old representation has
distinct *compiled* new records, for any successful synthesized signature. -/
theorem invented_breaks_collisions {base : Term Γ a} {p : Term [a] .int}
    {ev : List (Contrast Γ)} {catalogue fs : List (Feature Γ)}
    (h : invent base p ev catalogue = some fs) {e : Contrast Γ} (he : e ∈ ev)
    (hm : mandatory base p e = true) :
    eval (pack base fs) e.left ≠ eval (pack base fs) e.right := by
  have H : covers base p ev fs = true := (invent_minimum h).2.1
  have hc := List.all_eq_true.mp (show ev.all _ = true from H) e he
  have hs : separates fs e = true := by simpa only [hm, Bool.not_true, Bool.false_or] using hc
  exact fun eq => separates_fingerprint (base := base) hs (congrArg (fingerprints fs) eq)

end CGB.GenerativeCausalDomain.V10
