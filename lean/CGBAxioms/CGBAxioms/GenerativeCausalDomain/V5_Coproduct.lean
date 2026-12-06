import CGBAxioms.GenerativeCausalDomain.V5_PartialEP
import Mathlib.Order.Sum.Order

/-! Unlifted disjoint coproduct: chains remain in one summand, and a plot is
specified by its two partial projections. Empty summands are allowed. -/
noncomputable section
open OmegaCompletePartialOrder MeasureTheory
namespace CGB.GenerativeCausalDomain
namespace OmegaCoproduct
open OrderedPartiality
local instance (X : Type*) [OmegaCompletePartialOrder X] :
    OmegaCompletePartialOrder (WithBot X) := orderedWithBotCPO X

variable {X Y Z : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
  [OmegaCompletePartialOrder Z]

private theorem chainSide (c : Chain (X ⊕ Y)) :
    (∃ a : Chain X, ∀ n, c n = Sum.inl (a n)) ∨
    (∃ b : Chain Y, ∀ n, c n = Sum.inr (b n)) := by
  classical
  cases h : c 0 with
  | inl x =>
    have hx (n : ℕ) : ∃ x', c n = Sum.inl x' := by
      have hn := c.monotone (Nat.zero_le n)
      change c 0 ≤ c n at hn
      rw [h] at hn
      cases he : c n with
      | inl x' => exact ⟨x', rfl⟩
      | inr y => exact (Sum.not_inl_le_inr (he ▸ hn)).elim
    choose a ha using hx
    refine Or.inl ⟨⟨a, fun i j hij => ?_⟩, ha⟩
    have hh := c.monotone hij
    change c i ≤ c j at hh
    rw [ha i, ha j] at hh
    exact Sum.inl_le_inl_iff.mp hh
  | inr y =>
    have hy (n : ℕ) : ∃ y', c n = Sum.inr y' := by
      have hn := c.monotone (Nat.zero_le n)
      change c 0 ≤ c n at hn
      rw [h] at hn
      cases he : c n with
      | inl x => exact (Sum.not_inr_le_inl (he ▸ hn)).elim
      | inr y' => exact ⟨y', rfl⟩
    choose b hb using hy
    refine Or.inr ⟨⟨b, fun i j hij => ?_⟩, hb⟩
    have hh := c.monotone hij
    change c i ≤ c j at hh
    rw [hb i, hb j] at hh
    exact Sum.inr_le_inr_iff.mp hh

private theorem existsLub (c : Chain (X ⊕ Y)) :
    ∃ z : X ⊕ Y, (∀ n, c n ≤ z) ∧ ∀ w, (∀ n, c n ≤ w) → z ≤ w := by
  rcases chainSide c with ⟨a, ha⟩ | ⟨b, hb⟩
  · refine ⟨Sum.inl (ωSup a), fun n => ha n ▸ Sum.inl_le_inl_iff.mpr (le_ωSup a n), ?_⟩
    intro w hw
    cases w with
    | inl x => exact Sum.inl_le_inl_iff.mpr (ωSup_le a x fun n => Sum.inl_le_inl_iff.mp (ha n ▸ hw n))
    | inr y => exact (Sum.not_inl_le_inr (ha 0 ▸ hw 0)).elim
  · refine ⟨Sum.inr (ωSup b), fun n => hb n ▸ Sum.inr_le_inr_iff.mpr (le_ωSup b n), ?_⟩
    intro w hw
    cases w with
    | inl x => exact (Sum.not_inr_le_inl (hb 0 ▸ hw 0)).elim
    | inr y => exact Sum.inr_le_inr_iff.mpr (ωSup_le b y fun n => Sum.inr_le_inr_iff.mp (hb n ▸ hw n))

instance sumCPO : OmegaCompletePartialOrder (X ⊕ Y) where
  ωSup c := (existsLub c).choose
  le_ωSup c := (existsLub c).choose_spec.1
  ωSup_le c := (existsLub c).choose_spec.2

private theorem supInl (c : Chain (X ⊕ Y)) (a : Chain X)
    (ha : ∀ n, c n = Sum.inl (a n)) : ωSup c = Sum.inl (ωSup a) := by
  apply le_antisymm
  · exact ωSup_le c _ (fun n => ha n ▸ Sum.inl_le_inl_iff.mpr (le_ωSup a n))
  · cases h : ωSup c with
    | inl x =>
      apply Sum.inl_le_inl_iff.mpr
      apply ωSup_le
      intro n
      have hh := le_ωSup c n
      rw [ha n, h] at hh
      exact Sum.inl_le_inl_iff.mp hh
    | inr y =>
      have hh := le_ωSup c 0
      rw [ha 0, h] at hh
      exact (Sum.not_inl_le_inr hh).elim

private theorem supInr (c : Chain (X ⊕ Y)) (b : Chain Y)
    (hb : ∀ n, c n = Sum.inr (b n)) : ωSup c = Sum.inr (ωSup b) := by
  apply le_antisymm
  · exact ωSup_le c _ (fun n => hb n ▸ Sum.inr_le_inr_iff.mpr (le_ωSup b n))
  · cases h : ωSup c with
    | inl x =>
      have hh := le_ωSup c 0
      rw [hb 0, h] at hh
      exact (Sum.not_inr_le_inl hh).elim
    | inr y =>
      apply Sum.inr_le_inr_iff.mpr
      apply ωSup_le
      intro n
      have hh := le_ωSup c n
      rw [hb n, h] at hh
      exact Sum.inr_le_inr_iff.mp hh

/-- Continuous case analysis, with no requirement that either summand have a bottom. -/
def caseContinuous (f : X →𝒄 Z) (g : Y →𝒄 Z) : (X ⊕ Y) →𝒄 Z where
  toFun := Sum.elim f g
  monotone' := by
    intro x y h
    cases h with
    | inl h => exact f.monotone h
    | inr h => exact g.monotone h
  map_ωSup' := by
    intro c
    rcases chainSide c with ⟨a, ha⟩ | ⟨b, hb⟩
    · change Sum.elim f g (ωSup c) = _
      rw [supInl c a ha]
      change f.toFun (ωSup a) = _
      rw [f.map_ωSup' a]
      congr 1
      ext n
      change f (a n) = Sum.elim f g (c n)
      rw [ha n]
      rfl
    · change Sum.elim f g (ωSup c) = _
      rw [supInr c b hb]
      change g.toFun (ωSup b) = _
      rw [g.map_ωSup' b]
      congr 1
      ext n
      change g (b n) = Sum.elim f g (c n)
      rw [hb n]
      rfl

private def constantContinuous (z : Z) : Y →𝒄 Z where
  toFun := fun _ => z
  monotone' := fun _ _ _ => le_rfl
  map_ωSup' := by
    intro c
    let d : Chain Z := ⟨fun _ => z, fun _ _ _ => le_rfl⟩
    change z = ωSup d
    exact le_antisymm (le_ωSup d 0) (ωSup_le d _ fun _ => le_rfl)

variable (oX : OmegaQBS X) (oY : OmegaQBS Y)

def left : (X ⊕ Y) →𝒄 WithBot X :=
  caseContinuous (pureHom oX).toHom (constantContinuous ⊥)

def right : (X ⊕ Y) →𝒄 WithBot Y :=
  caseContinuous (constantContinuous ⊥) (pureHom oY).toHom

/-- A real-indexed coproduct plot is measurable in the tag and admissible in
each branch, encoded by the two ordered partial projections. -/
def space : OmegaQBS (X ⊕ Y) where
  M := {a | (left (Y := Y) oX ∘ a) ∈ (liftOrdered oX).M ∧
    (right (X := X) oY ∘ a) ∈ (liftOrdered oY).M}
  reparam h hφ := ⟨(liftOrdered oX).reparam h.1 hφ, (liftOrdered oY).reparam h.2 hφ⟩
  const _ := ⟨(liftOrdered oX).const _, (liftOrdered oY).const _⟩
  glue hP h := ⟨(liftOrdered oX).glue hP (fun n => (h n).1),
    (liftOrdered oY).glue hP (fun n => (h n).2)⟩
  ωSup_closed c hm h := by
    constructor
    · have he (r : ℝ) := (left (Y := Y) oX).map_ωSup' (⟨fun n => c n r, hm r⟩ : Chain (X ⊕ Y))
      change (fun r => (left (Y := Y) oX).toFun (ωSup (⟨fun n => c n r, hm r⟩ : Chain (X ⊕ Y)))) ∈ _
      simp_rw [he]
      exact (liftOrdered oX).ωSup_closed _ _ (fun n => (h n).1)
    · have he (r : ℝ) := (right (X := X) oY).map_ωSup' (⟨fun n => c n r, hm r⟩ : Chain (X ⊕ Y))
      change (fun r => (right (X := X) oY).toFun (ωSup (⟨fun n => c n r, hm r⟩ : Chain (X ⊕ Y)))) ∈ _
      simp_rw [he]
      exact (liftOrdered oY).ωSup_closed _ _ (fun n => (h n).2)

def inl : OmegaQBSHom oX (space oX oY) where
  toHom := {
    toFun := Sum.inl
    monotone' := Sum.inl_mono
    map_ωSup' c := by
      symm
      apply supInl _ c
      intro n
      rfl }
  map_mem h := ⟨(pureHom oX).map_mem h, (liftOrdered oY).const ⊥⟩

def inr : OmegaQBSHom oY (space oX oY) where
  toHom := {
    toFun := Sum.inr
    monotone' := Sum.inr_mono
    map_ωSup' c := by
      symm
      apply supInr _ c
      intro n
      rfl }
  map_mem h := ⟨(liftOrdered oX).const ⊥, (pureHom oY).map_mem h⟩

/-- Elimination of the disjoint coproduct as a genuine ωQBS morphism. -/
def copair {oZ : OmegaQBS Z} (f : OmegaQBSHom oX oZ) (g : OmegaQBSHom oY oZ) :
    OmegaQBSHom (space oX oY) oZ where
  toHom := caseContinuous f.toHom g.toHom
  map_mem {a} ha := by
    classical
    have hl : (left (Y := Y) oX ∘ a) ∈ (liftQBS oX.toQBS).M := ha.1
    have hr : (right (X := X) oY ∘ a) ∈ (liftQBS oY.toQBS).M := ha.2
    let D : Set ℝ := {r | left (Y := Y) oX (a r) ≠ ⊥}
    have hD : MeasurableSet D := hl.1
    let z := Sum.elim f.toHom g.toHom (a 0)
    have hexL : ∃ b ∈ oZ.M, ∀ r x, a r = Sum.inl x → b r = f.toHom x := by
      by_cases hx : Nonempty X
      · obtain ⟨b, hb, he⟩ := hl.2 hx
        refine ⟨fun r => f.toHom (b r), f.map_mem hb, ?_⟩
        intro r x h
        have hh : (left (Y := Y) oX ∘ a) r = (x : WithBot X) := by
          change left (Y := Y) oX (a r) = _
          rw [h]
          rfl
        have hne : (left (Y := Y) oX ∘ a) r ≠ ⊥ := hh ▸ WithBot.coe_ne_bot
        exact congrArg f.toHom (WithBot.coe_injective (hh.symm.trans (he r hne))).symm
      · exact ⟨fun _ => z, oZ.const z, fun _ x _ => (hx ⟨x⟩).elim⟩
    have hexR : ∃ b ∈ oZ.M, ∀ r y, a r = Sum.inr y → b r = g.toHom y := by
      by_cases hy : Nonempty Y
      · obtain ⟨b, hb, he⟩ := hr.2 hy
        refine ⟨fun r => g.toHom (b r), g.map_mem hb, ?_⟩
        intro r y h
        have hh : (right (X := X) oY ∘ a) r = (y : WithBot Y) := by
          change right (X := X) oY (a r) = _
          rw [h]
          rfl
        have hne : (right (X := X) oY ∘ a) r ≠ ⊥ := hh ▸ WithBot.coe_ne_bot
        exact congrArg g.toHom (WithBot.coe_injective (hh.symm.trans (he r hne))).symm
      · exact ⟨fun _ => z, oZ.const z, fun _ y _ => (hy ⟨y⟩).elim⟩
    obtain ⟨l, hl', hel⟩ := hexL
    obtain ⟨r, hr', her⟩ := hexR
    let P : ℝ → ℕ := fun t => if t ∈ D then 0 else 1
    let b : ℕ → ℝ → Z := fun n => if n = 0 then l else r
    have hb (n : ℕ) : b n ∈ oZ.M := by
      by_cases hn : n = 0 <;> simp [b, hn, hl', hr']
    have hP : Measurable P := Measurable.ite hD measurable_const measurable_const
    have he : (caseContinuous f.toHom g.toHom ∘ a) = fun t => b (P t) t := by
      funext t
      change Sum.elim f.toHom g.toHom (a t) = b (P t) t
      cases ht : a t with
      | inl x =>
        have hh : t ∈ D := by
          change left (Y := Y) oX (a t) ≠ ⊥
          rw [ht]
          exact WithBot.coe_ne_bot
        simpa [b, P, hh] using (hel t x ht).symm
      | inr y =>
        have hh : t ∉ D := by
          change ¬ left (Y := Y) oX (a t) ≠ ⊥
          rw [ht]
          exact not_not_intro rfl
        simpa [b, P, hh] using (her t y ht).symm
    rw [he]
    exact oZ.glue hP hb

@[simp] theorem copair_inl {oZ : OmegaQBS Z} (f : OmegaQBSHom oX oZ) (g : OmegaQBSHom oY oZ)
    (x : X) : (copair oX oY f g).toHom (.inl x) = f.toHom x := rfl

@[simp] theorem copair_inr {oZ : OmegaQBS Z} (f : OmegaQBSHom oX oZ) (g : OmegaQBSHom oY oZ)
    (y : Y) : (copair oX oY f g).toHom (.inr y) = g.toHom y := rfl

theorem copair_unique {oZ : OmegaQBS Z} (f : OmegaQBSHom oX oZ) (g : OmegaQBSHom oY oZ)
    (h : OmegaQBSHom (space oX oY) oZ)
    (hl : h.comp (inl oX oY) = f) (hr : h.comp (inr oX oY) = g) :
    h = copair oX oY f g := by
  apply OmegaQBSHom.ext
  rintro (x | y)
  · exact congrArg (fun k : OmegaQBSHom oX oZ => k.toHom x) hl
  · exact congrArg (fun k : OmegaQBSHom oY oZ => k.toHom y) hr

end OmegaCoproduct
end CGB.GenerativeCausalDomain
