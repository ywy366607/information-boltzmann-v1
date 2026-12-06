import CGBAxioms.GenerativeCausalDomain.V5_PartialEP
import CGBAxioms.GenerativeCausalDomain.V4_StatisticalBind

/-! The mixed-variance arm [X, T X] acts on partial EP pairs. A failed input
projection is sent to zero statistical mass, not to an extra sum constructor. -/
noncomputable section
open OmegaCompletePartialOrder
open scoped ENNReal
namespace CGB.GenerativeCausalDomain
namespace PartialSemanticEP
open OrderedPartiality RandomizedExpectation GeneratedOmegaQBS
local instance : OmegaCompletePartialOrder ℝ≥0∞ := scalarCPO
local instance (X : Type*) [OmegaCompletePartialOrder X] :
    OmegaCompletePartialOrder (WithBot X) := orderedWithBotCPO X
local instance {A : Type*} [OmegaCompletePartialOrder A] (s : Set (ℝ → A)) :
    OmegaCompletePartialOrder (Carrier s) := carrierCPO s

variable {X Y : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
  {oX : OmegaQBS X} {oY : OmegaQBS Y}

/-- Pushforward and zero-on-failure pushback on the statistical carrier. -/
def statisticalEP (E : PartialSemanticEP oX oY) :
    OmegaSemanticEP (statisticalSpace oX) (statisticalSpace oY) where
  e := statisticalMap E.e
  p := statisticalPartialMap E.p
  retract a := by
    let u := (pureHom oY).comp E.e
    have h : (bindHom E.p).comp u = pureHom oX := by
      apply OmegaQBSHom.ext
      exact E.retract
    have hh := statisticalPartialMap_comp u E.p
    rw [h, statisticalPartialMap_total E.e] at hh
    have hu : statisticalPartialMap (pureHom oX) = OmegaQBSHom.id (statisticalSpace oX) := by
      have he : (pureHom oX).comp (OmegaQBSHom.id oX) = pureHom oX := by
        apply OmegaQBSHom.ext
        intro x
        rfl
      rw [← he, statisticalPartialMap_total, statisticalMap_id]
    rw [hu] at hh
    exact congrArg (fun f : OmegaQBSHom (statisticalSpace oX) (statisticalSpace oX) =>
      f.toHom a) hh.symm
  deflate a := by
    let u := (pureHom oY).comp E.e
    have h : (bindHom u).comp E.p ≤ pureHom oY := E.deflate
    have hh := statisticalPartialMap_mono h
    rw [statisticalPartialMap_comp, statisticalPartialMap_total E.e] at hh
    have hu : statisticalPartialMap (pureHom oY) = OmegaQBSHom.id (statisticalSpace oY) := by
      have he : (pureHom oY).comp (OmegaQBSHom.id oY) = pureHom oY := by
        apply OmegaQBSHom.ext
        intro x
        rfl
      rw [← he, statisticalPartialMap_total, statisticalMap_id]
    rw [hu] at hh
    exact hh a

/-- Collapse an auxiliary outer lift to the existing bottom of its codomain. -/
def collapse {A : Type*} [OmegaCompletePartialOrder A] (oA : OmegaQBS A)
    (z : A) (hz : ∀ a, z ≤ a) : OmegaQBSHom (liftOrdered oA) oA := by
  let f : WithBot A → A := WithBot.recBotCoe z (fun a => a)
  have hf : Monotone f := by
    intro a b h
    cases a with
    | bot => exact hz _
    | coe a => cases b with
      | bot => exact (WithBot.coe_ne_bot (WithBot.le_bot_iff.mp h)).elim
      | coe b => exact WithBot.coe_le_coe.mp h
  let F : WithBot A →o A := ⟨f, hf⟩
  have adj (a : WithBot A) (b : A) : f a ≤ b ↔ a ≤ (b : WithBot A) := by
    cases a with
    | bot => simp [f, hz]
    | coe a => simp [f]
  refine ⟨⟨F, ?_⟩, ?_⟩
  · intro c
    change f (ωSup c) = ωSup (c.map F)
    apply le_antisymm
    · apply (adj _ _).2
      apply ωSup_le
      intro n
      exact (adj _ _).1 (le_ωSup (c.map F) n)
    · apply ωSup_le
      intro n
      apply (adj _ _).2
      exact (le_ωSup c n).trans ((adj _ _).1 le_rfl)
  · intro a ha
    change MeasurableSet {r : ℝ | a r ≠ ⊥} ∧
      (Nonempty A → ∃ b ∈ oA.M, ∀ r : ℝ, a r ≠ ⊥ → a r = (b r : WithBot A)) at ha
    obtain ⟨b, hb, he⟩ := ha.2 ⟨z⟩
    have heq : (fun r => f (a r)) = splice {r | a r ≠ ⊥} b (fun _ => z) := by
      funext r
      by_cases hr : a r = ⊥
      · simp [f, splice, hr]
      · simp [f, splice, hr, he r hr]
    change (fun r => f (a r)) ∈ oA.M
    rw [heq]
    exact qbs_splice oA.toQBS _ ha.1 hb (oA.const z)

/-- Right Kan-like extension along a partial input: outside the domain use
only the least element, so no information is introduced by failure. -/
def prePartial {A : Type*} [OmegaCompletePartialOrder A] (oA : OmegaQBS A)
    (z : A) (hz : ∀ a, z ≤ a) (p : OmegaQBSHom oY (liftOrdered oX)) :
    OmegaQBSHom (OmegaQBS.exp oX oA) (OmegaQBS.exp oY oA) := by
  let f : OmegaQBSHom oX oA → OmegaQBSHom oY oA :=
    fun h => (collapse oA z hz).comp ((mapHom h).comp p)
  have heval (h : OmegaQBSHom oX oA) (y : Y) :
      (f h).toHom y = WithBot.recBotCoe (C := fun _ => A) z (fun x => h.toHom x) (p.toHom y) := by
    change WithBot.recBotCoe (C := fun _ => A) z (fun a => a) ((mapHom h).toHom (p.toHom y)) = _
    cases p.toHom y <;> rfl
  have hf : Monotone f := by
    intro h g hle y
    change (f h).toHom y ≤ (f g).toHom y
    rw [heval, heval]
    change WithBot.recBotCoe (C := fun _ => A) z (fun x => h.toHom x) (p.toHom y) ≤
      WithBot.recBotCoe (C := fun _ => A) z (fun x => g.toHom x) (p.toHom y)
    cases p.toHom y with
    | bot => exact le_rfl
    | coe x => exact hle x
  let F : OmegaQBSHom oX oA →o OmegaQBSHom oY oA := ⟨f, hf⟩
  refine ⟨⟨F, ?_⟩, ?_⟩
  · intro c
    apply OmegaQBSHom.ext
    intro y
    change (f (ωSup c)).toHom y = (ωSup (c.map F)).toHom y
    let d : Chain A := ⟨fun n => (f (c n)).toHom y, fun i j h => hf (c.monotone h) y⟩
    change (f (ωSup c)).toHom y = ωSup d
    cases he : p.toHom y with
    | bot =>
      have hb (h : OmegaQBSHom oX oA) : (f h).toHom y = z := by
        rw [heval]
        rw [he]
        rfl
      rw [hb]
      apply le_antisymm
      · rw [← hb (c 0)]
        exact le_ωSup d 0
      · apply ωSup_le
        intro n
        exact (hb (c n)).le
    | coe x =>
      have hc (h : OmegaQBSHom oX oA) : (f h).toHom y = h.toHom x := by
        rw [heval]
        rw [he]
        rfl
      rw [hc]
      let ch : Chain A := ⟨fun n => (c n).toHom x, fun i j h => c.monotone h x⟩
      change ωSup ch = ωSup d
      apply congrArg (fun c' : Chain A => ωSup c')
      ext n
      exact (hc (c n)).symm
  · intro b hb φ a hφ ha
    let t : ℝ → WithBot X := fun r => p.toHom (a r)
    have ht : t ∈ (liftQBS oX.toQBS).M := p.map_mem ha
    have hs : ∃ l ∈ oA.M, ∀ (r : ℝ) (x : X), t r = (x : WithBot X) → l r = (b (φ r)).toHom x := by
      by_cases hx : Nonempty X
      · obtain ⟨u, hu, he⟩ := ht.2 hx
        refine ⟨fun r => (b (φ r)).toHom (u r), hb φ u hφ hu, ?_⟩
        intro r x hx'
        have hn : t r ≠ ⊥ := hx' ▸ WithBot.coe_ne_bot
        exact congrArg (b (φ r)).toHom (WithBot.coe_injective (hx'.symm.trans (he r hn))).symm
      · exact ⟨fun _ => z, oA.const z, fun _ x _ => (hx ⟨x⟩).elim⟩
    obtain ⟨l, hl, he⟩ := hs
    change (fun r => (f (b (φ r))).toHom (a r)) ∈ oA.M
    have heq : (fun r => (f (b (φ r))).toHom (a r)) =
        splice {r | t r ≠ ⊥} l (fun _ => z) := by
      funext r
      rw [heval]
      change WithBot.recBotCoe (C := fun _ => A) z (fun x => (b (φ r)).toHom x) (t r) = splice {r | t r ≠ ⊥} l (fun _ => z) r
      cases h : t r with
      | bot => simp [splice, h]
      | coe x => simpa [splice, h] using (he r x h).symm
    rw [heq]
    exact qbs_splice oA.toQBS _ ht.1 hl (oA.const z)

theorem prePartial_eval {A : Type*} [OmegaCompletePartialOrder A] (oA : OmegaQBS A)
    (z : A) (hz : ∀ a, z ≤ a) (p : OmegaQBSHom oY (liftOrdered oX))
    (h : OmegaQBSHom oX oA) (y : Y) :
    ((prePartial oA z hz p).toHom h).toHom y =
      WithBot.recBotCoe (C := fun _ => A) z (fun x => h.toHom x) (p.toHom y) := by
  change WithBot.recBotCoe (C := fun _ => A) z (fun a => a) ((mapHom h).toHom (p.toHom y)) = _
  cases p.toHom y <;> rfl

/-- Input projection acts contravariantly, statistical output covariantly.
The resulting function-space embedding/projection pair is total. -/
def statisticalExponential (E : PartialSemanticEP oX oY) :
    OmegaSemanticEP (OmegaQBS.exp oX (statisticalSpace oX))
      (OmegaQBS.exp oY (statisticalSpace oY)) where
  e := (OmegaSemanticEP.sandwich (OmegaQBSHom.id oY) E.statisticalEP.e).comp
    (prePartial (statisticalSpace oX) (statisticalZero oX) (statisticalZero_le oX) E.p)
  p := OmegaSemanticEP.sandwich E.e E.statisticalEP.p
  retract h := by
    apply OmegaQBSHom.ext
    intro x
    change E.statisticalEP.p.toHom (E.statisticalEP.e.toHom
      (((prePartial (statisticalSpace oX) (statisticalZero oX) (statisticalZero_le oX) E.p).toHom h).toHom (E.e.toHom x))) = _
    rw [prePartial_eval, E.retract]
    exact E.statisticalEP.retract (h.toHom x)
  deflate g := by
    intro y
    change E.statisticalEP.e.toHom
      (((prePartial (statisticalSpace oX) (statisticalZero oX) (statisticalZero_le oX) E.p).toHom
        ((OmegaSemanticEP.sandwich E.e E.statisticalEP.p).toHom g)).toHom y) ≤ g.toHom y
    rw [prePartial_eval]
    generalize he : E.p.toHom y = a
    cases a with
    | bot =>
      change (statisticalMap E.e).toHom (statisticalZero oX) ≤ g.toHom y
      rw [statisticalMap_as_extend, statisticalExtend_zero]
      exact statisticalZero_le _ _
    | coe x =>
      have hx := E.deflate y
      rw [he, mapHom_coe] at hx
      exact le_trans (E.statisticalEP.deflate _) (g.toHom.monotone (WithBot.coe_le_coe.mp hx))

end PartialSemanticEP
end CGB.GenerativeCausalDomain
