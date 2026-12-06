import CGBAxioms.GenerativeCausalDomain.V1C_OmegaQBSAndCertifiedExec
import Mathlib.Order.WithBot

/-!
# Order-preserving partiality and normalized finite probability

Independent source candidate, based on fabf8fb. This is deliberately not named
V1D (reserved for the parallel change-algebra work). The new lifting preserves the
order of *defined* values; the old `Part X` lifting is flat. The code below gives
an explicit nonflat ωCPO lifting, QBS lifting, their fusion, and the finite
normalized probability Kleisli operations. The full higher-order s-finite
powerdomain and recursive-type solution are not claimed as machine-checked here.
-/
noncomputable section
open scoped BigOperators
namespace CGB.GenerativeCausalDomain
open OmegaCompletePartialOrder

namespace OrderedPartiality

private theorem tail_nonbot {X : Type*} [OmegaCompletePartialOrder X]
    (c : Chain (WithBot X)) (m : Nat) (hm : c m ≠ ⊥) (n : Nat) :
    c (m + n) ≠ ⊥ := by
  intro hz
  apply hm
  have hle : c m ≤ c (m + n) := c.monotone (by omega)
  rw [hz] at hle
  exact WithBot.le_bot_iff.mp hle

/-- Once a lifted chain is defined, its remaining values form a chain in X. -/
private def tail {X : Type*} [OmegaCompletePartialOrder X]
    (c : Chain (WithBot X)) (m : Nat) (hm : c m ≠ ⊥) : Chain X :=
  ⟨fun n => (c (m + n)).unbot (tail_nonbot c m hm n), by
    intro i j hij
    apply (WithBot.unbot_le_unbot_iff (tail_nonbot c m hm i)
      (tail_nonbot c m hm j)).2
    exact c.monotone (by omega)⟩

/-- Suprema do not flatten the order of X. If a chain becomes defined, take
its cofinal defined tail's ω-supremum in X; otherwise return bottom. -/
def orderedSup {X : Type*} [OmegaCompletePartialOrder X]
    (c : Chain (WithBot X)) : WithBot X := by
  classical
  exact if h : ∃ m, c m ≠ ⊥ then
    ↑(ωSup (tail c (Classical.choose h) (Classical.choose_spec h))) else ⊥

/-- The proposed supremum is defined iff some chain member is defined. -/
theorem orderedSup_ne_bot_iff {X : Type*} [OmegaCompletePartialOrder X]
    (c : Chain (WithBot X)) : orderedSup c ≠ ⊥ ↔ ∃ n, c n ≠ ⊥ := by
  classical
  by_cases h : ∃ n, c n ≠ ⊥ <;> simp [orderedSup, h]

/-- Explicit ωCPO construction on WithBot X, using the original order on X. -/
@[reducible] def orderedWithBotCPO (X : Type*) [OmegaCompletePartialOrder X] :
    OmegaCompletePartialOrder (WithBot X) where
  ωSup := orderedSup
  le_ωSup c n := by
    classical
    unfold orderedSup
    split_ifs with h
    · let m := Classical.choose h
      have hm : c m ≠ ⊥ := Classical.choose_spec h
      refine le_trans (c.monotone (show n ≤ m + n by omega)) ?_
      change c (m + n) ≤ ((ωSup (tail c m hm) : X) : WithBot X)
      rw [← WithBot.coe_unbot (c (m + n)) (tail_nonbot c m hm n)]
      apply WithBot.coe_le_coe.2
      exact le_ωSup (tail c m hm) n
    · have hn : c n = ⊥ := by
        by_contra hn
        exact h ⟨n, hn⟩
      simpa only [hn] using (bot_le : (⊥ : WithBot X) ≤ ⊥)
  ωSup_le c z hz := by
    classical
    unfold orderedSup
    split_ifs with h
    · let m := Classical.choose h
      have hm : c m ≠ ⊥ := Classical.choose_spec h
      have hzb : z ≠ ⊥ := by
        intro he
        apply hm
        apply WithBot.le_bot_iff.mp
        simpa [he] using hz m
      rw [← WithBot.coe_unbot z hzb]
      apply WithBot.coe_le_coe.2
      apply ωSup_le
      intro n
      exact (WithBot.unbot_le_unbot_iff (tail_nonbot c m hm n) hzb).2 (hz (m + n))
    · exact bot_le

-- Keep this instance local; do not override a future upstream Mathlib instance.
local instance orderedWithBotInstance (X : Type*) [OmegaCompletePartialOrder X] :
    OmegaCompletePartialOrder (WithBot X) := orderedWithBotCPO X

/-- QBS lifting: the halting domain is measurable, and defined values admit
an admissible total extension. The Nonempty guard handles X = ∅. -/
def liftQBS {X : Type*} (qX : QBS X) : QBS (WithBot X) where
  M := {α : ℝ → WithBot X |
    MeasurableSet {r | α r ≠ ⊥} ∧
      (Nonempty X → ∃ β ∈ qX.M, ∀ r, α r ≠ ⊥ → α r = (β r : WithBot X))}
  reparam {α φ} hα hφ := by
    refine ⟨?_, ?_⟩
    · change MeasurableSet (φ ⁻¹' {r | α r ≠ ⊥})
      exact hα.1.preimage hφ
    · intro hne
      obtain ⟨β, hβ, heq⟩ := hα.2 hne
      exact ⟨β ∘ φ, qX.reparam hβ hφ, fun r hr => heq (φ r) hr⟩
  const x := by
    refine ⟨?_, ?_⟩
    · by_cases hx : x = ⊥ <;> simp [hx]
    · intro hne
      by_cases hx : x = ⊥
      · exact ⟨fun _ => hne.some, qX.const _, fun _ hr => (hr hx).elim⟩
      · exact ⟨fun _ => x.unbot hx, qX.const _, fun _ _ => (WithBot.coe_unbot x hx).symm⟩
  glue {P α} hP hα := by
    refine ⟨?_, ?_⟩
    · have heq : {r | α (P r) r ≠ ⊥} =
          ⋃ n : Nat, (P ⁻¹' {n}) ∩ {r | α n r ≠ ⊥} := by
        ext r
        simp only [Set.mem_setOf_eq, Set.mem_iUnion, Set.mem_inter_iff,
          Set.mem_preimage, Set.mem_singleton_iff]
        exact ⟨fun h => ⟨P r, rfl, h⟩, fun ⟨n, hn, hd⟩ => hn ▸ hd⟩
      rw [heq]
      exact MeasurableSet.iUnion (fun n => (hP (measurableSet_singleton n)).inter (hα n).1)
    · intro hne
      choose β hβ heq using (fun n => (hα n).2 hne)
      exact ⟨fun r => β (P r) r, qX.glue hP hβ, fun r hr => heq (P r) r hr⟩

private def firstDefined (D : Nat → Set ℝ) (r : ℝ) : Nat := by
  classical
  exact if h : ∃ n, r ∈ D n then Nat.find h else 0

private theorem measurable_firstDefined {D : Nat → Set ℝ}
    (hD : ∀ n, MeasurableSet (D n)) : Measurable (firstDefined D) := by
  classical
  refine measurable_to_countable' (fun k => ?_)
  rcases Nat.eq_zero_or_pos k with rfl | hk
  · have hp : firstDefined D ⁻¹' {0} = D 0 ∪ ⋂ m : Nat, (D m)ᶜ := by
      ext r
      simp only [Set.mem_preimage, Set.mem_singleton_iff, Set.mem_union,
        Set.mem_iInter, Set.mem_compl_iff, firstDefined]
      constructor
      · intro h
        by_cases hex : ∃ n, r ∈ D n
        · rw [dif_pos hex] at h
          exact Or.inl (h ▸ Nat.find_spec hex)
        · exact Or.inr (fun m hm => hex ⟨m, hm⟩)
      · rintro (h0 | hnone)
        · have hex : ∃ n, r ∈ D n := ⟨0, h0⟩
          rw [dif_pos hex]
          exact Nat.le_zero.mp (Nat.find_min' hex h0)
        · have hnex : ¬ ∃ n, r ∈ D n := fun ⟨m, hm⟩ => hnone m hm
          rw [dif_neg hnex]
    rw [hp]
    exact (hD 0).union (MeasurableSet.iInter fun m => (hD m).compl)
  · have hp : firstDefined D ⁻¹' {k} = D k ∩ ⋂ m ∈ Finset.range k, (D m)ᶜ := by
      ext r
      simp only [Set.mem_preimage, Set.mem_singleton_iff, Set.mem_inter_iff,
        Set.mem_iInter, Set.mem_compl_iff, Finset.mem_range, firstDefined]
      constructor
      · intro h
        by_cases hex : ∃ n, r ∈ D n
        · rw [dif_pos hex] at h
          refine ⟨h ▸ Nat.find_spec hex, fun m hm hd => ?_⟩
          have hle := Nat.find_min' hex hd
          omega
        · rw [dif_neg hex] at h
          omega
      · rintro ⟨hd, hmin⟩
        have hex : ∃ n, r ∈ D n := ⟨k, hd⟩
        rw [dif_pos hex]
        exact (Nat.find_eq_iff hex).mpr ⟨hd, fun m hm => hmin m hm⟩
    rw [hp]
    exact (hD k).inter (MeasurableSet.biInter (Finset.countable_toSet _) (fun m _ => (hD m).compl))

/-- Nonflat fusion of partiality with ωQBS. At each random seed pad the
undefined prefix by the first defined value; take the pointwise ω-supremum of
these admissible padded witnesses. This preserves the order of defined values. -/
def liftOrdered {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :
    OmegaQBS (WithBot X) where
  toQBS := liftQBS oX.toQBS
  ωSup_closed c hmono hc := by
    classical
    let D : Nat → Set ℝ := fun n => {r | c n r ≠ ⊥}
    have hD : ∀ n, MeasurableSet (D n) := fun n => (hc n).1
    have hdom : {r | ωSup (⟨fun n => c n r, hmono r⟩ : Chain (WithBot X)) ≠ ⊥} =
        ⋃ n : Nat, D n := by
      ext r
      simp only [Set.mem_setOf_eq, Set.mem_iUnion, D]
      exact orderedSup_ne_bot_iff _
    refine ⟨?_, ?_⟩
    · change MeasurableSet {r | ωSup (⟨fun n => c n r, hmono r⟩ : Chain (WithBot X)) ≠ ⊥}
      rw [hdom]
      exact MeasurableSet.iUnion hD
    · intro hne
      choose β hβ heq using (fun n => (hc n).2 hne)
      let k : Nat → ℝ → Nat := fun n r => if r ∈ D n then n else firstDefined D r
      have hk : ∀ n, Measurable (k n) := by
        intro n
        refine measurable_to_countable' (fun j => ?_)
        have hp : k n ⁻¹' {j} =
            (if n = j then D n else ∅) ∪ ((D n)ᶜ ∩ (firstDefined D ⁻¹' {j})) := by
          ext r
          by_cases hnj : n = j
          · subst j
            by_cases hr : r ∈ D n <;> simp [k, hr]
          · by_cases hr : r ∈ D n <;> simp [k, hr, hnj]
        rw [hp]
        refine MeasurableSet.union ?_ ((hD n).compl.inter
          ((measurable_firstDefined hD) (measurableSet_singleton j)))
        split_ifs <;> simp [hD]
      have hDm : ∀ r i j, i ≤ j → r ∈ D i → r ∈ D j := by
        intro r i j hij hi
        intro hz
        apply hi
        apply WithBot.le_bot_iff.mp
        have hh : c i r ≤ c j r := hmono r hij
        rw [show c j r = ⊥ from hz] at hh
        exact hh
      have hkd : ∀ r, (∃ n, r ∈ D n) → ∀ n, r ∈ D (k n r) := by
        intro r hex n
        by_cases hn : r ∈ D n
        · simpa [k, hn] using hn
        · have hf : r ∈ D (firstDefined D r) := by
            unfold firstDefined
            rw [dif_pos hex]
            exact @Nat.find_spec (fun n => r ∈ D n) (fun n => Classical.propDecidable (r ∈ D n)) hex
          simpa only [k, if_neg hn] using hf
      have hkm : ∀ r, Monotone (fun n => k n r) := by
        intro r i j hij
        by_cases hi : r ∈ D i
        · have hj := hDm r i j hij hi
          simpa [k, hi, hj] using hij
        · by_cases hj : r ∈ D j
          · have hex : ∃ n, r ∈ D n := ⟨j, hj⟩
            simpa [k, hi, hj, firstDefined, hex] using Nat.find_min' hex hj
          · simp [k, hi, hj]
      let a : Nat → ℝ → X := fun n r => β (k n r) r
      have ham : ∀ r, Monotone (fun n => a n r) := by
        intro r i j hij
        by_cases hex : ∃ n, r ∈ D n
        · have hl := hmono r (hkm r hij)
          have h₁ := heq (k i r) r (hkd r hex i)
          have h₂ := heq (k j r) r (hkd r hex j)
          exact WithBot.coe_le_coe.mp (h₁ ▸ h₂ ▸ hl)
        · have hi : r ∉ D i := fun h => hex ⟨i, h⟩
          have hj : r ∉ D j := fun h => hex ⟨j, h⟩
          simp [a, k, hi, hj]
      have ha : ∀ n, a n ∈ oX.M := fun n => oX.glue (hk n) hβ
      refine ⟨fun r => ωSup ⟨fun n => a n r, ham r⟩,
        oX.ωSup_closed a ham ha, ?_⟩
      intro r hr
      let ch : Chain (WithBot X) := ⟨fun n => c n r, hmono r⟩
      let ach : Chain X := ⟨fun n => a n r, ham r⟩
      have hex : ∃ n, r ∈ D n := (orderedSup_ne_bot_iff ch).mp hr
      change ωSup ch = ((ωSup ach : X) : WithBot X)
      apply le_antisymm
      · apply ωSup_le
        intro n
        by_cases hn : r ∈ D n
        · change c n r ≤ ((ωSup ach : X) : WithBot X)
          rw [heq n r hn]
          apply WithBot.coe_le_coe.2
          have hb : a n r ≤ ωSup ach := le_ωSup ach n
          simpa only [a, k, ite_eq_left hn] using hb
        · have hz : c n r = ⊥ := by
            by_contra hz
            exact hn hz
          change c n r ≤ ((ωSup ach : X) : WithBot X)
          rw [hz]
          exact bot_le
      · have hs : ωSup ch ≠ ⊥ := hr
        rw [← WithBot.coe_unbot (ωSup ch) hs]
        apply WithBot.coe_le_coe.2
        apply ωSup_le
        intro n
        have hl := le_ωSup ch (k n r)
        change c (k n r) r ≤ ωSup ch at hl
        rw [heq (k n r) r (hkd r hex n)] at hl
        exact (WithBot.le_unbot_iff hs).2 hl

/-- Return and bind use the genuine ordered lifted carrier, not a flat Part.
These carrier laws are independent of a chosen representation of partial maps. -/
def pureLift {X : Type*} (x : X) : WithBot X := x

def bindLift {X Y : Type*} (p : WithBot X) (f : X → WithBot Y) : WithBot Y :=
  WithBot.recBotCoe ⊥ f p

@[simp] theorem bindLift_pure {X Y : Type*} (x : X) (f : X → WithBot Y) :
    bindLift (pureLift x) f = f x := rfl

@[simp] theorem bindLift_bot {X Y : Type*} (f : X → WithBot Y) :
    bindLift (⊥ : WithBot X) f = ⊥ := rfl

@[simp] theorem bindLift_right_id {X : Type*} (p : WithBot X) :
    bindLift p pureLift = p := by cases p <;> rfl

theorem bindLift_assoc {X Y Z : Type*} (p : WithBot X) (f : X → WithBot Y)
    (g : Y → WithBot Z) : bindLift (bindLift p f) g = bindLift p (fun x => bindLift (f x) g) := by
  cases p <;> rfl

/-- QBS closure of return (the defined domain is the entire seed space). -/
theorem pureLift_random {X : Type*} (qX : QBS X) {β : ℝ → X} (hβ : β ∈ qX.M) :
    (fun r => pureLift (β r)) ∈ (liftQBS qX).M := by
  refine ⟨?_, fun _ => ⟨β, hβ, fun _ _ => rfl⟩⟩
  simp [pureLift]

/-- QBS closure of Kleisli extension: defined domains intersect and the
output witness is inherited from applying the second process to the first witness. -/
theorem bindLift_random {X Y : Type*} (qX : QBS X) (qY : QBS Y)
    (f : QBSHom qX (liftQBS qY)) {α : ℝ → WithBot X} (hα : α ∈ (liftQBS qX).M) :
    (fun r => bindLift (α r) f.toFun) ∈ (liftQBS qY).M := by
  classical
  by_cases hne : Nonempty X
  · obtain ⟨β, hβ, heq⟩ := hα.2 hne
    have hf := f.map_mem hβ
    have hval : ∀ r, bindLift (α r) f.toFun =
        if α r ≠ ⊥ then f.toFun (β r) else ⊥ := by
      intro r
      by_cases hr : α r ≠ ⊥
      · rw [if_pos hr, heq r hr]
        rfl
      · have hb : α r = ⊥ := by by_contra h; exact hr h
        rw [if_neg hr, hb, bindLift_bot]
    have hd : {r | bindLift (α r) f.toFun ≠ ⊥} =
        {r | α r ≠ ⊥} ∩ {r | (f.toFun ∘ β) r ≠ ⊥} := by
      ext r
      by_cases hr : α r ≠ ⊥ <;> simp [hval, hr, Function.comp_def]
    refine ⟨?_, ?_⟩
    · rw [hd]
      exact hα.1.inter hf.1
    · intro hy
      obtain ⟨γ, hγ, hg⟩ := hf.2 hy
      refine ⟨γ, hγ, ?_⟩
      intro r hr
      have hr' : r ∈ {r | bindLift (α r) f.toFun ≠ ⊥} := hr
      rw [hd] at hr'
      change bindLift (α r) f.toFun = ↑(γ r)
      rw [hval r, if_pos (show α r ≠ ⊥ from hr'.1)]
      exact hg r hr'.2
  · have hz : ∀ r, α r = ⊥ := by
      intro r
      by_contra hr
      obtain ⟨x, _⟩ := WithBot.ne_bot_iff_exists.mp hr
      exact hne ⟨x⟩
    have he : (fun r => bindLift (α r) f.toFun) = fun _ => (⊥ : WithBot Y) := by
      funext r
      simp [hz]
    rw [he]
    exact (liftQBS qY).const ⊥

/-- Kleisli extension is monotone in the lifted input for a monotone f. -/
def bindOrderHom {X Y : Type*} [PartialOrder X] [PartialOrder Y]
    (f : X →o WithBot Y) : WithBot X →o WithBot Y where
  toFun p := bindLift p f
  monotone' p q hpq := by
    by_cases hp : p = ⊥
    · simp [hp]
    · have hq : q ≠ ⊥ := by
        intro he
        apply hp
        apply WithBot.le_bot_iff.mp
        simpa [he] using hpq
      have h := (WithBot.unbot_le_unbot_iff hp hq).2 hpq
      rw [← WithBot.coe_unbot p hp, ← WithBot.coe_unbot q hq]
      exact f.monotone h

/-- Full ωQBS unit. Its ω-continuity follows from preservation of the supremum
of a fully defined chain (no information is discarded by lifting). -/
def pureHom {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :
    OmegaQBSHom oX (liftOrdered oX) where
  toHom := {
    toFun := pureLift
    monotone' := WithBot.coe_mono
    map_ωSup' c := by
      let e : X →o WithBot X := ⟨pureLift, WithBot.coe_mono⟩
      let d := c.map e
      change ((ωSup c : X) : WithBot X) = ωSup d
      apply le_antisymm
      · have hs : ωSup d ≠ ⊥ := by
          intro hz
          have hle := le_ωSup d 0
          rw [hz] at hle
          exact (WithBot.coe_ne_bot : (↑(c 0) : WithBot X) ≠ ⊥)
            (WithBot.le_bot_iff.mp hle)
        apply (WithBot.le_unbot_iff hs).1
        apply ωSup_le
        intro n
        apply (WithBot.le_unbot_iff hs).2
        exact le_ωSup d n
      · apply ωSup_le
        intro n
        exact WithBot.coe_le_coe.2 (le_ωSup c n) }
  map_mem h := pureLift_random oX.toQBS h

/-- ω-continuity of Kleisli extension: a nonempty lifted chain has a cofinal
fully defined tail; continuity of f on that tail proves preservation of ωSup. -/
def bindHom {X Y : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    {oX : OmegaQBS X} {oY : OmegaQBS Y}
    (f : OmegaQBSHom oX (liftOrdered oY)) :
    OmegaQBSHom (liftOrdered oX) (liftOrdered oY) where
  toHom := {
    toFun p := bindLift p f.toHom
    monotone' := (bindOrderHom f.toHom.toOrderHom).monotone
    map_ωSup' c := by
      classical
      let e := bindOrderHom f.toHom.toOrderHom
      change e (ωSup c) = ωSup (c.map e)
      by_cases h : ∃ m, c m ≠ ⊥
      · let m := Classical.choose h
        have hm : c m ≠ ⊥ := Classical.choose_spec h
        let t := tail c m hm
        have hs : ωSup c = ((ωSup t : X) : WithBot X) := by
          change orderedSup c = _
          unfold orderedSup
          split
          · rfl
          · rename_i hneg
            exact (hneg h).elim
        have he : ∀ n, e (c (m + n)) = f.toHom (t n) := by
          intro n
          change bindLift (c (m + n)) f.toHom = _
          rw [← WithBot.coe_unbot (c (m + n)) (tail_nonbot c m hm n)]
          rfl
        rw [hs]
        change f.toHom (ωSup t) = ωSup (c.map e)
        change f.toHom.toFun (ωSup t) = _
        rw [f.toHom.map_ωSup' t]
        apply le_antisymm
        · apply ωSup_le
          intro n
          change f.toHom (t n) ≤ ωSup (c.map e)
          rw [← he n]
          exact le_ωSup (c.map e) (m + n)
        · apply ωSup_le
          intro n
          change e (c n) ≤ ωSup (t.map f.toHom.toOrderHom)
          refine le_trans (e.monotone (c.monotone (show n ≤ m + n by omega))) ?_
          change e (c (m + n)) ≤ ωSup (t.map f.toHom.toOrderHom)
          rw [he n]
          exact le_ωSup (t.map f.toHom.toOrderHom) n
      · have hc : ∀ n, c n = ⊥ := by
          intro n
          by_contra hn
          exact h ⟨n, hn⟩
        have hs : ωSup c = ⊥ := by
          change orderedSup c = _
          unfold orderedSup
          split
          · rename_i hpos
            exact (h hpos).elim
          · rfl
        rw [hs]
        change (⊥ : WithBot Y) = ωSup (c.map e)
        apply le_antisymm bot_le
        apply ωSup_le
        intro n
        change e (c n) ≤ ⊥
        rw [hc n]
        exact le_rfl }
  map_mem h := bindLift_random oX.toQBS oY.toQBS
    ⟨f.toHom, f.map_mem⟩ h

/-- Kleisli unit laws and associativity at the level of genuine ωQBS morphisms.
The carrier laws above are lifted by extensionality, not assumed as axioms. -/
theorem omegaKleisli_left {X Y : Type*} [OmegaCompletePartialOrder X]
    [OmegaCompletePartialOrder Y] {oX : OmegaQBS X} {oY : OmegaQBS Y}
    (f : OmegaQBSHom oX (liftOrdered oY)) :
    (bindHom f).comp (pureHom oX) = f := by
  apply OmegaQBSHom.ext
  intro x
  rfl

theorem omegaKleisli_right {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :
    bindHom (pureHom oX) = OmegaQBSHom.id (liftOrdered oX) := by
  apply OmegaQBSHom.ext
  intro x
  exact bindLift_right_id x

theorem omegaKleisli_assoc {X Y Z : Type*} [OmegaCompletePartialOrder X]
    [OmegaCompletePartialOrder Y] [OmegaCompletePartialOrder Z]
    {oX : OmegaQBS X} {oY : OmegaQBS Y} {oZ : OmegaQBS Z}
    (f : OmegaQBSHom oX (liftOrdered oY)) (g : OmegaQBSHom oY (liftOrdered oZ)) :
    (bindHom g).comp (bindHom f) = bindHom ((bindHom g).comp f) := by
  apply OmegaQBSHom.ext
  intro x
  exact bindLift_assoc x f.toHom g.toHom

end OrderedPartiality

namespace NoiseDist

/-- Normalized finite probabilistic bind, using the existing NoiseDist rather
than inventing a second distribution type. This is a concrete finite model of
probability, not the full higher-order ωQBS powerdomain. -/
def finiteBind {X Y : Type*} [Fintype X] [Fintype Y]
    (p : NoiseDist X) (f : X → NoiseDist Y) : NoiseDist Y where
  prob y := ∑ x : X, p.prob x * (f x).prob y
  nonneg y := Finset.sum_nonneg (fun x _ => mul_nonneg (p.nonneg x) ((f x).nonneg y))
  sum_one := by
    rw [Finset.sum_comm]
    simp_rw [← Finset.mul_sum, (f _).sum_one, mul_one]
    exact p.sum_one

/-- Left unit on the underlying normalized finite distributions. -/
theorem finiteBind_dirac_prob {X Y : Type*} [Fintype X] [Fintype Y] [DecidableEq X]
    (x : X) (f : X → NoiseDist Y) (y : Y) :
    (finiteBind (dirac x) f).prob y = (f x).prob y := by
  simp [finiteBind, dirac, ite_mul]

/-- Right unit. -/
theorem finiteBind_return_prob {X : Type*} [Fintype X] [DecidableEq X]
    (p : NoiseDist X) (y : X) : (finiteBind p dirac).prob y = p.prob y := by
  simp [finiteBind, dirac, mul_ite, eq_comm]

/-- Associativity is a Fubini identity for finite sums. -/
theorem finiteBind_assoc_prob {X Y Z : Type*} [Fintype X] [Fintype Y] [Fintype Z]
    (p : NoiseDist X) (f : X → NoiseDist Y) (g : Y → NoiseDist Z) (z : Z) :
    (finiteBind (finiteBind p f) g).prob z =
      (finiteBind p (fun x => finiteBind (f x) g)).prob z := by
  change (∑ y : Y, (∑ x : X, p.prob x * (f x).prob y) * (g y).prob z) =
    ∑ x : X, p.prob x * (∑ y : Y, (f x).prob y * (g y).prob z)
  simp_rw [Finset.sum_mul, Finset.mul_sum, mul_assoc]
  exact Finset.sum_comm

end NoiseDist

/-- A parameterized least fixed point preserves admissible randomness. This
strengthens the constant-random-element statement of V1C: the recursion
operator acts on random higher-order functions themselves. -/
theorem omegaQbs_lfp_random {X : Type*} [OmegaCompletePartialOrder X] [OrderBot X]
    (oX : OmegaQBS X) (β : ℝ → OmegaQBSHom oX oX)
    (hβ : β ∈ (OmegaQBS.exp oX oX).M) :
    (fun r => OmegaQBS.omegaQbs_lfp oX (β r)) ∈ oX.M := by
  let a : Nat → ℝ → X := fun n r =>
    fixedPoints.iterateChain (β r).toHom ⊥ bot_le n
  have ha : ∀ n, a n ∈ oX.M := by
    intro n
    induction n with
    | zero => exact oX.const ⊥
    | succ n ih =>
        have he : a (n+1) = fun r => (β r).toHom (a n r) := by
          funext r
          exact Function.iterate_succ_apply' _ _ _
        rw [he]
        exact hβ id (a n) measurable_id ih
  have hm : ∀ r, Monotone (fun n => a n r) := by
    intro r i j hij
    exact (fixedPoints.iterateChain (β r).toHom.toOrderHom ⊥ bot_le).monotone hij
  exact oX.ωSup_closed a hm ha

end CGB.GenerativeCausalDomain
