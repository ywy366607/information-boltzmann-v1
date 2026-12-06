import CGBAxioms.GenerativeCausalDomain.V5_ApproximationTower

/-! Remove the single all-failed coherent tuple. This auxiliary lift is not a
fourth summand in the recursive carrier. -/
noncomputable section
open OmegaCompletePartialOrder
namespace CGB.GenerativeCausalDomain.MixedRecursiveDomain
open OrderedPartiality PartialSemanticEP
local instance (X : Type*) [OmegaCompletePartialOrder X] :
    OmegaCompletePartialOrder (WithBot X) := orderedWithBotCPO X

universe u
variable (B : Obj.{u})

theorem refinement_e_bot {i j : ℕ} (h : i ≤ j) :
    (refinement B i h).e.toHom ⊥ = ⊥ := by
  induction h with
  | refl => rw [refinement_refl]; rfl
  | @step k h ih =>
    rw [refinement_succ B i k h]
    change (liftedEdge B k).e.toHom ((refinement B i h).e.toHom ⊥) = ⊥
    rw [ih]
    rfl

theorem refinement_p_bot {i j : ℕ} (h : i ≤ j) :
    (refinement B i h).p.toHom ⊥ = ⊥ := by
  induction h with
  | refl => rw [refinement_refl]; rfl
  | @step k h ih =>
    rw [refinement_succ B i k h]
    exact ih

def limitBot : BilimitObj (directed B) where
  val n := (⊥ : WithBot (stage B n).A)
  compat h := refinement_p_bot B h

theorem limitBot_le (x : BilimitObj (directed B)) : limitBot B ≤ x := by
  intro n
  change (⊥ : WithBot (stage B n).A) ≤ x.val n
  exact bot_le

abbrev Domain : Type u := {x : BilimitObj (directed B) // x ≠ limitBot B}

private def valOrd : Domain B →o BilimitObj (directed B) := ⟨Subtype.val, fun _ _ h => h⟩

instance : OmegaCompletePartialOrder (Domain B) where
  ωSup c := ⟨ωSup (c.map (valOrd B)), by
    intro h
    apply (c 0).property
    have he : (c 0).val ≤ ωSup (c.map (valOrd B)) := le_ωSup (c.map (valOrd B)) 0
    rw [h] at he
    exact le_antisymm he (limitBot_le B _)⟩
  le_ωSup c n := le_ωSup (c.map (valOrd B)) n
  ωSup_le c d h := ωSup_le (c.map (valOrd B)) d.val h

def domainSpace : OmegaQBS (Domain B) where
  M := {a | (fun r => (a r).val) ∈ (liftedLimit B).M}
  reparam h hφ := (liftedLimit B).reparam h hφ
  const x := (liftedLimit B).const x.val
  glue hP hs := (liftedLimit B).glue hP hs
  ωSup_closed c hm hs :=
    (liftedLimit B).ωSup_closed (fun n r => (c n r).val) (fun r => hm r) hs

def includeDomain : OmegaQBSHom (domainSpace B) (liftedLimit B) where
  toHom := ⟨valOrd B, fun _ => rfl⟩
  map_mem h := h

/-- Membership in the defined slice is witnessed at a finite coordinate. -/
theorem defined_iff (a : BilimitObj (directed B)) :
    a ≠ limitBot B ↔ ∃ n, a.val n ≠ (⊥ : WithBot (stage B n).A) := by
  constructor
  · intro h
    by_contra hn
    push_neg at hn
    apply h
    ext n
    exact hn n
  · rintro ⟨n, hn⟩ h
    exact hn (congrArg (fun x : BilimitObj (directed B) => x.val n) h)

theorem defined_measurable {a : ℝ → BilimitObj (directed B)}
    (ha : a ∈ (liftedLimit B).M) : MeasurableSet {r | a r ≠ limitBot B} := by
  have he : {r | a r ≠ limitBot B} = ⋃ n, {r | (a r).val n ≠ (⊥ : WithBot (stage B n).A)} := by
    ext r
    simpa only [Set.mem_setOf_eq, Set.mem_iUnion] using defined_iff B (a r)
  rw [he]
  exact MeasurableSet.iUnion (fun n =>
    (show (fun r => (a r).val n) ∈ (liftQBS (stage B n).space.toQBS).M from ha n).1)

def stageToDomain (n : ℕ) :
    PartialSemanticEP (stage B n).space (domainSpace B) := by
  let P := presentation B
  let E := SemanticBilimit.stageEP P n
  let f := E.e.comp (pureHom (stage B n).space)
  have hne (x : (stage B n).A) : f.toHom x ≠ limitBot B := by
    intro h
    have he := E.retract ((x : (stage B n).A) : WithBot (stage B n).A)
    change E.p.toHom (f.toHom x) = _ at he
    rw [h] at he
    change (⊥ : WithBot (stage B n).A) = (x : WithBot (stage B n).A) at he
    exact WithBot.coe_ne_bot he.symm
  refine {
    e := ⟨⟨⟨fun x => ⟨f.toHom x, hne x⟩, f.toHom.monotone⟩, ?_⟩, f.map_mem⟩
    p := E.p.comp (includeDomain B)
    retract := ?_
    deflate := ?_ }
  · intro c
    apply Subtype.ext
    exact f.toHom.map_ωSup' c
  · intro x
    exact E.retract (x : WithBot (stage B n).A)
  · intro d
    change (mapHom _).toHom (E.p.toHom d.val) ≤ (d : WithBot (Domain B))
    have hd := E.deflate d.val
    generalize E.p.toHom d.val = w at hd ⊢
    cases w using WithBot.recBotCoe with
    | bot => exact bot_le
    | coe x => exact WithBot.coe_le_coe.mpr hd

/-- The old lifted bilimit is exactly the ordered lift of its defined slice. -/
def realize : OmegaQBSHom (liftOrdered (domainSpace B)) (liftedLimit B) :=
  (collapse (liftedLimit B) (limitBot B) (limitBot_le B)).comp (mapHom (includeDomain B))

@[simp] theorem realize_bot : (realize B).toHom ⊥ = limitBot B := rfl
@[simp] theorem realize_coe (d : Domain B) : (realize B).toHom (d : WithBot (Domain B)) = d.val := rfl

theorem realize_le {a b : WithBot (Domain B)} :
    (realize B).toHom a ≤ (realize B).toHom b ↔ a ≤ b := by
  cases a with
  | bot => simp only [realize_bot, limitBot_le, bot_le]
  | coe a =>
    cases b with
    | bot =>
      change a.val ≤ limitBot B ↔ (a : WithBot (Domain B)) ≤ ⊥
      exact ⟨fun h => (a.property (le_antisymm h (limitBot_le B _))).elim,
        fun h => (WithBot.coe_ne_bot (WithBot.le_bot_iff.mp h)).elim⟩
    | coe b =>
      change a ≤ b ↔ (a : WithBot (Domain B)) ≤ (b : WithBot (Domain B))
      exact WithBot.coe_le_coe.symm

def reifyValue (x : BilimitObj (directed B)) : WithBot (Domain B) := by
  classical
  exact if h : x = limitBot B then ⊥ else ((⟨x,h⟩ : Domain B) : WithBot (Domain B))

@[simp] theorem realize_reifyValue (x : BilimitObj (directed B)) :
    (realize B).toHom (reifyValue B x) = x := by
  by_cases h : x = limitBot B
  · simp only [reifyValue, dif_pos h, realize_bot]
    exact h.symm
  · rw [reifyValue, dif_neg h]
    rfl

@[simp] theorem reifyValue_bot : reifyValue B (limitBot B) = ⊥ := by
  simp [reifyValue]

@[simp] theorem reifyValue_ne_bot (x : BilimitObj (directed B)) :
    reifyValue B x ≠ ⊥ ↔ x ≠ limitBot B := by
  by_cases h : x = limitBot B <;> simp [reifyValue, h, WithBot.coe_ne_bot]

theorem realize_injective : Function.Injective (realize B).toHom := by
  intro a b h
  exact le_antisymm ((realize_le B).mp h.le) ((realize_le B).mp h.ge)

def reify : OmegaQBSHom (liftedLimit B) (liftOrdered (domainSpace B)) := by
  let f := reifyValue B
  have hf : Monotone f := by
    intro a b h
    apply (realize_le B).mp
    simpa [f] using h
  let F : BilimitObj (directed B) →o WithBot (Domain B) := ⟨f, hf⟩
  refine ⟨⟨F, ?_⟩, ?_⟩
  · intro c
    apply realize_injective B
    change (realize B).toHom (f (ωSup c)) = (realize B).toHom.toFun (ωSup (c.map F))
    rw [(realize B).toHom.map_ωSup']
    change (realize B).toHom (f (ωSup c)) = _
    simp only [f, realize_reifyValue]
    have hc : ((c.map F).map (realize B).toHom.toOrderHom) = c := by
      ext n i
      exact congrArg (fun a : BilimitObj (directed B) => a.val i) (realize_reifyValue B (c n))
    rw [hc]
  · intro a ha
    change MeasurableSet {r : ℝ | f (a r) ≠ ⊥} ∧
      (Nonempty (Domain B) → ∃ b ∈ (domainSpace B).M,
        ∀ r : ℝ, f (a r) ≠ ⊥ → f (a r) = (b r : WithBot (Domain B)))
    let S : Set ℝ := {r | a r ≠ limitBot B}
    have hS : MeasurableSet S := defined_measurable B ha
    constructor
    · simpa only [f, reifyValue_ne_bot] using hS
    · intro hne
      classical
      let d := hne.some
      let b : ℝ → Domain B := fun r => if h : a r ≠ limitBot B then ⟨a r,h⟩ else d
      refine ⟨b, ?_, ?_⟩
      · change (fun r => (b r).val) ∈ (liftedLimit B).M
        have h : (fun r => (b r).val) =
            GeneratedOmegaQBS.splice S a (fun _ => d.val) := by
          funext r
          by_cases hr : a r ≠ limitBot B
          · simp [b, GeneratedOmegaQBS.splice, S, hr]
          · have he : a r = limitBot B := not_not.mp hr
            simp [b, GeneratedOmegaQBS.splice, S, he]
        rw [h]
        exact GeneratedOmegaQBS.qbs_splice (liftedLimit B).toQBS _ hS ha ((liftedLimit B).const _)
      · intro r hr
        have hn := (reifyValue_ne_bot B (a r)).mp hr
        apply realize_injective B
        change (realize B).toHom (reifyValue B (a r)) = (b r).val
        rw [realize_reifyValue]
        simp [b, hn]

theorem realize_reify : (realize B).comp (reify B) = OmegaQBSHom.id (liftedLimit B) := by
  apply OmegaQBSHom.ext
  exact realize_reifyValue B

theorem reify_realize : (reify B).comp (realize B) = OmegaQBSHom.id (liftOrdered (domainSpace B)) := by
  apply OmegaQBSHom.ext
  intro d
  apply realize_injective B
  exact realize_reifyValue B ((realize B).toHom d)

end CGB.GenerativeCausalDomain.MixedRecursiveDomain
