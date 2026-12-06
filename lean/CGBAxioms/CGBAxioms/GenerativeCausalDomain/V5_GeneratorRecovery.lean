import CGBAxioms.GenerativeCausalDomain.V5_GeneratorLaws

noncomputable section
open OmegaCompletePartialOrder
open scoped ENNReal
namespace CGB.GenerativeCausalDomain.PartialSemanticEP
open OrderedPartiality RandomizedExpectation GeneratedOmegaQBS
local instance : OmegaCompletePartialOrder ℝ≥0∞ := scalarCPO
local instance (X : Type*) [OmegaCompletePartialOrder X] :
    OmegaCompletePartialOrder (WithBot X) := orderedWithBotCPO X
local instance {A : Type*} [OmegaCompletePartialOrder A] (s : Set (ℝ → A)) :
    OmegaCompletePartialOrder (Carrier s) := carrierCPO s

variable {X Y B : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
  [OmegaCompletePartialOrder B] {oX : OmegaQBS X} {oY : OmegaQBS Y}

def truncate (E : PartialSemanticEP oX oY) : OmegaQBSHom oY (liftOrdered oY) :=
  (mapHom E.e).comp E.p

theorem statistical_truncate (E : PartialSemanticEP oX oY) :
    statisticalPartialMap (truncate E) = E.statisticalEP.e.comp E.statisticalEP.p := by
  unfold truncate mapHom
  rw [statisticalPartialMap_comp, statisticalPartialMap_total]
  rfl

def zeroExtend (g : OmegaQBSHom oY (statisticalSpace oY)) :
    OmegaQBSHom (liftOrdered oY) (statisticalSpace oY) :=
  (collapse (statisticalSpace oY) (statisticalZero oY) (statisticalZero_le oY)).comp (mapHom g)

theorem statisticalPartialMap_zero (f : OmegaQBSHom oX (liftOrdered oY)) :
    (statisticalPartialMap f).toHom (statisticalZero oX) = statisticalZero oY :=
  statisticalExtend_zero _

theorem expTruncate_eval (E : PartialSemanticEP oX oY)
    (g : OmegaQBSHom oY (statisticalSpace oY)) (y : Y) :
    (E.statisticalExponential.e.toHom (E.statisticalExponential.p.toHom g)).toHom y =
      (statisticalPartialMap E.truncate).toHom ((zeroExtend g).toHom (E.truncate.toHom y)) := by
  rw [statisticalExponential_e_eval, statistical_truncate]
  change _ = (E.statisticalEP.e.comp E.statisticalEP.p).toHom
    ((zeroExtend g).toHom ((mapHom E.e).toHom (E.p.toHom y)))
  generalize he : E.p.toHom y = a
  cases a with
  | bot =>
    change (statisticalMap E.e).toHom (statisticalZero oX) =
      (statisticalMap E.e).toHom ((statisticalPartialMap E.p).toHom (statisticalZero oY))
    rw [statisticalPartialMap_zero]
  | coe x => rfl

private theorem sup_diagonal {U V : Type*} [OmegaCompletePartialOrder U]
    [OmegaCompletePartialOrder V] {oU : OmegaQBS U} {oV : OmegaQBS V}
    (a : Chain (OmegaQBSHom oU oV)) (b : Chain U) :
    (ωSup a).toHom (ωSup b) =
      ωSup (⟨fun n => (a n).toHom (b n), fun i j hij =>
        le_trans (a.monotone hij (b i)) ((a j).toHom.monotone (b.monotone hij))⟩ : Chain V) :=
  (OmegaQBS.omegaQbsEval oU oV).toHom.map_ωSup' (a.zip b)

-- Recovering the identity in the partial hom space also recovers it on T.
theorem statistical_truncate_chain (c : Chain (OmegaQBSHom oY (liftOrdered oY)))
    (hc : ωSup c = pureHom oY) :
    ωSup (c.map ⟨statisticalPartialMap,fun _ _ h => statisticalPartialMap_mono h⟩) =
      OmegaQBSHom.id (statisticalSpace oY) := by
  rw [← statisticalPartialMap_ωSup, hc]
  have h : (pureHom oY).comp (OmegaQBSHom.id oY) = pureHom oY := by
    apply OmegaQBSHom.ext
    intro x
    rfl
  rw [← h, statisticalPartialMap_total, statisticalMap_id]

universe v
variable {A : ℕ → Type v} [∀ n, OmegaCompletePartialOrder (A n)]
  {oA : ∀ n, OmegaQBS (A n)}

def functionApproximations (c : Chain (OmegaQBSHom oY (liftOrdered oY)))
    (g : OmegaQBSHom oY (statisticalSpace oY)) :
    Chain (OmegaQBSHom oY (statisticalSpace oY)) :=
  ⟨fun n => (statisticalPartialMap (c n)).comp ((zeroExtend g).comp (c n)),
    fun i j hij y => le_trans
      (statisticalPartialMap_mono (c.monotone hij) ((zeroExtend g).toHom ((c i).toHom y)))
      ((statisticalPartialMap (c j)).toHom.monotone
        ((zeroExtend g).toHom.monotone (c.monotone hij y)))⟩

theorem functionApproximations_sup (c : Chain (OmegaQBSHom oY (liftOrdered oY)))
    (hc : ωSup c = pureHom oY) (g : OmegaQBSHom oY (statisticalSpace oY)) :
    ωSup (functionApproximations c g) = g := by
  apply OmegaQBSHom.ext
  intro y
  let b : Chain (WithBot Y) := ⟨fun n => (c n).toHom y,fun i j hij => c.monotone hij y⟩
  let a := c.map ⟨statisticalPartialMap,fun _ _ h => statisticalPartialMap_mono h⟩
  have hb : ωSup b = (y : WithBot Y) :=
    congrArg (fun f : OmegaQBSHom oY (liftOrdered oY) => f.toHom y) hc
  have hd := (zeroExtend g).toHom.map_ωSup' b
  change (zeroExtend g).toHom.toFun (ωSup b) = _ at hd
  rw [hb] at hd
  have he := sup_diagonal a (b.map (zeroExtend g).toHom.toOrderHom)
  rw [statistical_truncate_chain c hc, ← hd] at he
  exact he.symm

theorem generated_recovery (oB : OmegaQBS B) (E : ∀ n, PartialSemanticEP (oA n) oY)
    (c : Chain (OmegaQBSHom oY (liftOrdered oY))) (hE : ∀ n, c n = truncate (E n))
    (hc : ωSup c = pureHom oY) (w z : WithBot (B ⊕ ((Y × Y) ⊕ OmegaQBSHom oY (statisticalSpace oY))))
    (h : ∀ n, (generatedEP oB (E n)).toLifted.e.toHom
      ((generatedEP oB (E n)).toLifted.p.toHom w) ≤ z) : w ≤ z := by
  let oProd := OmegaQBS.prod oY oY
  let oExp := OmegaQBS.exp oY (statisticalSpace oY)
  let oS := OmegaCoproduct.space oProd oExp
  let fProd := (OmegaCoproduct.inr oB oS).comp (OmegaCoproduct.inl oProd oExp)
  let fExp := (OmegaCoproduct.inr oB oS).comp (OmegaCoproduct.inr oProd oExp)
  cases w with
  | bot => exact bot_le
  | coe w =>
    rcases w with b | (⟨x,y⟩ | g)
    · exact h 0
    · let cs : Chain (WithBot Y × WithBot Y) :=
        ⟨fun n => ((c n).toHom x,(c n).toHom y),
          fun i j hij => ⟨c.monotone hij x,c.monotone hij y⟩⟩
      let m := (mapHom fProd).comp (liftPair oY oY)
      have he : ωSup cs = ((x : WithBot Y),(y : WithBot Y)) := Prod.ext
        (congrArg (fun h : OmegaQBSHom oY (liftOrdered oY) => h.toHom x) hc)
        (congrArg (fun h : OmegaQBSHom oY (liftOrdered oY) => h.toHom y) hc)
      have hm : m.toHom (ωSup cs) = _ := m.toHom.map_ωSup' cs
      rw [he] at hm
      change (mapHom fProd).toHom ((liftPair oY oY).toHom ((x : WithBot Y),(y : WithBot Y))) = _ at hm
      rw [liftPair_eval] at hm
      have hre : m.toHom ((x : WithBot Y),(y : WithBot Y)) = (fProd.toHom (x,y) : WithBot (B ⊕ ((Y × Y) ⊕ OmegaQBSHom oY (statisticalSpace oY)))) := by
        change (mapHom fProd).toHom ((liftPair oY oY).toHom ((x : WithBot Y),(y : WithBot Y))) = _
        rw [liftPair_eval]
        rfl
      change (fProd.toHom (x,y) : WithBot (B ⊕ ((Y × Y) ⊕ OmegaQBSHom oY (statisticalSpace oY)))) ≤ z
      rw [← hre, ← he]
      change m.toHom.toFun (ωSup cs) ≤ z
      rw [m.toHom.map_ωSup' cs]
      apply ωSup_le
      intro n
      change (mapHom fProd).toHom ((liftPair oY oY).toHom ((c n).toHom x,(c n).toHom y)) ≤ z
      rw [hE, liftPair_eval]
      have hn := h n
      -- Both original stage components must be defined for the product branch.
      change (mapHom (generatedEP oB (E n)).e).toHom
        ((mapHom (OmegaCoproduct.inr _ _)).toHom
          ((mapHom (OmegaCoproduct.inl _ _)).toHom
            ((liftPair (oA n) (oA n)).toHom ((E n).p.toHom x,(E n).p.toHom y)))) ≤ z at hn
      rw [liftPair_eval] at hn
      change (mapHom fProd).toHom
        (WithBot.recBotCoe (C := fun _ => WithBot (Y × Y)) ⊥
          (fun x' => WithBot.recBotCoe (C := fun _ => WithBot (Y × Y)) ⊥
            (fun y' => ((x',y') : Y × Y)) ((mapHom (E n).e).toHom ((E n).p.toHom y)))
          ((mapHom (E n).e).toHom ((E n).p.toHom x))) ≤ z
      generalize (E n).p.toHom x = a at hn ⊢
      generalize (E n).p.toHom y = b at hn ⊢
      cases a <;> cases b <;> exact hn
    · let t := functionApproximations c g
      let f := (pureHom (generatedSpace oB oY)).comp fExp
      have hf : f.toHom (ωSup t) = _ := f.toHom.map_ωSup' t
      rw [show ωSup t = g from functionApproximations_sup c hc g] at hf
      change f.toHom g ≤ z
      rw [hf]
      apply ωSup_le
      intro n
      change f.toHom (t n) ≤ z
      have ht : t n = (E n).statisticalExponential.e.toHom ((E n).statisticalExponential.p.toHom g) := by
        apply OmegaQBSHom.ext
        intro y
        change (statisticalPartialMap (c n)).toHom ((zeroExtend g).toHom ((c n).toHom y)) = _
        rw [hE, expTruncate_eval]
      rw [ht]
      exact h n

end CGB.GenerativeCausalDomain.PartialSemanticEP
