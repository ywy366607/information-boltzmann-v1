import CGBAxioms.GenerativeCausalDomain.V7_StatisticalStrength

/-! Fubini for independently sequenced computations, not for a redrawn
counterfactual and not for arbitrary continuation functionals. -/
noncomputable section
open OmegaCompletePartialOrder MeasureTheory
open scoped ENNReal Classical
namespace CGB.GenerativeCausalDomain.RandomizedExpectation
open OmegaQBS OrderedPartiality GeneratedOmegaQBS
local instance tpCommWeightCPO : OmegaCompletePartialOrder ℝ≥0∞ := scalarCPO
local instance tpCommLiftCPO (A : Type*) [OmegaCompletePartialOrder A] :
    OmegaCompletePartialOrder (WithBot A) := orderedWithBotCPO A
local instance tpCommCarrierCPO {A : Type*} [OmegaCompletePartialOrder A] (s : Set (ℝ → A)) :
    OmegaCompletePartialOrder (Carrier s) := carrierCPO s
local instance tpCommNormalizedCPO {A : Type*} [OmegaCompletePartialOrder A] (oA : OmegaQBS A) :
    OmegaCompletePartialOrder (NormalizedCarrier oA) := normalizedCPO oA

variable {X Y Z : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
  [OmegaCompletePartialOrder Z] {oX : OmegaQBS X} {oY : OmegaQBS Y} {oZ : OmegaQBS Z}

def leftKernelFamily (oX : OmegaQBS X) (oY : OmegaQBS Y) :
    OmegaQBSHom (statisticalSpace oY) (exp oX (statisticalSpace (oX.prod oY))) :=
  omegaQbsCurryEquiv (statisticalSpace oY) oX (statisticalSpace (oX.prod oY))
    ((statisticalStrength oX oY).comp (swapArrow (statisticalSpace oY) oX))

def rightKernelFamily (oX : OmegaQBS X) (oY : OmegaQBS Y) :
    OmegaQBSHom (statisticalSpace oX) (exp oY (statisticalSpace (oX.prod oY))) :=
  omegaQbsCurryEquiv (statisticalSpace oX) oY (statisticalSpace (oX.prod oY))
    ((statisticalMap (swapArrow oY oX)).comp
      ((statisticalStrength oY oX).comp (swapArrow (statisticalSpace oX) oY)))

abbrev leftKernel (q : StatisticalCarrier oY) := (leftKernelFamily oX oY).toHom q
abbrev rightKernel (p : StatisticalCarrier oX) := (rightKernelFamily oX oY).toHom p

theorem leftKernel_eval (q : StatisticalCarrier oY) (x : X) :
    (leftKernel (oX := oX) q).toHom x = (statisticalMap (leftSection oX oY x)).toHom q := rfl

theorem rightKernel_eval (p : StatisticalCarrier oX) (y : Y) :
    (rightKernel (oY := oY) p).toHom y = (statisticalMap (rightSection oX oY y)).toHom p := by
  change ((statisticalMap (swapArrow oY oX)).comp
    (statisticalMap (leftSection oY oX y))).toHom p = _
  rw [← statisticalMap_comp]
  rfl

abbrev sequenceLeft (p : StatisticalCarrier oX) (q : StatisticalCarrier oY) :=
  (statisticalExtend (leftKernel (oX := oX) q)).toHom p
abbrev sequenceRight (p : StatisticalCarrier oX) (q : StatisticalCarrier oY) :=
  (statisticalExtend (rightKernel (oY := oY) p)).toHom q

def extendContinuous :
    OmegaQBSHom oX (statisticalSpace oY) →𝒄
      OmegaQBSHom (statisticalSpace oX) (statisticalSpace oY) :=
  ⟨⟨statisticalExtend, fun _ _ h => statisticalExtend_mono h⟩, statisticalExtend_ωSup⟩

private def evalAt (oX : OmegaQBS X) (oY : OmegaQBS Y) (x : X) :
    OmegaQBSHom (exp oX oY) oY :=
  (omegaQbsEval oX oY).comp
    (omegaQbsPair (OmegaQBSHom.id _) (constantArrow _ _ x))

/-- Extensionality at raw randomizations extends to every point of T by
the ω-closure of plots, with no one-step representation assumption. -/
theorem statistical_continuous_ext (f g : StatisticalCarrier oX →𝒄 Z)
    (h : ∀ a : OmegaQBSHom seed (liftOrdered oX),
      f ((randomizationToStatistical oX).toHom a) = g ((randomizationToStatistical oX).toHom a))
    (p : StatisticalCarrier oX) : f p = g p := by
  let V : Set (ℝ → OmegaQBSHom (Tests oX) scalar) :=
    {a | ∀ r, ∃ x : StatisticalCarrier oX, x.val = a r ∧ f x = g x}
  have hV : SupClosed V := by
    intro c hm hc r
    choose x hx he using fun n => hc n r
    let d : Chain (StatisticalCarrier oX) := ⟨x,fun i j hij => by
      change (x i).val ≤ (x j).val
      rw [hx, hx]
      exact hm r hij⟩
    refine ⟨ωSup d,?_,?_⟩
    · change ωSup (d.map (OrderHom.Subtype.val _)) = ωSup _
      apply congrArg (fun c : Chain (OmegaQBSHom (Tests oX) scalar) => ωSup c)
      apply Chain.ext
      funext n
      exact hx n
    · change f.toFun (ωSup d) = g.toFun (ωSup d)
      rw [f.map_ωSup' d,g.map_ωSup' d]
      apply congrArg (fun c : Chain Z => ωSup c)
      apply Chain.ext
      funext n
      exact he n
  have hSeed : statisticalSeeds oX ⊆ V := by
    rintro a ⟨u,hu,rfl⟩ r
    exact ⟨(randomizationToStatistical oX).toHom (u r),rfl,h (u r)⟩
  have hp := p.property
  change (fun _ : ℝ => p.val) ∈ generated (statisticalSeeds oX) at hp
  rw [statisticalPlot_density] at hp
  obtain ⟨x,hx,he⟩ := hp V hV hSeed 0
  have hxp : x = p := Subtype.ext hx
  simpa [hxp] using he

private def twoSeedWeight (w : OmegaQBSHom (oX.prod oY) scalar)
    (a : OmegaQBSHom seed (liftOrdered oX)) (b : OmegaQBSHom seed (liftOrdered oY))
    (s t : ℝ) : ℝ≥0∞ :=
  (strictWeight w).toHom ((PartialSemanticEP.liftPair oX oY).toHom (a.toHom s,b.toHom t))

private theorem twoSeedWeight_measurable (w : OmegaQBSHom (oX.prod oY) scalar)
    (a : OmegaQBSHom seed (liftOrdered oX)) (b : OmegaQBSHom seed (liftOrdered oY)) :
    Measurable (fun z : ℝ × ℝ => twoSeedWeight w a b z.1 z.2) := by
  let e := realPairCode
  have h : Measurable (fun r : ℝ => twoSeedWeight w a b (e r).1 (e r).2) :=
    (strictWeight w).map_mem ((PartialSemanticEP.liftPair oX oY).map_mem
      ⟨a.map_mem (measurable_fst.comp e.measurable), b.map_mem (measurable_snd.comp e.measurable)⟩)
  simpa [Function.comp_def,e] using h.comp e.symm.measurable

theorem statistical_seed_fubini
    (a : OmegaQBSHom seed (liftOrdered oX)) (b : OmegaQBSHom seed (liftOrdered oY)) :
    sequenceLeft ((randomizationToStatistical oX).toHom a) ((randomizationToStatistical oY).toHom b) =
    sequenceRight ((randomizationToStatistical oX).toHom a) ((randomizationToStatistical oY).toHom b) := by
  let p := (randomizationToStatistical oX).toHom a
  let q := (randomizationToStatistical oY).toHom b
  apply Subtype.ext
  apply OmegaQBSHom.ext
  intro w
  change (sequenceLeft p q).val.toHom w = (sequenceRight p q).val.toHom w
  have hl : (sequenceLeft p q).val.toHom w =
      ∫⁻ s : ℝ, ∫⁻ t : ℝ, twoSeedWeight w a b s t := by
    change (∫⁻ s : ℝ, integrand a
      ((ExpectationCarrier.testPull ((statisticalInclusion _).comp (leftKernel q))).toHom w) s) = _
    apply lintegral_congr
    intro s
    unfold integrand
    generalize ha : a.toHom s = z
    cases z with
    | bot =>
      symm
      calc
        _ = ∫⁻ _ : ℝ, (0 : ℝ≥0∞) := lintegral_congr (fun t => by
          simp only [twoSeedWeight,ha,PartialSemanticEP.liftPair_eval]
          rfl)
        _ = 0 := lintegral_zero
    | coe x =>
      change ((leftKernel (oX := oX) q).toHom x).val.toHom w = _
      rw [leftKernel_eval]
      change (∫⁻ t : ℝ, integrand b ((testMap (leftSection oX oY x)).toHom w) t) = _
      apply lintegral_congr
      intro t
      rw [integrand_strict]
      simp only [twoSeedWeight,ha,PartialSemanticEP.liftPair_eval]
      cases b.toHom t <;> rfl
  have hr : (sequenceRight p q).val.toHom w =
      ∫⁻ t : ℝ, ∫⁻ s : ℝ, twoSeedWeight w a b s t := by
    change (∫⁻ t : ℝ, integrand b
      ((ExpectationCarrier.testPull ((statisticalInclusion _).comp (rightKernel p))).toHom w) t) = _
    apply lintegral_congr
    intro t
    unfold integrand
    generalize hb : b.toHom t = z
    cases z with
    | bot =>
      symm
      calc
        _ = ∫⁻ _ : ℝ, (0 : ℝ≥0∞) := lintegral_congr (fun s => by
          simp only [twoSeedWeight,hb,PartialSemanticEP.liftPair_eval]
          cases a.toHom s <;> rfl)
        _ = 0 := lintegral_zero
    | coe y =>
      change ((rightKernel (oY := oY) p).toHom y).val.toHom w = _
      rw [rightKernel_eval]
      change (∫⁻ s : ℝ, integrand a ((testMap (rightSection oX oY y)).toHom w) s) = _
      apply lintegral_congr
      intro s
      rw [integrand_strict]
      simp only [twoSeedWeight,hb,PartialSemanticEP.liftPair_eval]
      cases a.toHom s <;> rfl
  rw [hl,hr]
  exact lintegral_lintegral_swap (twoSeedWeight_measurable w a b).aemeasurable

/-- Both orders of independent statistical bind give the same joint
distribution on X×Y, for all T elements (also infinite mass). -/
theorem statistical_commutes (p : StatisticalCarrier oX) (q : StatisticalCarrier oY) :
    sequenceLeft p q = sequenceRight p q := by
  let l : StatisticalCarrier oX →𝒄 StatisticalCarrier (oX.prod oY) := (statisticalExtend (leftKernel q)).toHom
  let r : StatisticalCarrier oX →𝒄 StatisticalCarrier (oX.prod oY) :=
    (evalAt (statisticalSpace oY) (statisticalSpace (oX.prod oY)) q).toHom.comp
      (extendContinuous.comp (rightKernelFamily oX oY).toHom)
  change l p = r p
  apply statistical_continuous_ext l r _ p
  intro a
  let pa := (randomizationToStatistical oX).toHom a
  let l' : StatisticalCarrier oY →𝒄 StatisticalCarrier (oX.prod oY) :=
    (evalAt (statisticalSpace oX) (statisticalSpace (oX.prod oY)) pa).toHom.comp
      (extendContinuous.comp (leftKernelFamily oX oY).toHom)
  let r' : StatisticalCarrier oY →𝒄 StatisticalCarrier (oX.prod oY) := (statisticalExtend (rightKernel pa)).toHom
  change l' q = r' q
  apply statistical_continuous_ext l' r' _ q
  exact statistical_seed_fubini a

end CGB.GenerativeCausalDomain.RandomizedExpectation
