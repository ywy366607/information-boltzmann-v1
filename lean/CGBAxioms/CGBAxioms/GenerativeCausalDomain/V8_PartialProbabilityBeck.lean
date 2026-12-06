import CGBAxioms.GenerativeCausalDomain.V7_StrongProbability

/-! The ordered lift L distributes over normalized probability P in the
direction L(P X) → P(L X). Failure is a Dirac *outcome*, not zero mass. -/
noncomputable section
open OmegaCompletePartialOrder MeasureTheory
open scoped ENNReal
namespace CGB.GenerativeCausalDomain.RandomizedExpectation
namespace PartialProbability
open OrderedPartiality GeneratedOmegaQBS
local instance beckScalarCPO : OmegaCompletePartialOrder ℝ≥0∞ := scalarCPO
local instance beckLiftCPO (A : Type*) [OmegaCompletePartialOrder A] :
    OmegaCompletePartialOrder (WithBot A) := orderedWithBotCPO A
local instance beckCarrierCPO {A : Type*} [OmegaCompletePartialOrder A] (s : Set (ℝ → A)) :
    OmegaCompletePartialOrder (Carrier s) := carrierCPO s
local instance beckNormCPO {A : Type*} [OmegaCompletePartialOrder A] (oA : OmegaQBS A) :
    OmegaCompletePartialOrder (NormalizedCarrier oA) := normalizedCPO oA

variable {X Y Z : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
  [OmegaCompletePartialOrder Z] {oX : OmegaQBS X} {oY : OmegaQBS Y} {oZ : OmegaQBS Z}
local notation "L" => liftOrdered
local notation "P" => normalizedSpace
local notation "ηL" => pureHom
local notation "ηP" => normalizedUnit
local notation "Lf" => mapHom
local notation "Pf" => normalizedMap
local notation "μL" => joinHom

def probabilityJoin (oX : OmegaQBS X) : OmegaQBSHom (P (P oX)) (P oX) :=
  normalizedExtend (OmegaQBSHom.id (P oX))
local notation "μP" => probabilityJoin

theorem dirac_test (oX : OmegaQBS X) (x : X) (w : OmegaQBSHom oX scalar) :
    ((ηP oX).toHom x).val.val.toHom w = w.toHom x :=
  expect_point oX x w

theorem probability_map_dirac (f : OmegaQBSHom oX oY) (x : X) :
    (Pf f).toHom ((ηP oX).toHom x) = (ηP oY).toHom (f.toHom x) :=
  Subtype.ext (statistical_map_unit f x)

theorem probability_map_dirac_hom (f : OmegaQBSHom oX oY) :
    (Pf f).comp (ηP oX) = (ηP oY).comp f := by
  apply OmegaQBSHom.ext
  exact probability_map_dirac f

theorem probability_join_dirac (oX : OmegaQBS X) (p : NormalizedCarrier oX) :
    (μP oX).toHom ((ηP (P oX)).toHom p) = p := by
  exact congrArg (fun h => h.toHom p) (normalizedExtend_left (OmegaQBSHom.id (P oX)))

theorem probability_join_natural (f : OmegaQBSHom oX oY) :
    (μP oY).comp (Pf (Pf f)) = (Pf f).comp (μP oX) := by
  unfold probabilityJoin
  rw [normalized_extend_after_map]
  conv_rhs => rw [normalizedMap_as_extend]
  rw [normalizedExtend_assoc]
  rw [normalizedMap_as_extend f]
  rfl

/-- Homogeneity on constants is needed even for infinite constant tests;
it follows from raw integration and the generated-plot extension lemma. -/
theorem statistical_constant (oX : OmegaQBS X) (c : ℝ≥0∞) (p : StatisticalCarrier oX) :
    p.val.toHom (constantArrow oX scalar c) = c * (massHom oX).toHom p.val := by
  let f : StatisticalCarrier oX →𝒄 ℝ≥0∞ :=
    ⟨⟨fun p => p.val.toHom (constantArrow oX scalar c),fun _ _ h =>
      h (constantArrow oX scalar c)⟩,fun _ => rfl⟩
  let g : StatisticalCarrier oX →𝒄 ℝ≥0∞ := {
    toFun := fun p => c * (massHom oX).toHom p.val
    monotone' := by
      intro a b h
      change c * a.val.toHom (oneTest oX) ≤ c * b.val.toHom (oneTest oX)
      gcongr
      exact h
    map_ωSup' := by
      intro d
      change c * (⨆ n : ℕ, (d n).val.toHom (oneTest oX)) =
        ⨆ n : ℕ, c * (d n).val.toHom (oneTest oX)
      exact ENNReal.mul_iSup c (fun n => (d n).val.toHom (oneTest oX)) }
  change f p = g p
  apply statistical_continuous_ext f g _ p
  intro a
  change (∫⁻ s : ℝ, integrand a (constantArrow oX scalar c) s) =
    c * ∫⁻ s : ℝ, integrand a (oneTest oX) s
  rw [← lintegral_const_mul c (integrand_measurable a (oneTest oX))]
  apply lintegral_congr
  intro s
  simp only [integrand]
  cases a.toHom s with
  | bot => exact (mul_zero c).symm
  | coe x => exact (mul_one c).symm

/-- In the mass-one carrier on a lifted object, failure Dirac is least:
every monotone test is bounded below by its value on failure. This is
what permits the construction on the nonflat ordered lift. -/
theorem failureDirac_le (oX : OmegaQBS X) (p : NormalizedCarrier (L oX)) :
    (ηP (L oX)).toHom ⊥ ≤ p := by
  intro w
  change ((ηP (L oX)).toHom ⊥).val.val.toHom w ≤ p.val.val.toHom w
  rw [dirac_test]
  let c := constantArrow (L oX) scalar (w.toHom ⊥)
  have hcw : c ≤ w := fun x => w.toHom.monotone bot_le
  have hconst : p.val.val.toHom c = w.toHom ⊥ := by
    change p.val.val.toHom (constantArrow (L oX) scalar (w.toHom ⊥)) = _
    rw [statistical_constant, p.property, mul_one]
  rw [← hconst]
  exact p.val.val.toHom.monotone hcw

def distribute (oX : OmegaQBS X) : OmegaQBSHom (L (P oX)) (P (L oX)) :=
  (PartialSemanticEP.collapse (P (L oX)) ((ηP (L oX)).toHom ⊥) (failureDirac_le oX)).comp
    (Lf (Pf (ηL oX)))

@[simp] theorem distribute_bot (oX : OmegaQBS X) :
    (distribute oX).toHom ⊥ = (ηP (L oX)).toHom ⊥ := rfl

@[simp] theorem distribute_some (oX : OmegaQBS X) (p : NormalizedCarrier oX) :
    (distribute oX).toHom (p : WithBot (NormalizedCarrier oX)) =
      (Pf (ηL oX)).toHom p := rfl

theorem distribute_natural (f : OmegaQBSHom oX oY) :
    (Pf (Lf f)).comp (distribute oX) = (distribute oY).comp (Lf (Pf f)) := by
  apply OmegaQBSHom.ext
  intro z
  cases z with
  | bot => exact probability_map_dirac (Lf f) ⊥
  | coe p =>
    change ((Pf (Lf f)).comp (Pf (ηL oX))).toHom p =
      ((Pf (ηL oY)).comp (Pf f)).toHom p
    rw [← normalizedMap_comp,← normalizedMap_comp,mapHom_unit_natural]

theorem distribute_unit_L (oX : OmegaQBS X) :
    (distribute oX).comp (ηL (P oX)) = Pf (ηL oX) := by
  apply OmegaQBSHom.ext
  intro p
  rfl

theorem distribute_unit_P (oX : OmegaQBS X) :
    (distribute oX).comp (Lf (ηP oX)) = ηP (L oX) := by
  apply OmegaQBSHom.ext
  intro z
  cases z with
  | bot => rfl
  | coe x => exact probability_map_dirac (ηL oX) x

theorem distribute_mul_L (oX : OmegaQBS X) :
    (distribute oX).comp (μL (P oX)) =
      (Pf (μL oX)).comp ((distribute (L oX)).comp (Lf (distribute oX))) := by
  apply OmegaQBSHom.ext
  intro z
  cases z with
  | bot => exact (probability_map_dirac (μL oX) ⊥).symm
  | coe w =>
    change (distribute oX).toHom w =
      ((Pf (μL oX)).comp (Pf (ηL (L oX)))).toHom ((distribute oX).toHom w)
    rw [← normalizedMap_comp, joinHom_unit_outer, normalizedMap_id]
    rfl

theorem distribute_mul_P (oX : OmegaQBS X) :
    (distribute oX).comp (Lf (μP oX)) =
      (μP (L oX)).comp ((Pf (distribute oX)).comp (distribute (P oX))) := by
  apply OmegaQBSHom.ext
  intro z
  cases z with
  | bot =>
    change (ηP (L oX)).toHom ⊥ =
      (μP (L oX)).toHom ((Pf (distribute oX)).toHom ((ηP (L (P oX))).toHom ⊥))
    rw [probability_map_dirac,distribute_bot,probability_join_dirac]
  | coe pp =>
    change ((Pf (ηL oX)).comp (μP oX)).toHom pp =
      (μP (L oX)).toHom (((Pf (distribute oX)).comp (Pf (ηL (P oX)))).toHom pp)
    rw [← normalizedMap_comp, distribute_unit_L]
    exact (congrArg (fun f => f.toHom pp) (probability_join_natural (ηL oX))).symm

/-! A concrete half-failure probability in P L. It is intentionally
not in the image of L P: this law is not an isomorphism to be reversed. -/

open Set
def halfWeight : ℝ≥0∞ := ENNReal.ofReal (1/2 : ℝ)
private def firstHalf : Set ℝ := Ico 0 (1/2)
private def secondHalf : Set ℝ := Ico (1/2) 1

private theorem halves_disjoint (r : ℝ) :
    ¬(r ∈ firstHalf ∧ r ∈ secondHalf) :=
  fun h => not_lt_of_ge h.2.1 h.1.2

theorem halfWeight_add : halfWeight + halfWeight = 1 := by
  unfold halfWeight
  rw [← ENNReal.ofReal_add (by norm_num : (0:ℝ) ≤ 1/2) (by norm_num : (0:ℝ) ≤ 1/2)]
  norm_num

theorem halfWeight_ne_zero : halfWeight ≠ 0 := by
  intro h
  have he := congrArg ENNReal.toReal h
  norm_num [halfWeight,ENNReal.toReal_ofReal (by norm_num : (0:ℝ) ≤ 1/2)] at he

theorem halfWeight_ne_one : halfWeight ≠ 1 := by
  intro h
  have he := congrArg ENNReal.toReal h
  norm_num [halfWeight,ENNReal.toReal_ofReal (by norm_num : (0:ℝ) ≤ 1/2)] at he

def fairPlot (a b : X) : ℝ → WithBot X :=
  splice firstHalf (fun _ => (a : WithBot X))
    (splice secondHalf (fun _ => (b : WithBot X)) (fun _ => ⊥))

theorem fairPlot_mem (oX : OmegaQBS X) (a b : X) : fairPlot a b ∈ (L oX).M :=
  qbs_splice (L oX).toQBS _ measurableSet_Ico ((L oX).const _)
    (qbs_splice (L oX).toQBS _ measurableSet_Ico ((L oX).const _) ((L oX).const _))

def fairRandomization (oX : OmegaQBS X) (a b : X) : OmegaQBSHom seed (L oX) :=
  seedHomOfPlot (L oX) (fairPlot a b) (fairPlot_mem oX a b)

theorem fair_expect (oX : OmegaQBS X) (a b : X) (w : OmegaQBSHom oX scalar) :
    ((randomizationToStatistical oX).toHom (fairRandomization oX a b)).val.toHom w =
      w.toHom a * halfWeight + w.toHom b * halfWeight := by
  change (∫⁻ r : ℝ, integrand (fairRandomization oX a b) w r) = _
  have h : integrand (fairRandomization oX a b) w =
      fun r => firstHalf.indicator (fun _ => w.toHom a) r +
        secondHalf.indicator (fun _ => w.toHom b) r := by
    funext r
    change WithBot.recBotCoe (C := fun _ => ℝ≥0∞) 0 (fun x => w.toHom x) (fairPlot a b r) = _
    by_cases h₁ : r ∈ firstHalf
    · have h₂ : r ∉ secondHalf := fun h₂ => halves_disjoint r ⟨h₁,h₂⟩
      simp [fairPlot,splice,h₁,h₂]
    · by_cases h₂ : r ∈ secondHalf <;> simp [fairPlot,splice,h₁,h₂]
  have hm₁ : MeasurableSet firstHalf := measurableSet_Ico
  have hm₂ : MeasurableSet secondHalf := measurableSet_Ico
  let f := firstHalf.indicator (fun _ => w.toHom a)
  let g := secondHalf.indicator (fun _ => w.toHom b)
  have hf : Measurable f := measurable_const.indicator hm₁
  rw [h]
  change (∫⁻ r, f r + g r) = _
  rw [lintegral_add_left hf g]
  change (∫⁻ r, firstHalf.indicator (fun _ => w.toHom a) r) +
    (∫⁻ r, secondHalf.indicator (fun _ => w.toHom b) r) = _
  rw [lintegral_indicator_const hm₁,lintegral_indicator_const hm₂]
  have h₁ : volume firstHalf = halfWeight := by simp [firstHalf, halfWeight, Real.volume_Ico]
  have h₂ : volume secondHalf = halfWeight := by
    unfold secondHalf halfWeight
    rw [Real.volume_Ico]
    norm_num
  rw [h₁,h₂]

def fairProbability (oX : OmegaQBS X) (a b : X) : NormalizedCarrier oX :=
  ⟨(randomizationToStatistical oX).toHom (fairRandomization oX a b), by
    change ((randomizationToStatistical oX).toHom (fairRandomization oX a b)).val.toHom (oneTest oX) = 1
    rw [fair_expect]
    change 1 * halfWeight + 1 * halfWeight = 1
    simp only [one_mul,halfWeight_add]⟩

def successTest (oX : OmegaQBS X) : OmegaQBSHom (L oX) scalar :=
  strictWeight (oneTest oX)

theorem fair_failure_success_mass (oX : OmegaQBS X) (x : X) :
    (fairProbability (L oX) (⊥ : WithBot X) x).val.val.toHom (successTest oX) = halfWeight := by
  change ((randomizationToStatistical (L oX)).toHom (fairRandomization (L oX) ⊥ (x : WithBot X))).val.toHom
    (successTest oX) = _
  rw [fair_expect]
  change 0 * halfWeight + 1 * halfWeight = halfWeight
  simp

theorem distributed_success_mass (oX : OmegaQBS X) (z : WithBot (NormalizedCarrier oX)) :
    ((distribute oX).toHom z).val.val.toHom (successTest oX) = 0 ∨
    ((distribute oX).toHom z).val.val.toHom (successTest oX) = 1 := by
  cases z with
  | bot =>
    left
    rw [distribute_bot,dirac_test]
    rfl
  | coe p =>
    right
    rw [distribute_some]
    change p.val.val.toHom ((testMap (ηL oX)).toHom (successTest oX)) = 1
    have h : (testMap (ηL oX)).toHom (successTest oX) = oneTest oX := by
      apply OmegaQBSHom.ext
      intro x
      rfl
    rw [h]
    exact p.property

theorem distribute_not_surjective (oX : OmegaQBS X) (x : X) :
    ¬Function.Surjective (distribute oX).toHom := by
  intro h
  obtain ⟨z,hz⟩ := h (fairProbability (L oX) ⊥ (x : WithBot X))
  have hs := distributed_success_mass oX z
  rw [hz,fair_failure_success_mass] at hs
  exact hs.elim halfWeight_ne_zero halfWeight_ne_one

/-- The composite PL multiplication supplied by the proved Beck law. -/
def jointJoin (oX : OmegaQBS X) : OmegaQBSHom (P (L (P (L oX)))) (P (L oX)) :=
  (Pf (μL oX)).comp ((μP (L (L oX))).comp (Pf (distribute (L oX))))

/-- A continuation cannot inspect or resume a failed branch. -/
def partialKernel (k : OmegaQBSHom oX (P (L oY))) : OmegaQBSHom (L oX) (P (L oY)) :=
  (PartialSemanticEP.collapse (P (L oY)) ((ηP (L oY)).toHom ⊥)
    (failureDirac_le oY)).comp (Lf k)

def jointExtend (k : OmegaQBSHom oX (P (L oY))) : OmegaQBSHom (P (L oX)) (P (L oY)) :=
  normalizedExtend (partialKernel k)

theorem normalized_map_after_extend (f : OmegaQBSHom oY oZ)
    (k : OmegaQBSHom oX (P oY)) :
    (Pf f).comp (normalizedExtend k) = normalizedExtend ((Pf f).comp k) := by
  rw [normalizedMap_as_extend, normalizedExtend_assoc]

/-- This is exactly the Kleisli extension of the composite multiplication,
not a separate ad hoc treatment of failed branches. -/
theorem joint_extend_agrees (k : OmegaQBSHom oX (P (L oY))) :
    (jointJoin oY).comp (Pf (Lf k)) = jointExtend k := by
  have h1 : ((Pf (distribute (L oY))).comp (Pf (Lf k))) =
      Pf ((distribute (L oY)).comp (Lf k)) := (normalizedMap_comp _ _).symm
  have h2 : (μP (L (L oY))).comp (Pf ((distribute (L oY)).comp (Lf k))) =
      normalizedExtend ((distribute (L oY)).comp (Lf k)) := by
    unfold probabilityJoin
    rw [normalized_extend_after_map]
    rfl
  have h3 : ((Pf (μL oY)).comp ((distribute (L oY)).comp (Lf k))) =
      partialKernel k := by
    apply OmegaQBSHom.ext
    intro z
    cases z with
    | bot => exact probability_map_dirac (μL oY) ⊥
    | coe x =>
      change ((Pf (μL oY)).comp (Pf (ηL (L oY)))).toHom (k.toHom x) = _
      rw [← normalizedMap_comp,joinHom_unit_outer,normalizedMap_id]
      rfl
  have h4 := normalized_map_after_extend (μL oY) ((distribute (L oY)).comp (Lf k))
  rw [h3] at h4
  calc
    _ = (Pf (μL oY)).comp ((μP (L (L oY))).comp ((Pf (distribute (L oY))).comp (Pf (Lf k)))) := by
      apply OmegaQBSHom.ext
      intro p
      rfl
    _ = _ := by rw [h1,h2,h4]; rfl

theorem joint_extend_dirac_fail (k : OmegaQBSHom oX (P (L oY))) :
    (jointExtend k).toHom ((ηP (L oX)).toHom ⊥) = (ηP (L oY)).toHom ⊥ :=
  congrArg (fun f => f.toHom (⊥ : WithBot X)) (normalizedExtend_left (partialKernel k))

/-- Even after sequencing a total-success continuation on the successful
branch, a half-failing input still has half success mass. No conditioning
or renormalization is performed by the composite. -/
theorem joint_extend_keeps_half_failure (k : OmegaQBSHom oX (P (L oY))) (x : X)
    (hk : (k.toHom x).val.val.toHom (successTest oY) = 1) :
    ((jointExtend k).toHom (fairProbability (L oX) (⊥ : WithBot X) x)).val.val.toHom
      (successTest oY) = halfWeight := by
  let w := successTest oY
  let t := (ExpectationCarrier.testPull ((statisticalInclusion (L oY)).comp
    ((normalizedInclusion (L oY)).comp (partialKernel k)))).toHom w
  change ((fairProbability (L oX) (⊥ : WithBot X) x).val.val.toHom t) = _
  have hbot : t.toHom ⊥ = 0 := by
    change ((ηP (L oY)).toHom ⊥).val.val.toHom w = _
    rw [dirac_test]
    rfl
  have hcoe : t.toHom (x : WithBot X) = 1 := hk
  change ((randomizationToStatistical (L oX)).toHom
    (fairRandomization (L oX) (⊥ : WithBot X) (x : WithBot X))).val.toHom t = _
  rw [fair_expect,hbot,hcoe]
  simp

end PartialProbability
end CGB.GenerativeCausalDomain.RandomizedExpectation
