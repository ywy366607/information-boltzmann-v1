import CGBAxioms.GenerativeCausalDomain.V7_StatisticalCommutativity

/-! Tensorial coherence and probability restriction of the same strength,
written using the existing V4 Kleisli operations instead of a new monad. -/
noncomputable section
open OmegaCompletePartialOrder
open scoped ENNReal
namespace CGB.GenerativeCausalDomain.RandomizedExpectation
open OmegaQBS GeneratedOmegaQBS OrderedPartiality
local instance tpLawsLiftCPO (A : Type*) [OmegaCompletePartialOrder A] :
    OmegaCompletePartialOrder (WithBot A) := orderedWithBotCPO A
local instance tpLawsWeightCPO : OmegaCompletePartialOrder ℝ≥0∞ := scalarCPO
local instance tpLawsCarrierCPO {A : Type*} [OmegaCompletePartialOrder A] (s : Set (ℝ → A)) :
    OmegaCompletePartialOrder (Carrier s) := carrierCPO s
local instance tpLawsNormCPO {A : Type*} [OmegaCompletePartialOrder A] (oA : OmegaQBS A) :
    OmegaCompletePartialOrder (NormalizedCarrier oA) := normalizedCPO oA

variable {X Y Z U V : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
  [OmegaCompletePartialOrder Z] [OmegaCompletePartialOrder U] [OmegaCompletePartialOrder V]
  {oX : OmegaQBS X} {oY : OmegaQBS Y} {oZ : OmegaQBS Z} {oU : OmegaQBS U} {oV : OmegaQBS V}

def productArrow (f : OmegaQBSHom oX oU) (g : OmegaQBSHom oY oV) :
    OmegaQBSHom (oX.prod oY) (oU.prod oV) :=
  omegaQbsPair (f.comp (omegaQbsFst oX oY)) (g.comp (omegaQbsSnd oX oY))

def associateArrow (oX : OmegaQBS X) (oY : OmegaQBS Y) (oZ : OmegaQBS Z) :
    OmegaQBSHom ((oX.prod oY).prod oZ) (oX.prod (oY.prod oZ)) :=
  let l := omegaQbsFst (oX.prod oY) oZ
  omegaQbsPair ((omegaQbsFst oX oY).comp l)
    (omegaQbsPair ((omegaQbsSnd oX oY).comp l) (omegaQbsSnd (oX.prod oY) oZ))

abbrev st (x : X) (p : StatisticalCarrier oY) (oX : OmegaQBS X) :=
  (statisticalStrength oX oY).toHom (x,p)

abbrev ps (x : X) (p : NormalizedCarrier oY) (oX : OmegaQBS X) :=
  (normalizedStrength oX oY).toHom (x,p)

theorem strength_natural (f : OmegaQBSHom oX oU) (g : OmegaQBSHom oY oV)
    (x : X) (p : StatisticalCarrier oY) :
    (statisticalMap (productArrow f g)).toHom (st x p oX) =
      st (f.toHom x) ((statisticalMap g).toHom p) oU := by
  change ((statisticalMap (productArrow f g)).comp (statisticalMap (leftSection oX oY x))).toHom p =
    ((statisticalMap (leftSection oU oV (f.toHom x))).comp (statisticalMap g)).toHom p
  rw [← statisticalMap_comp,← statisticalMap_comp]
  rfl

theorem strength_tensor_unit (x : X) (p : StatisticalCarrier oY) :
    (statisticalMap (omegaQbsSnd oX oY)).toHom (st x p oX) = p := by
  change ((statisticalMap (omegaQbsSnd oX oY)).comp (statisticalMap (leftSection oX oY x))).toHom p = _
  rw [← statisticalMap_comp]
  have h : (omegaQbsSnd oX oY).comp (leftSection oX oY x) = OmegaQBSHom.id oY := by
    apply OmegaQBSHom.ext
    intro y
    rfl
  rw [h,statisticalMap_id]
  rfl

theorem strength_tensor_assoc (x : X) (y : Y) (p : StatisticalCarrier oZ) :
    (statisticalMap (associateArrow oX oY oZ)).toHom (st (x,y) p (oX.prod oY)) =
      st x (st y p oY) oX := by
  change ((statisticalMap (associateArrow oX oY oZ)).comp
      (statisticalMap (leftSection (oX.prod oY) oZ (x,y)))).toHom p =
    ((statisticalMap (leftSection oX (oY.prod oZ) x)).comp (statisticalMap (leftSection oY oZ y))).toHom p
  rw [← statisticalMap_comp,← statisticalMap_comp]
  rfl

theorem statistical_map_unit (f : OmegaQBSHom oX oY) (x : X) :
    (statisticalMap f).toHom ((statisticalUnit oX).toHom x) = (statisticalUnit oY).toHom (f.toHom x) := by
  rw [statisticalMap_as_extend]
  exact congrArg (fun k => k.toHom x) (statisticalExtend_left ((statisticalUnit oY).comp f))

theorem strength_unit (x : X) (y : Y) :
    st x ((statisticalUnit oY).toHom y) oX = (statisticalUnit (oX.prod oY)).toHom (x,y) :=
  statistical_map_unit (leftSection oX oY x) y

theorem statistical_extend_after_map (f : OmegaQBSHom oX oY)
    (k : OmegaQBSHom oY (statisticalSpace oZ)) :
    (statisticalExtend k).comp (statisticalMap f) = statisticalExtend (k.comp f) := by
  rw [statisticalMap_as_extend,statisticalExtend_assoc]
  have h : (statisticalExtend k).comp ((statisticalUnit oY).comp f) = k.comp f := by
    apply OmegaQBSHom.ext
    intro x
    exact congrArg (fun a => a.toHom (f.toHom x)) (statisticalExtend_left k)
  rw [h]

theorem strength_bind (x : X) (p : StatisticalCarrier oY)
    (k : OmegaQBSHom oY (statisticalSpace oZ)) :
    st x ((statisticalExtend k).toHom p) oX =
      (statisticalExtend ((statisticalMap (leftSection oX oZ x)).comp k)).toHom p := by
  change ((statisticalMap (leftSection oX oZ x)).comp (statisticalExtend k)).toHom p =
    (statisticalExtend ((statisticalMap (leftSection oX oZ x)).comp k)).toHom p
  rw [statisticalMap_as_extend,statisticalExtend_assoc]

/-- The same strength commutes with the existing interpretation of a
partial value as zero mass on failure or a Dirac point on success. -/
theorem strength_partial (x : X) (y : WithBot Y) :
    st x ((partialToStatistical oY).toHom y) oX =
      (partialToStatistical (oX.prod oY)).toHom
        ((PartialSemanticEP.liftPair oX oY).toHom ((x : WithBot X),y)) := by
  rw [PartialSemanticEP.liftPair_eval]
  cases y with
  | bot =>
    change (statisticalMap (leftSection oX oY x)).toHom (statisticalZero oY) = statisticalZero (oX.prod oY)
    rw [statisticalMap_as_extend,statisticalExtend_zero]
  | coe y => exact strength_unit x y

/-- The multiplication square, using join as extension of the identity. -/
theorem strength_join (x : X) (p : StatisticalCarrier (statisticalSpace oY)) :
    st x ((statisticalJoin oY).toHom p) oX =
      (statisticalExtend (statisticalStrength oX oY)).toHom (st x p oX) := by
  change _ = ((statisticalExtend (statisticalStrength oX oY)).comp
    (statisticalMap (leftSection oX (statisticalSpace oY) x))).toHom p
  rw [statistical_extend_after_map]
  change ((statisticalMap (leftSection oX oY x)).comp
    (statisticalExtend (OmegaQBSHom.id (statisticalSpace oY)))).toHom p = _
  exact strength_bind x p (OmegaQBSHom.id (statisticalSpace oY))

theorem probability_strength_natural (f : OmegaQBSHom oX oU) (g : OmegaQBSHom oY oV)
    (x : X) (p : NormalizedCarrier oY) :
    (normalizedMap (productArrow f g)).toHom (ps x p oX) =
      ps (f.toHom x) ((normalizedMap g).toHom p) oU :=
  Subtype.ext (strength_natural f g x p.val)

theorem probability_strength_tensor_unit (x : X) (p : NormalizedCarrier oY) :
    (normalizedMap (omegaQbsSnd oX oY)).toHom (ps x p oX) = p :=
  Subtype.ext (strength_tensor_unit x p.val)

theorem probability_strength_tensor_assoc (x : X) (y : Y) (p : NormalizedCarrier oZ) :
    (normalizedMap (associateArrow oX oY oZ)).toHom (ps (x,y) p (oX.prod oY)) =
      ps x (ps y p oY) oX :=
  Subtype.ext (strength_tensor_assoc x y p.val)

theorem probability_strength_unit (x : X) (y : Y) :
    ps x ((normalizedUnit oY).toHom y) oX = (normalizedUnit (oX.prod oY)).toHom (x,y) :=
  Subtype.ext (strength_unit x y)

theorem probability_strength_bind (x : X) (p : NormalizedCarrier oY)
    (k : OmegaQBSHom oY (normalizedSpace oZ)) :
    ps x ((normalizedExtend k).toHom p) oX =
      (normalizedExtend ((normalizedMap (leftSection oX oZ x)).comp k)).toHom p := by
  apply Subtype.ext
  exact strength_bind x p.val ((normalizedInclusion oZ).comp k)

theorem probability_strength_join (x : X) (p : NormalizedCarrier (normalizedSpace oY)) :
    ps x ((normalizedExtend (OmegaQBSHom.id (normalizedSpace oY))).toHom p) oX =
      (normalizedExtend (normalizedStrength oX oY)).toHom (ps x p oX) := by
  apply Subtype.ext
  change _ = ((statisticalExtend ((normalizedInclusion (oX.prod oY)).comp
    (normalizedStrength oX oY))).comp
    (statisticalMap (leftSection oX (normalizedSpace oY) x))).toHom p.val
  rw [statistical_extend_after_map]
  exact strength_bind x p.val (normalizedInclusion oY)

def normalizedLeftKernelFamily (oX : OmegaQBS X) (oY : OmegaQBS Y) :
    OmegaQBSHom (normalizedSpace oY) (exp oX (normalizedSpace (oX.prod oY))) :=
  omegaQbsCurryEquiv (normalizedSpace oY) oX (normalizedSpace (oX.prod oY))
    ((normalizedStrength oX oY).comp (swapArrow (normalizedSpace oY) oX))

def normalizedRightKernelFamily (oX : OmegaQBS X) (oY : OmegaQBS Y) :
    OmegaQBSHom (normalizedSpace oX) (exp oY (normalizedSpace (oX.prod oY))) :=
  omegaQbsCurryEquiv (normalizedSpace oX) oY (normalizedSpace (oX.prod oY))
    ((normalizedMap (swapArrow oY oX)).comp
      ((normalizedStrength oY oX).comp (swapArrow (normalizedSpace oX) oY)))

theorem probability_commutes (p : NormalizedCarrier oX) (q : NormalizedCarrier oY) :
    (normalizedExtend ((normalizedLeftKernelFamily oX oY).toHom q)).toHom p =
      (normalizedExtend ((normalizedRightKernelFamily oX oY).toHom p)).toHom q :=
  Subtype.ext (statistical_commutes p.val q.val)

/-- The two Fubini arrows are genuine joint ωQBS morphisms, assembled
from the tensorial strength and the existing Kleisli extension. -/
def statisticalTensorLeft (oX : OmegaQBS X) (oY : OmegaQBS Y) :
    OmegaQBSHom ((statisticalSpace oX).prod (statisticalSpace oY))
      (statisticalSpace (oX.prod oY)) :=
  (statisticalExtend ((statisticalStrength oX oY).comp (swapArrow (statisticalSpace oY) oX))).comp
    ((statisticalStrength (statisticalSpace oY) oX).comp
      (swapArrow (statisticalSpace oX) (statisticalSpace oY)))

def statisticalTensorRight (oX : OmegaQBS X) (oY : OmegaQBS Y) :
    OmegaQBSHom ((statisticalSpace oX).prod (statisticalSpace oY))
      (statisticalSpace (oX.prod oY)) :=
  (statisticalExtend ((statisticalMap (swapArrow oY oX)).comp
    ((statisticalStrength oY oX).comp (swapArrow (statisticalSpace oX) oY)))).comp
      (statisticalStrength (statisticalSpace oX) oY)

theorem statisticalTensorLeft_eval (p : StatisticalCarrier oX) (q : StatisticalCarrier oY) :
    (statisticalTensorLeft oX oY).toHom (p,q) = sequenceLeft p q := by
  let k := (statisticalStrength oX oY).comp (swapArrow (statisticalSpace oY) oX)
  change ((statisticalExtend k).comp (statisticalMap (leftSection (statisticalSpace oY) oX q))).toHom p = _
  rw [statistical_extend_after_map]
  rfl

theorem statisticalTensorRight_eval (p : StatisticalCarrier oX) (q : StatisticalCarrier oY) :
    (statisticalTensorRight oX oY).toHom (p,q) = sequenceRight p q := by
  let k := (statisticalMap (swapArrow oY oX)).comp
    ((statisticalStrength oY oX).comp (swapArrow (statisticalSpace oX) oY))
  change ((statisticalExtend k).comp (statisticalMap (leftSection (statisticalSpace oX) oY p))).toHom q = _
  rw [statistical_extend_after_map]
  rfl

theorem statistical_tensor_commutes (oX : OmegaQBS X) (oY : OmegaQBS Y) :
    statisticalTensorLeft oX oY = statisticalTensorRight oX oY := by
  apply OmegaQBSHom.ext
  intro pq
  rcases pq with ⟨p,q⟩
  rw [statisticalTensorLeft_eval, statisticalTensorRight_eval, statistical_commutes]

def normalizedTensorLeft (oX : OmegaQBS X) (oY : OmegaQBS Y) :
    OmegaQBSHom ((normalizedSpace oX).prod (normalizedSpace oY)) (normalizedSpace (oX.prod oY)) :=
  (normalizedExtend ((normalizedStrength oX oY).comp (swapArrow (normalizedSpace oY) oX))).comp
    ((normalizedStrength (normalizedSpace oY) oX).comp (swapArrow (normalizedSpace oX) (normalizedSpace oY)))

def normalizedTensorRight (oX : OmegaQBS X) (oY : OmegaQBS Y) :
    OmegaQBSHom ((normalizedSpace oX).prod (normalizedSpace oY)) (normalizedSpace (oX.prod oY)) :=
  (normalizedExtend ((normalizedMap (swapArrow oY oX)).comp
    ((normalizedStrength oY oX).comp (swapArrow (normalizedSpace oX) oY)))).comp
      (normalizedStrength (normalizedSpace oX) oY)

theorem normalized_extend_after_map (f : OmegaQBSHom oX oY)
    (k : OmegaQBSHom oY (normalizedSpace oZ)) :
    (normalizedExtend k).comp (normalizedMap f) = normalizedExtend (k.comp f) := by
  apply OmegaQBSHom.ext
  intro p
  apply Subtype.ext
  exact congrArg (fun e => e.toHom p.val)
    (statistical_extend_after_map f ((normalizedInclusion oZ).comp k))

theorem normalizedTensorLeft_eval (p : NormalizedCarrier oX) (q : NormalizedCarrier oY) :
    (normalizedTensorLeft oX oY).toHom (p,q) =
      (normalizedExtend ((normalizedLeftKernelFamily oX oY).toHom q)).toHom p := by
  let k := (normalizedStrength oX oY).comp (swapArrow (normalizedSpace oY) oX)
  change ((normalizedExtend k).comp (normalizedMap (leftSection (normalizedSpace oY) oX q))).toHom p = _
  rw [normalized_extend_after_map]
  rfl

theorem normalizedTensorRight_eval (p : NormalizedCarrier oX) (q : NormalizedCarrier oY) :
    (normalizedTensorRight oX oY).toHom (p,q) =
      (normalizedExtend ((normalizedRightKernelFamily oX oY).toHom p)).toHom q := by
  let k := (normalizedMap (swapArrow oY oX)).comp
    ((normalizedStrength oY oX).comp (swapArrow (normalizedSpace oX) oY))
  change ((normalizedExtend k).comp (normalizedMap (leftSection (normalizedSpace oX) oY p))).toHom q = _
  rw [normalized_extend_after_map]
  rfl

theorem probability_tensor_commutes (oX : OmegaQBS X) (oY : OmegaQBS Y) :
    normalizedTensorLeft oX oY = normalizedTensorRight oX oY := by
  apply OmegaQBSHom.ext
  intro pq
  rcases pq with ⟨p,q⟩
  rw [normalizedTensorLeft_eval, normalizedTensorRight_eval, probability_commutes]

theorem probability_strength_agrees (oX : OmegaQBS X) (oY : OmegaQBS Y) :
    (normalizedInclusion (oX.prod oY)).comp (normalizedStrength oX oY) =
      (statisticalStrength oX oY).comp
        (productArrow (OmegaQBSHom.id oX) (normalizedInclusion oY)) := by
  apply OmegaQBSHom.ext
  intro a
  rfl

/-- The probability tensor is the restriction of the statistical tensor,
rather than a second implementation with different independence semantics. -/
theorem probability_tensor_agrees (oX : OmegaQBS X) (oY : OmegaQBS Y) :
    (normalizedInclusion (oX.prod oY)).comp (normalizedTensorLeft oX oY) =
      (statisticalTensorLeft oX oY).comp
        (productArrow (normalizedInclusion oX) (normalizedInclusion oY)) := by
  apply OmegaQBSHom.ext
  rintro ⟨p,q⟩
  change ((normalizedTensorLeft oX oY).toHom (p,q)).val =
    (statisticalTensorLeft oX oY).toHom (p.val,q.val)
  rw [normalizedTensorLeft_eval, statisticalTensorLeft_eval]
  rfl

end CGB.GenerativeCausalDomain.RandomizedExpectation
