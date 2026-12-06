import CGBAxioms.GenerativeCausalDomain.V4_StatisticalAveraging

/-! Candidate V4. Restrict the actual continuation Kleisli operation to the
V3 statistical object. The central new argument uses the averaging theorem on
jointly parametrized random families, and then V3 closure induction on the
outer distribution. No closure or Monad law is introduced as an assumption.
All new scripts require independent Lean compilation. -/
noncomputable section
open MeasureTheory OmegaCompletePartialOrder
open scoped Classical ENNReal
namespace CGB.GenerativeCausalDomain.RandomizedExpectation
open GeneratedOmegaQBS
local instance : OmegaCompletePartialOrder ℝ≥0∞ := scalarCPO
local instance (X : Type*) [OmegaCompletePartialOrder X] :
    OmegaCompletePartialOrder (WithBot X) := OrderedPartiality.orderedWithBotCPO X
local instance {A : Type*} [OmegaCompletePartialOrder A] (s : Set (ℝ → A)) :
    OmegaCompletePartialOrder (GeneratedOmegaQBS.Carrier s) := GeneratedOmegaQBS.carrierCPO s
local instance {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :
    OmegaCompletePartialOrder (NormalizedCarrier oX) := normalizedCPO oX

/-- Zero is a member of T, even when X itself is empty. -/
def statisticalZero {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) : StatisticalCarrier oX :=
  ⟨zeroExpectation oX, seed_mem (zeroExpectation_seed oX)⟩

theorem statisticalZero_le {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X)
    (p : StatisticalCarrier oX) : statisticalZero oX ≤ p := zeroExpectation_le oX p.val

/-- Ambient bind of a randomizable *family* and an arbitrary admissible
statistical kernel. No randomizable representation of the whole kernel is
assumed. Instead restrict the kernel to the seed plot and use V4 averaging. -/
theorem extend_statisticalSeed {X Y : Type*} [OmegaCompletePartialOrder X]
    [OmegaCompletePartialOrder Y] {oX : OmegaQBS X} {oY : OmegaQBS Y}
    (k : OmegaQBSHom oX (statisticalSpace oY))
    (a : ℝ → OmegaQBSHom (Tests oX) scalar) (ha : a ∈ statisticalSeeds oX) :
    (ExpectationCarrier.extend ((statisticalInclusion oY).comp k)).toHom ∘ a ∈
      generated (statisticalSeeds oY) := by
  obtain ⟨ar,har,rfl⟩ := ha
  let γ : ℝ → WithBot (StatisticalCarrier oY) := fun t =>
    (OrderedPartiality.mapHom k).toHom ((ar (realPairCode t).1).toHom (realPairCode t).2)
  have hγ : γ ∈ (OrderedPartiality.liftOrdered (statisticalSpace oY)).M := by
    have h1 : Measurable (fun t : ℝ => (realPairCode t).1) := measurable_fst.comp realPairCode.measurable
    have h2 : Measurable (fun t : ℝ => (realPairCode t).2) := measurable_snd.comp realPairCode.measurable
    exact (OrderedPartiality.mapHom k).map_mem (har _ _ h1 h2)
  change MeasurableSet {r : ℝ | γ r ≠ ⊥} ∧
    (Nonempty (StatisticalCarrier oY) → ∃ β ∈ (statisticalSpace oY).M,
      ∀ r : ℝ, γ r ≠ ⊥ → γ r = (β r : WithBot (StatisticalCarrier oY))) at hγ
  obtain ⟨β,hβ,hβeq⟩ := hγ.2 ⟨statisticalZero oY⟩
  let D : Set (ℝ × ℝ) := realPairCode.symm ⁻¹' {r : ℝ | γ r ≠ ⊥}
  have hD : MeasurableSet D := hγ.1.preimage realPairCode.symm.measurable
  let b : ℝ → OmegaQBSHom (Tests oY) scalar := fun r => (β r).val
  have hb : b ∈ generated (statisticalSeeds oY) := hβ
  obtain ⟨c,hc,hceq⟩ := statistical_mixGood oY b hb D hD
  have heq : (ExpectationCarrier.extend ((statisticalInclusion oY).comp k)).toHom ∘
      ((expectationHom oX).toHom ∘ ar) = c := by
    funext s
    apply OmegaQBSHom.ext
    intro w
    change expect (ar s) ((ExpectationCarrier.testPull ((statisticalInclusion oY).comp k)).toHom w) = (c s).toHom w
    rw [hceq]
    unfold expect
    apply lintegral_congr_ae
    refine Filter.Eventually.of_forall (fun r => ?_)
    have hγsr : γ (pairCode (s,r)) = (OrderedPartiality.mapHom k).toHom ((ar s).toHom r) := by
      simp [γ,pairCode]
    cases h : (ar s).toHom r with
    | bot =>
      have hbot : γ (pairCode (s,r)) = ⊥ := by rw [hγsr,h,OrderedPartiality.mapHom_bot]
      have hnot : (s,r) ∉ D := by
        change ¬ γ (pairCode (s,r)) ≠ ⊥
        simp [hbot]
      simp [integrand,h,hnot]
    | coe x =>
      have hcoe : γ (pairCode (s,r)) = (k.toHom x : WithBot (StatisticalCarrier oY)) := by
        rw [hγsr,h,OrderedPartiality.mapHom_coe]
      have hn : γ (pairCode (s,r)) ≠ ⊥ := by rw [hcoe]; simp
      have hd : (s,r) ∈ D := hn
      have hβx : β (pairCode (s,r)) = k.toHom x := by
        apply WithBot.coe_eq_coe.mp
        exact (hβeq _ hn).symm.trans hcoe
      simp only [if_pos hd,integrand,h]
      change (k.toHom x).val.toHom w = (β (pairCode (s,r))).val.toHom w
      rw [hβx]
  rw [heq]
  exact hc

/-- Statistical closure of continuation bind, at the random-family level.
This is the missing hypothesis of V3, proved rather than postulated. -/
theorem extend_statisticalGenerated {X Y : Type*} [OmegaCompletePartialOrder X]
    [OmegaCompletePartialOrder Y] {oX : OmegaQBS X} {oY : OmegaQBS Y}
    (k : OmegaQBSHom oX (statisticalSpace oY))
    {a : ℝ → OmegaQBSHom (Tests oX) scalar} (ha : a ∈ generated (statisticalSeeds oX)) :
    (ExpectationCarrier.extend ((statisticalInclusion oY).comp k)).toHom ∘ a ∈
      generated (statisticalSeeds oY) :=
  map_generated (ExpectationCarrier.extend ((statisticalInclusion oY).comp k))
    (fun _ hb => extend_statisticalSeed k _ hb) ha

/-- The real Kleisli extension of T, on the V3 carrier and random families. -/
def statisticalExtend {X Y : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    {oX : OmegaQBS X} {oY : OmegaQBS Y} (k : OmegaQBSHom oX (statisticalSpace oY)) :
    OmegaQBSHom (statisticalSpace oX) (statisticalSpace oY) where
  toHom := {
    toFun := fun p => ⟨(ExpectationCarrier.extend ((statisticalInclusion oY).comp k)).toHom p.val,
      extend_statisticalGenerated k p.property⟩
    monotone' := fun _ _ h => (ExpectationCarrier.extend ((statisticalInclusion oY).comp k)).toHom.monotone h
    map_ωSup' := by
      intro c
      apply Subtype.ext
      exact (ExpectationCarrier.extend ((statisticalInclusion oY).comp k)).toHom.map_ωSup'
        (c.map (OrderHom.Subtype.val _)) }
  map_mem h := extend_statisticalGenerated k h

theorem statisticalExtend_eval {X Y : Type*} [OmegaCompletePartialOrder X]
    [OmegaCompletePartialOrder Y] {oX : OmegaQBS X} {oY : OmegaQBS Y}
    (k : OmegaQBSHom oX (statisticalSpace oY)) (p : StatisticalCarrier oX)
    (w : OmegaQBSHom oY scalar) :
    ((statisticalExtend k).toHom p).val.toHom w =
      p.val.toHom ((ExpectationCarrier.testPull ((statisticalInclusion oY).comp k)).toHom w) := rfl

/-- The three Kleisli laws descend by the faithful inclusion into J. -/
theorem statisticalExtend_left {X Y : Type*} [OmegaCompletePartialOrder X]
    [OmegaCompletePartialOrder Y] {oX : OmegaQBS X} {oY : OmegaQBS Y}
    (k : OmegaQBSHom oX (statisticalSpace oY)) :
    (statisticalExtend k).comp (statisticalUnit oX) = k := by
  apply OmegaQBSHom.ext
  intro x
  apply Subtype.ext
  apply OmegaQBSHom.ext
  intro w
  change ((statisticalExtend k).toHom ((statisticalUnit oX).toHom x)).val.toHom w = (k.toHom x).val.toHom w
  rw [statisticalExtend_eval]
  change expect (pointRandomization oX x) _ = _
  rw [expect_point]
  rfl

theorem statisticalExtend_right {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :
    statisticalExtend (statisticalUnit oX) = OmegaQBSHom.id (statisticalSpace oX) := by
  apply OmegaQBSHom.ext
  intro p
  apply Subtype.ext
  change (ExpectationCarrier.extend ((statisticalInclusion oX).comp (statisticalUnit oX))).toHom p.val = p.val
  rw [statisticalUnit_agrees, ExpectationCarrier.extend_right]
  rfl

theorem statisticalExtend_assoc {X Y Z : Type*} [OmegaCompletePartialOrder X]
    [OmegaCompletePartialOrder Y] [OmegaCompletePartialOrder Z]
    {oX : OmegaQBS X} {oY : OmegaQBS Y} {oZ : OmegaQBS Z}
    (f : OmegaQBSHom oX (statisticalSpace oY)) (g : OmegaQBSHom oY (statisticalSpace oZ)) :
    (statisticalExtend g).comp (statisticalExtend f) = statisticalExtend ((statisticalExtend g).comp f) := by
  apply OmegaQBSHom.ext
  intro p
  apply Subtype.ext
  let F := (statisticalInclusion oY).comp f
  let G := (statisticalInclusion oZ).comp g
  have h := congrArg (fun h : OmegaQBSHom (J oX) (J oZ) => h.toHom p.val)
    (ExpectationCarrier.extend_assoc F G)
  exact h

/-- The V3 functor is the functor induced by the new Kleisli structure. -/
theorem statisticalMap_as_extend {X Y : Type*} [OmegaCompletePartialOrder X]
    [OmegaCompletePartialOrder Y] {oX : OmegaQBS X} {oY : OmegaQBS Y}
    (f : OmegaQBSHom oX oY) : statisticalMap f = statisticalExtend ((statisticalUnit oY).comp f) := by
  apply OmegaQBSHom.ext
  intro p
  apply Subtype.ext
  apply OmegaQBSHom.ext
  intro w
  change p.val.toHom ((testMap f).toHom w) =
    p.val.toHom ((ExpectationCarrier.testPull ((statisticalInclusion oY).comp ((statisticalUnit oY).comp f))).toHom w)
  apply congrArg (fun h => p.val.toHom h)
  apply OmegaQBSHom.ext
  intro x
  change w.toHom (f.toHom x) = expect (pointRandomization oY (f.toHom x)) w
  exact (expect_point oY (f.toHom x) w).symm

/-- Multiplication of the statistical object, derived from Kleisli identity. -/
def statisticalJoin {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :
    OmegaQBSHom (statisticalSpace (statisticalSpace oX)) (statisticalSpace oX) :=
  statisticalExtend (OmegaQBSHom.id (statisticalSpace oX))

/-- P is closed under T-bind by the previously verified mass equation.
No normalization operation discards probability of failure. -/
def normalizedExtend {X Y : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    {oX : OmegaQBS X} {oY : OmegaQBS Y} (k : OmegaQBSHom oX (normalizedSpace oY)) :
    OmegaQBSHom (normalizedSpace oX) (normalizedSpace oY) where
  toHom := {
    toFun := fun p => ⟨(statisticalExtend ((normalizedInclusion oY).comp k)).toHom p.val,
      extend_mass_one p.val.val ((statisticalInclusion oY).comp ((normalizedInclusion oY).comp k))
        p.property (fun x => (k.toHom x).property)⟩
    monotone' := fun _ _ h => (statisticalExtend ((normalizedInclusion oY).comp k)).toHom.monotone h
    map_ωSup' := by
      intro c
      apply Subtype.ext
      exact (statisticalExtend ((normalizedInclusion oY).comp k)).toHom.map_ωSup'
        (c.map (OrderHom.Subtype.val _)) }
  map_mem h := (statisticalExtend ((normalizedInclusion oY).comp k)).map_mem h

theorem normalizedExtend_left {X Y : Type*} [OmegaCompletePartialOrder X]
    [OmegaCompletePartialOrder Y] {oX : OmegaQBS X} {oY : OmegaQBS Y}
    (k : OmegaQBSHom oX (normalizedSpace oY)) :
    (normalizedExtend k).comp (normalizedUnit oX) = k := by
  apply OmegaQBSHom.ext
  intro x
  apply Subtype.ext
  exact congrArg (fun h : OmegaQBSHom oX (statisticalSpace oY) => h.toHom x)
    (statisticalExtend_left ((normalizedInclusion oY).comp k))

theorem normalizedExtend_right {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :
    normalizedExtend (normalizedUnit oX) = OmegaQBSHom.id (normalizedSpace oX) := by
  apply OmegaQBSHom.ext
  intro p
  apply Subtype.ext
  change (statisticalExtend ((normalizedInclusion oX).comp (normalizedUnit oX))).toHom p.val = p.val
  rw [normalizedUnit_agrees,statisticalExtend_right]
  rfl

theorem normalizedExtend_assoc {X Y Z : Type*} [OmegaCompletePartialOrder X]
    [OmegaCompletePartialOrder Y] [OmegaCompletePartialOrder Z]
    {oX : OmegaQBS X} {oY : OmegaQBS Y} {oZ : OmegaQBS Z}
    (f : OmegaQBSHom oX (normalizedSpace oY)) (g : OmegaQBSHom oY (normalizedSpace oZ)) :
    (normalizedExtend g).comp (normalizedExtend f) = normalizedExtend ((normalizedExtend g).comp f) := by
  apply OmegaQBSHom.ext
  intro p
  apply Subtype.ext
  exact congrArg (fun h : OmegaQBSHom (statisticalSpace oX) (statisticalSpace oZ) => h.toHom p.val)
    (statisticalExtend_assoc ((normalizedInclusion oY).comp f) ((normalizedInclusion oZ).comp g))

theorem normalizedMap_as_extend {X Y : Type*} [OmegaCompletePartialOrder X]
    [OmegaCompletePartialOrder Y] {oX : OmegaQBS X} {oY : OmegaQBS Y}
    (f : OmegaQBSHom oX oY) : normalizedMap f = normalizedExtend ((normalizedUnit oY).comp f) := by
  apply OmegaQBSHom.ext
  intro p
  apply Subtype.ext
  have h := congrArg (fun k : OmegaQBSHom (statisticalSpace oX) (statisticalSpace oY) => k.toHom p.val)
    (statisticalMap_as_extend f)
  exact h

/-- Deterministic partiality embeds into T by assigning failure zero mass,
and each defined value its Dirac measure. -/
def partialToStatistical {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :
    OmegaQBSHom (OrderedPartiality.liftOrdered oX) (statisticalSpace oX) :=
  let k := statisticalUnit oX
  let lift := OrderedPartiality.mapHom k
  -- Collapse the added bottom of T X into its already existing zero element.
  let collapse : OmegaQBSHom (OrderedPartiality.liftOrdered (statisticalSpace oX)) (statisticalSpace oX) := {
    toHom := {
      toFun := WithBot.recBotCoe (statisticalZero oX) id
      monotone' := by
        intro a b hab
        cases a with
        | bot => exact statisticalZero_le oX _
        | coe a =>
          cases b with
          | bot => exact False.elim (WithBot.coe_ne_bot (WithBot.le_bot_iff.mp hab))
          | coe b => exact WithBot.coe_le_coe.mp hab
      map_ωSup' := by
        intro c
        let f : WithBot (StatisticalCarrier oX) → StatisticalCarrier oX := WithBot.recBotCoe (statisticalZero oX) id
        let F : WithBot (StatisticalCarrier oX) →o StatisticalCarrier oX := ⟨f, by
          intro a b hab
          cases a with
          | bot => exact statisticalZero_le oX _
          | coe a => cases b with
            | bot => exact (WithBot.coe_ne_bot (WithBot.le_bot_iff.mp hab)).elim
            | coe b => exact WithBot.coe_le_coe.mp hab⟩
        change f (ωSup c) = ωSup (c.map F)
        have adj (a : WithBot (StatisticalCarrier oX)) (b : StatisticalCarrier oX) :
            f a ≤ b ↔ a ≤ (b : WithBot (StatisticalCarrier oX)) := by
          cases a with
          | bot => simp [f,statisticalZero_le]
          | coe a => simp [f]
        apply le_antisymm
        · apply (adj _ _).2
          apply ωSup_le
          intro n
          exact (adj _ _).1 (le_ωSup (c.map F) n)
        · apply ωSup_le
          intro n
          apply (adj _ _).2
          exact (le_ωSup c n).trans ((adj _ _).1 le_rfl) }
    map_mem := by
      intro a ha
      change MeasurableSet {r : ℝ | a r ≠ ⊥} ∧
        (Nonempty (StatisticalCarrier oX) → ∃ β ∈ (statisticalSpace oX).M,
          ∀ r : ℝ, a r ≠ ⊥ → a r = (β r : WithBot (StatisticalCarrier oX))) at ha
      obtain ⟨β,hβ,he⟩ := ha.2 ⟨statisticalZero oX⟩
      have hfun : (fun r => WithBot.recBotCoe (statisticalZero oX) id (a r)) =
          splice {r | a r ≠ ⊥} β (fun _ => statisticalZero oX) := by
        funext r
        by_cases hr : a r = ⊥
        · simp [splice,hr]
        · simp [splice,hr,he r hr]
      change (fun r => WithBot.recBotCoe (statisticalZero oX) id (a r)) ∈ (statisticalSpace oX).M
      rw [hfun]
      exact qbs_splice (statisticalSpace oX).toQBS _ ha.1 hβ ((statisticalSpace oX).const _) }
  collapse.comp lift

@[simp] theorem partialToStatistical_bot {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :
    (partialToStatistical oX).toHom ⊥ = statisticalZero oX := rfl

@[simp] theorem partialToStatistical_pure {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) (x : X) :
    (partialToStatistical oX).toHom (x : WithBot X) = (statisticalUnit oX).toHom x := rfl


/-- A failed outer computation cannot acquire mass by continuation. -/
theorem statisticalExtend_zero {X Y : Type*} [OmegaCompletePartialOrder X]
    [OmegaCompletePartialOrder Y] {oX : OmegaQBS X} {oY : OmegaQBS Y}
    (k : OmegaQBSHom oX (statisticalSpace oY)) :
    (statisticalExtend k).toHom (statisticalZero oX) = statisticalZero oY := by
  apply Subtype.ext
  apply OmegaQBSHom.ext
  intro w
  rw [statisticalExtend_eval]
  change (zeroExpectation oX).toHom _ = (zeroExpectation oY).toHom w
  rw [zeroExpectation_eval,zeroExpectation_eval]

/-- The map from deterministic ordered partiality into T respects Kleisli
composition. The partiality effect is therefore not a second incompatible
notion of failed computation. -/
theorem partialToStatistical_bind {X Y : Type*} [OmegaCompletePartialOrder X]
    [OmegaCompletePartialOrder Y] {oX : OmegaQBS X} {oY : OmegaQBS Y}
    (f : OmegaQBSHom oX (OrderedPartiality.liftOrdered oY)) (p : WithBot X) :
    (partialToStatistical oY).toHom ((OrderedPartiality.bindHom f).toHom p) =
      (statisticalExtend ((partialToStatistical oY).comp f)).toHom
        ((partialToStatistical oX).toHom p) := by
  cases p with
  | bot =>
    change statisticalZero oY =
      (statisticalExtend ((partialToStatistical oY).comp f)).toHom (statisticalZero oX)
    exact (statisticalExtend_zero _).symm
  | coe x =>
    change (partialToStatistical oY).toHom (f.toHom x) =
      (statisticalExtend ((partialToStatistical oY).comp f)).toHom ((statisticalUnit oX).toHom x)
    exact (congrArg (fun h : OmegaQBSHom oX (statisticalSpace oY) => h.toHom x)
      (statisticalExtend_left ((partialToStatistical oY).comp f))).symm

/-- Extend T to partial arrows without normalizing away failed projections.
This is required when constructing EP towers in the partial-map category. -/
def statisticalPartialMap {X Y : Type*} [OmegaCompletePartialOrder X]
    [OmegaCompletePartialOrder Y] {oX : OmegaQBS X} {oY : OmegaQBS Y}
    (f : OmegaQBSHom oX (OrderedPartiality.liftOrdered oY)) :
    OmegaQBSHom (statisticalSpace oX) (statisticalSpace oY) :=
  statisticalExtend ((partialToStatistical oY).comp f)

theorem statisticalPartialMap_total {X Y : Type*} [OmegaCompletePartialOrder X]
    [OmegaCompletePartialOrder Y] {oX : OmegaQBS X} {oY : OmegaQBS Y}
    (f : OmegaQBSHom oX oY) :
    statisticalPartialMap ((OrderedPartiality.pureHom oY).comp f) = statisticalMap f := by
  rw [statisticalMap_as_extend]
  unfold statisticalPartialMap
  congr 1

theorem statisticalPartialMap_comp {X Y Z : Type*} [OmegaCompletePartialOrder X]
    [OmegaCompletePartialOrder Y] [OmegaCompletePartialOrder Z]
    {oX : OmegaQBS X} {oY : OmegaQBS Y} {oZ : OmegaQBS Z}
    (f : OmegaQBSHom oX (OrderedPartiality.liftOrdered oY))
    (g : OmegaQBSHom oY (OrderedPartiality.liftOrdered oZ)) :
    statisticalPartialMap ((OrderedPartiality.bindHom g).comp f) =
      (statisticalPartialMap g).comp (statisticalPartialMap f) := by
  unfold statisticalPartialMap
  rw [statisticalExtend_assoc]
  congr 1
  apply OmegaQBSHom.ext
  intro x
  exact partialToStatistical_bind g (f.toHom x)


/-- Continuation selection is itself locally monotone on statistical kernels. -/
theorem statisticalExtend_mono {X Y : Type*} [OmegaCompletePartialOrder X]
    [OmegaCompletePartialOrder Y] {oX : OmegaQBS X} {oY : OmegaQBS Y}
    {f g : OmegaQBSHom oX (statisticalSpace oY)} (h : f ≤ g) :
    statisticalExtend f ≤ statisticalExtend g := by
  intro p w
  change p.val.toHom ((ExpectationCarrier.testPull ((statisticalInclusion oY).comp f)).toHom w) ≤
    p.val.toHom ((ExpectationCarrier.testPull ((statisticalInclusion oY).comp g)).toHom w)
  apply p.val.toHom.monotone
  intro x
  exact h x w

/-- Local omega-continuity in the kernel, not only in the outer measure. -/
theorem statisticalExtend_ωSup {X Y : Type*} [OmegaCompletePartialOrder X]
    [OmegaCompletePartialOrder Y] {oX : OmegaQBS X} {oY : OmegaQBS Y}
    (c : Chain (OmegaQBSHom oX (statisticalSpace oY))) :
    statisticalExtend (ωSup c) = ωSup (c.map ⟨statisticalExtend,fun _ _ h => statisticalExtend_mono h⟩) := by
  apply OmegaQBSHom.ext
  intro p
  apply Subtype.ext
  apply OmegaQBSHom.ext
  intro w
  let t : Chain (OmegaQBSHom oX scalar) :=
    ⟨fun n => (ExpectationCarrier.testPull ((statisticalInclusion oY).comp (c n))).toHom w,
      fun i j hij x => c.monotone hij x w⟩
  have ht : (ExpectationCarrier.testPull ((statisticalInclusion oY).comp (ωSup c))).toHom w = ωSup t := by
    apply OmegaQBSHom.ext
    intro x
    rfl
  change p.val.toHom ((ExpectationCarrier.testPull ((statisticalInclusion oY).comp (ωSup c))).toHom w) =
    ωSup (t.map p.val.toHom.toOrderHom)
  rw [ht]
  exact p.val.toHom.map_ωSup' t

/-- The effectful extension on partial maps preserves the information order. -/
theorem statisticalPartialMap_mono {X Y : Type*} [OmegaCompletePartialOrder X]
    [OmegaCompletePartialOrder Y] {oX : OmegaQBS X} {oY : OmegaQBS Y}
    {f g : OmegaQBSHom oX (OrderedPartiality.liftOrdered oY)} (h : f ≤ g) :
    statisticalPartialMap f ≤ statisticalPartialMap g := by
  apply statisticalExtend_mono
  intro x
  exact (partialToStatistical oY).toHom.monotone (h x)

/-- Local continuity also holds for partial arrows. This is the form needed
for recursive mixed-variance functors in the partial-map category. -/
theorem statisticalPartialMap_ωSup {X Y : Type*} [OmegaCompletePartialOrder X]
    [OmegaCompletePartialOrder Y] {oX : OmegaQBS X} {oY : OmegaQBS Y}
    (c : Chain (OmegaQBSHom oX (OrderedPartiality.liftOrdered oY))) :
    statisticalPartialMap (ωSup c) = ωSup (c.map ⟨statisticalPartialMap,fun _ _ h => statisticalPartialMap_mono h⟩) := by
  let d : Chain (OmegaQBSHom oX (statisticalSpace oY)) :=
    c.map ⟨fun f => (partialToStatistical oY).comp f,
      fun _ _ h x => (partialToStatistical oY).toHom.monotone (h x)⟩
  have h : (partialToStatistical oY).comp (ωSup c) = ωSup d := by
    apply OmegaQBSHom.ext
    intro x
    let t : Chain (WithBot Y) := ⟨fun n => (c n).toHom x,fun _ _ h => c.monotone h x⟩
    exact (partialToStatistical oY).toHom.map_ωSup' t
  unfold statisticalPartialMap
  rw [h,statisticalExtend_ωSup]
  rfl

end CGB.GenerativeCausalDomain.RandomizedExpectation
