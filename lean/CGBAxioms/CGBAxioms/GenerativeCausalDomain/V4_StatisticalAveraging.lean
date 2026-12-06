import CGBAxioms.GenerativeCausalDomain.V4_FiniteSeedTransport

/-! Candidate V4: parametric integration of *generated random families*, not
only pointwise randomizable measures. The seed case uses finite-measure
transport; the general case uses plot density and monotone convergence. -/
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

/-- Every admissible curve is an actual morphism from the discrete-order seed. -/
def seedHomOfPlot {A : Type*} [OmegaCompletePartialOrder A] (oA : OmegaQBS A)
    (a : ℝ → A) (ha : a ∈ oA.M) : OmegaQBSHom seed oA where
  toHom := {
    toFun := a
    monotone' := by
      intro x y h
      change x = y at h
      rw [h]
    map_ωSup' := by
      intro c
      have h0 : ωSup c = c 0 := rfl
      have hc : ∀ n, c n = c 0 := fun n => (c.monotone (Nat.zero_le n)).symm
      rw [h0]
      apply le_antisymm
      · let d : Chain A := ⟨fun n => a (c n), fun i j hij => by change a (c i) ≤ a (c j); rw [hc i, hc j]⟩
        change a (c 0) ≤ ωSup d
        exact le_ωSup d 0
      · apply ωSup_le
        intro n
        change a (c n) ≤ a (c 0)
        rw [hc n] }
  map_mem {α} hα := oA.reparam ha (show @Measurable ℝ ℝ _ _ α from hα)

/-- A jointly admissible two-real-parameter family may be curried to a plot
in the already constructed randomization exponential. -/
def randomizationPlotOfJoint {Y : Type*} [OmegaCompletePartialOrder Y] (oY : OmegaQBS Y)
    (u : ℝ → ℝ → WithBot Y)
    (hu : ∀ (φ ψ : ℝ → ℝ), Measurable φ → Measurable ψ →
      (fun r => u (φ r) (ψ r)) ∈ (OrderedPartiality.liftOrdered oY).M) :
    ℝ → OmegaQBSHom seed (OrderedPartiality.liftOrdered oY) :=
  fun s => seedHomOfPlot (OrderedPartiality.liftOrdered oY) (u s)
    (hu (fun _ => s) id measurable_const measurable_id)

theorem randomizationPlotOfJoint_mem {Y : Type*} [OmegaCompletePartialOrder Y] (oY : OmegaQBS Y)
    (u : ℝ → ℝ → WithBot Y)
    (hu : ∀ (φ ψ : ℝ → ℝ), Measurable φ → Measurable ψ →
      (fun r => u (φ r) (ψ r)) ∈ (OrderedPartiality.liftOrdered oY).M) :
    randomizationPlotOfJoint oY u hu ∈ (randomizationSpace oY).M := by
  intro φ ψ hφ hψ
  exact hu φ ψ hφ (show @Measurable ℝ ℝ _ _ ψ from hψ)

abbrev pairCode (p : ℝ × ℝ) : ℝ := realPairCode.symm p

private def seedMixIntegrand {Y : Type*} [OmegaCompletePartialOrder Y] {oY : OmegaQBS Y}
    (a : ℝ → OmegaQBSHom seed (OrderedPartiality.liftOrdered oY))
    (D : Set (ℝ × ℝ)) (s : ℝ) (w : OmegaQBSHom oY scalar) (z : ℝ × ℝ) : ℝ≥0∞ :=
  if (s,z.1) ∈ D then integrand (a (pairCode (s,z.1))) w z.2 else 0

private theorem seedMixIntegrand_measurable {Y : Type*} [OmegaCompletePartialOrder Y] {oY : OmegaQBS Y}
    {a : ℝ → OmegaQBSHom seed (OrderedPartiality.liftOrdered oY)}
    (ha : a ∈ (randomizationSpace oY).M) (D : Set (ℝ × ℝ)) (hD : MeasurableSet D)
    (s : ℝ) (w : OmegaQBSHom oY scalar) : Measurable (seedMixIntegrand a D s w) := by
  have hpair : Measurable (fun r : ℝ => (s,r)) := measurable_const.prodMk measurable_id
  have hc : Measurable (fun r : ℝ => pairCode (s,r)) := realPairCode.symm.measurable.comp hpair
  have hfam : (fun r => a (pairCode (s,r))) ∈ (randomizationSpace oY).M :=
    (randomizationSpace oY).reparam ha hc
  have hH := family_integrand_measurable hfam ((Tests oY).const w)
  have hmask : MeasurableSet {z : ℝ × ℝ | (s,z.1) ∈ D} :=
    hD.preimage (measurable_const.prodMk measurable_fst)
  exact Measurable.ite hmask hH measurable_const

/-- A finite measure on two independent seeds can be transported into one
restricted real seed, including an arbitrary measurable outer evidence mask.
This proves a *random family* seed statement, not just existence at each s. -/
theorem finiteSeedMix {Y : Type*} [OmegaCompletePartialOrder Y] (oY : OmegaQBS Y)
    (a : ℝ → OmegaQBSHom seed (OrderedPartiality.liftOrdered oY))
    (ha : a ∈ (randomizationSpace oY).M)
    (D : Set (ℝ × ℝ)) (hD : MeasurableSet D) (μ : Measure (ℝ × ℝ))
    (hfin : μ Set.univ ≠ ∞) :
    ∃ b ∈ statisticalSeeds oY, ∀ s w,
      (b s).toHom w = ∫⁻ z, seedMixIntegrand a D s w z ∂μ := by
  obtain ⟨g,S,hg,hS,hmap⟩ := finiteMeasure_realSeed μ hfin
  let u : ℝ → ℝ → WithBot Y := fun s r =>
    if r ∈ S ∧ (s,(g r).1) ∈ D then (a (pairCode (s,(g r).1))).toHom (g r).2 else ⊥
  have hu : ∀ (φ ψ : ℝ → ℝ), Measurable φ → Measurable ψ →
      (fun r => u (φ r) (ψ r)) ∈ (OrderedPartiality.liftOrdered oY).M := by
    intro φ ψ hφ hψ
    have h1 : Measurable (fun r => (g (ψ r)).1) := measurable_fst.comp (hg.comp hψ)
    have h2 : Measurable (fun r => (g (ψ r)).2) := measurable_snd.comp (hg.comp hψ)
    have hpair : Measurable (fun r => (φ r,(g (ψ r)).1)) := hφ.prodMk h1
    have hc : Measurable (fun r => pairCode (φ r,(g (ψ r)).1)) := realPairCode.symm.measurable.comp hpair
    have hm := ha _ _ hc h2
    let E : Set ℝ := {r | ψ r ∈ S ∧ (φ r,(g (ψ r)).1) ∈ D}
    have hE : MeasurableSet E := (hS.preimage hψ).inter (hD.preimage hpair)
    have heq : (fun r => u (φ r) (ψ r)) =
        splice E (fun r => (a (pairCode (φ r,(g (ψ r)).1))).toHom (g (ψ r)).2) (fun _ => ⊥) := by
      funext r
      by_cases h : ψ r ∈ S ∧ (φ r,(g (ψ r)).1) ∈ D <;> simp [u, splice, E, h]
    rw [heq]
    exact qbs_splice (OrderedPartiality.liftOrdered oY).toQBS E hE hm
      ((OrderedPartiality.liftOrdered oY).const ⊥)
  let bR := randomizationPlotOfJoint oY u hu
  refine ⟨(expectationHom oY).toHom ∘ bR, ⟨bR,randomizationPlotOfJoint_mem oY u hu,rfl⟩, ?_⟩
  intro s w
  let H := seedMixIntegrand a D s w
  have hH : Measurable H := seedMixIntegrand_measurable ha D hD s w
  have he : integrand (bR s) w = S.indicator (H ∘ g) := by
    funext r
    change WithBot.recBotCoe (C := fun _ => ℝ≥0∞) 0 (fun x => w.toHom x) (u s r) = _
    by_cases hr : r ∈ S <;> by_cases hd : (s,(g r).1) ∈ D <;>
      simp [u,integrand,H,seedMixIntegrand,hr,hd,Function.comp_def]
  change (∫⁻ r : ℝ, integrand (bR s) w r) = ∫⁻ z, H z ∂μ
  rw [he, lintegral_indicator hS]
  change (∫⁻ r, H (g r) ∂(volume.restrict S)) = _
  rw [← lintegral_map hH hg, hmap]

/-- Arbitrary measurable evidence mask on a jointly parametrized statistical
plot. The result must be a *single generated family* across all s. -/
def MixGood {Y : Type*} [OmegaCompletePartialOrder Y] (oY : OmegaQBS Y)
    (a : ℝ → OmegaQBSHom (Tests oY) scalar) : Prop :=
  ∀ D : Set (ℝ × ℝ), MeasurableSet D →
    ∃ b ∈ generated (statisticalSeeds oY), ∀ s (w : OmegaQBSHom oY scalar),
      (b s).toHom w = ∫⁻ r : ℝ, if (s,r) ∈ D then (a (pairCode (s,r))).toHom w else 0

/-- The seed case uses finite restrictions of Lebesgue product measure, so
no unproved global splitting map is introduced. -/
theorem seed_mixGood {Y : Type*} [OmegaCompletePartialOrder Y] (oY : OmegaQBS Y)
    (a : ℝ → OmegaQBSHom (Tests oY) scalar) (ha : a ∈ statisticalSeeds oY) : MixGood oY a := by
  obtain ⟨ar, har, rfl⟩ := ha
  intro D hD
  let μ : Measure (ℝ × ℝ) := (volume : Measure ℝ).prod volume
  have hex : ∀ n : ℕ, ∃ b ∈ statisticalSeeds oY, ∀ s w,
      (b s).toHom w = ∫⁻ z in spanningSets μ n, seedMixIntegrand ar D s w z ∂μ := by
    intro n
    have hfin : (μ.restrict (spanningSets μ n)) Set.univ ≠ ∞ := by
      rw [Measure.restrict_apply_univ]
      exact ne_of_lt (measure_spanningSets_lt_top μ n)
    exact finiteSeedMix oY ar har D hD _ hfin
  choose b hb he using hex
  have hm : ∀ s, Monotone (fun n => b n s) := by
    intro s i j hij w
    change (b i s).toHom w ≤ (b j s).toHom w
    rw [he i,he j]
    exact lintegral_mono_set (monotone_spanningSets μ hij)
  refine ⟨fun s => ωSup (⟨fun n => b n s, hm s⟩ : Chain _),
    (closed _).sup b hm (fun n => seed_mem (hb n)), ?_⟩
  intro s w
  let H := seedMixIntegrand ar D s w
  have hH : Measurable H := seedMixIntegrand_measurable har D hD s w
  change (⨆ n : ℕ, (b n s).toHom w) = _
  simp_rw [he]
  change (⨆ n : ℕ, ∫⁻ z in spanningSets μ n, H z ∂μ) = _
  rw [lintegral_spanningSup μ hH]
  change (∫⁻ z, H z ∂(volume : Measure ℝ).prod volume) = _
  rw [lintegral_prod H hH.aemeasurable]
  apply lintegral_congr_ae
  refine Filter.Eventually.of_forall (fun r => ?_)
  by_cases hr : (s,r) ∈ D <;> simp [H, seedMixIntegrand, hr, expect, Function.comp_def, expectationHom_eval]

/-- Joint parametric integration is preserved by the pointwise omega closure.
Admissibility is carried along so every monotone convergence use is justified. -/
theorem statistical_mixGood {Y : Type*} [OmegaCompletePartialOrder Y] (oY : OmegaQBS Y)
    (a : ℝ → OmegaQBSHom (Tests oY) scalar) (ha : a ∈ generated (statisticalSeeds oY)) : MixGood oY a := by
  rw [statisticalPlot_density] at ha
  let U : Set (ℝ → OmegaQBSHom (Tests oY) scalar) := {b | b ∈ (J oY).M ∧ MixGood oY b}
  have hU : SupClosed U := by
    intro c hm hc
    refine ⟨(J oY).ωSup_closed c hm (fun n => (hc n).1), ?_⟩
    intro D hD
    choose b hb he using fun n => (hc n).2 D hD
    have hmono : ∀ s, Monotone (fun n => b n s) := by
      intro s i j hij w
      change (b i s).toHom w ≤ (b j s).toHom w
      rw [he i,he j]
      apply lintegral_mono
      intro r
      by_cases hr : (s,r) ∈ D
      · simpa [hr] using hm (pairCode (s,r)) hij w
      · simp [hr]
    refine ⟨fun s => ωSup (⟨fun n => b n s,hmono s⟩ : Chain _),
      (closed _).sup b hmono hb, ?_⟩
    intro s w
    let f : ℕ → ℝ → ℝ≥0∞ := fun n r => if (s,r) ∈ D then (c n (pairCode (s,r))).toHom w else 0
    have hfm : ∀ n, Measurable (f n) := by
      intro n
      have hpair : Measurable (fun r : ℝ => (s,r)) := measurable_const.prodMk measurable_id
      have hcode : Measurable (fun r : ℝ => pairCode (s,r)) := realPairCode.symm.measurable.comp hpair
      have heval := (hc n).1 _ _ hcode ((Tests oY).const w)
      exact Measurable.ite (hD.preimage hpair)
        (show Measurable (fun r => (c n (pairCode (s,r))).toHom w) from heval) measurable_const
    have hfmono : Monotone f := by
      intro i j hij r
      by_cases hr : (s,r) ∈ D
      · simpa [f,hr] using hm (pairCode (s,r)) hij w
      · simp [f,hr]
    have heq : (fun r => ⨆ n : ℕ, f n r) = fun r =>
        if (s,r) ∈ D then (ωSup (⟨fun n => c n (pairCode (s,r)),hm _⟩ : Chain _)).toHom w else 0 := by
      funext r
      by_cases hr : (s,r) ∈ D
      · simp only [f,if_pos hr]
        rfl
      · simp [f,hr]
    change (⨆ n : ℕ, (b n s).toHom w) = _
    simp_rw [he]
    change (⨆ n : ℕ, ∫⁻ r, f n r) = _
    rw [← lintegral_iSup hfm hfmono,heq]
  have hs : statisticalSeeds oY ⊆ U := fun b hb =>
    ⟨imageSeed_admissible (expectationHom oY) hb, seed_mixGood oY b hb⟩
  exact (ha U hU hs).2

end CGB.GenerativeCausalDomain.RandomizedExpectation
