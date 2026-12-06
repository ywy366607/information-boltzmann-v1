import CGBAxioms.GenerativeCausalDomain.V3_StatisticalFunctor

/-! Candidate V4. Close the distinction between the V3 generated random families
and their pointwise omega-chain closure. The bottom plot allows countable gluing
to be recovered from finite gluing and chain suprema. No probability-bind axiom. -/
noncomputable section
open scoped Classical ENNReal
open OmegaCompletePartialOrder MeasureTheory
namespace CGB.GenerativeCausalDomain

namespace GeneratedOmegaQBS
variable {A : Type*} [OmegaCompletePartialOrder A]

/-- The least closure under pointwise omega-chain suprema alone. -/
def SupClosed (S : Set (ℝ → A)) : Prop :=
  ∀ (c : ℕ → ℝ → A) (hm : ∀ r, Monotone (fun n => c n r)),
    (∀ n, c n ∈ S) → (fun r => ωSup (⟨fun n => c n r, hm r⟩ : Chain A)) ∈ S

def omegaGenerated (seed : Set (ℝ → A)) : Set (ℝ → A) :=
  {a | ∀ S : Set (ℝ → A), SupClosed S → seed ⊆ S → a ∈ S}

theorem omegaSeed {seed : Set (ℝ → A)} {a : ℝ → A} (ha : a ∈ seed) :
    a ∈ omegaGenerated seed := fun _ _ hs => hs ha

theorem omegaClosed (seed : Set (ℝ → A)) : SupClosed (omegaGenerated seed) :=
  fun c hm hc S hs hseed => hs c hm (fun n => hc n S hs hseed)

theorem omega_subset_generated (seed : Set (ℝ → A)) :
    omegaGenerated seed ⊆ generated seed :=
  fun _ ha => ha _ (closed seed).sup (fun _ hb => seed_mem hb)

theorem omegaGenerated_ambient (oA : OmegaQBS A) {seed : Set (ℝ → A)}
    (hs : seed ⊆ oA.M) {a : ℝ → A} (ha : a ∈ omegaGenerated seed) : a ∈ oA.M :=
  ha _ oA.ωSup_closed hs

def splice (D : Set ℝ) (a b : ℝ → A) : ℝ → A := fun r => if r ∈ D then a r else b r

/-- Countable gluing entails binary measurable splicing. -/
theorem qbs_splice (qA : QBS A) (D : Set ℝ) (hD : MeasurableSet D)
    {a b : ℝ → A} (ha : a ∈ qA.M) (hb : b ∈ qA.M) : splice D a b ∈ qA.M := by
  let P : ℝ → ℕ := fun r => if r ∈ D then 0 else 1
  let c : ℕ → ℝ → A := fun n => if n = 0 then a else b
  have hP : Measurable P := Measurable.ite hD measurable_const measurable_const
  have hc : ∀ n, c n ∈ qA.M := by
    intro n
    by_cases hn : n = 0 <;> simp [c, hn, ha, hb]
  have he : splice D a b = fun r => c (P r) r := by
    funext r
    by_cases hr : r ∈ D <;> simp [splice, P, c, hr]
  rw [he]
  exact qA.glue hP hc

/-- Separate omega-continuity of splicing in either argument. -/
private theorem splice_sup_left (D : Set ℝ) (c : ℕ → ℝ → A) (b : ℝ → A)
    (hm : ∀ r, Monotone (fun n => c n r)) :
    ∃ (hm' : ∀ r, Monotone (fun n => splice D (c n) b r)),
      splice D (fun r => ωSup (⟨fun n => c n r, hm r⟩ : Chain A)) b =
        fun r => ωSup (⟨fun n => splice D (c n) b r, hm' r⟩ : Chain A) := by
  refine ⟨fun r i j hij => ?_, ?_⟩
  · by_cases hr : r ∈ D
    · simpa [splice, hr] using hm r hij
    · simp [splice, hr]
  · funext r
    by_cases hr : r ∈ D
    · simp only [splice, if_pos hr]
    · simp only [splice, if_neg hr]
      let d : Chain A := ⟨fun _ => b r, fun _ _ _ => le_rfl⟩
      change b r = ωSup d
      exact le_antisymm (le_ωSup d 0) (ωSup_le d _ (fun _ => le_rfl))

private theorem splice_sup_right (D : Set ℝ) (a : ℝ → A) (c : ℕ → ℝ → A)
    (hm : ∀ r, Monotone (fun n => c n r)) :
    ∃ (hm' : ∀ r, Monotone (fun n => splice D a (c n) r)),
      splice D a (fun r => ωSup (⟨fun n => c n r, hm r⟩ : Chain A)) =
        fun r => ωSup (⟨fun n => splice D a (c n) r, hm' r⟩ : Chain A) := by
  refine ⟨fun r i j hij => ?_, ?_⟩
  · by_cases hr : r ∈ D
    · simp [splice, hr]
    · simpa [splice, hr] using hm r hij
  · funext r
    by_cases hr : r ∈ D
    · simp only [splice, if_pos hr]
      let d : Chain A := ⟨fun _ => a r, fun _ _ _ => le_rfl⟩
      change a r = ωSup d
      exact le_antisymm (le_ωSup d 0) (ωSup_le d _ (fun _ => le_rfl))
    · simp only [splice, if_neg hr]

/-- A two-stage closure induction; no enumeration of generated curves. -/
theorem omega_splice {seed : Set (ℝ → A)} (D : Set ℝ)
    (hs : ∀ a ∈ seed, ∀ b ∈ seed, splice D a b ∈ seed)
    {a b : ℝ → A} (ha : a ∈ omegaGenerated seed) (hb : b ∈ omegaGenerated seed) :
    splice D a b ∈ omegaGenerated seed := by
  let V : Set (ℝ → A) := {a' | ∀ b' ∈ omegaGenerated seed, splice D a' b' ∈ omegaGenerated seed}
  have hv : SupClosed V := by
    intro c hm hc b' hb'
    obtain ⟨hm', he⟩ := splice_sup_left D c b' hm
    rw [he]
    exact omegaClosed seed _ hm' (fun n => hc n b' hb')
  have hseed : seed ⊆ V := by
    intro a' ha' b' hb'
    let U : Set (ℝ → A) := {b'' | splice D a' b'' ∈ omegaGenerated seed}
    have hu : SupClosed U := by
      intro c hm hc
      change splice D a' (fun r => ωSup (⟨fun n => c n r, hm r⟩ : Chain A)) ∈ omegaGenerated seed
      obtain ⟨hm', he⟩ := splice_sup_right D a' c hm
      rw [he]
      exact omegaClosed seed _ hm' hc
    exact hb' U hu (fun b'' h => omegaSeed (hs a' ha' b'' h))
  exact ha V hv hseed b hb

/-- Measurable reparameterization preserves the omega-only closure. -/
theorem omega_reparam {seed : Set (ℝ → A)} {φ : ℝ → ℝ}
    (hs : ∀ a ∈ seed, a ∘ φ ∈ seed) {a : ℝ → A} (ha : a ∈ omegaGenerated seed) :
    a ∘ φ ∈ omegaGenerated seed := by
  let V : Set (ℝ → A) := {a' | a' ∘ φ ∈ omegaGenerated seed}
  have hv : SupClosed V := by
    intro c hm hc
    change (fun r => ωSup (⟨fun n => c n (φ r), hm (φ r)⟩ : Chain A)) ∈ omegaGenerated seed
    exact omegaClosed seed (fun n r => c n (φ r)) (fun r => hm (φ r)) hc
  exact ha V hv (fun _ h => omegaSeed (hs _ h))

/-- Finite splicing followed by a monotone limit recovers a countable partition.
The least point is used only as a placeholder outside the first n pieces. -/
theorem omega_glue {seed : Set (ℝ → A)} (z : A) (hz : ∀ x : A, z ≤ x)
    (hzseed : (fun _ : ℝ => z) ∈ seed)
    (hs : ∀ D : Set ℝ, MeasurableSet D → ∀ a ∈ seed, ∀ b ∈ seed, splice D a b ∈ seed)
    {P : ℝ → ℕ} (hP : Measurable P) {a : ℕ → ℝ → A}
    (ha : ∀ n, a n ∈ omegaGenerated seed) : (fun r => a (P r) r) ∈ omegaGenerated seed := by
  let c : ℕ → ℝ → A := fun n r => if P r < n then a (P r) r else z
  have hc : ∀ n, c n ∈ omegaGenerated seed := by
    intro n
    induction n with
    | zero => simpa [c] using omegaSeed hzseed
    | succ n ih =>
      let D := P ⁻¹' ({n} : Set ℕ)
      have hD : MeasurableSet D := hP (measurableSet_singleton n)
      have he : c (n+1) = splice D (a n) (c n) := by
        funext r
        by_cases h : P r = n
        · simp [c, splice, D, h]
        · have hh : P r < n+1 ↔ P r < n := by omega
          simp [c, splice, D, h, hh]
      rw [he]
      exact omega_splice D (hs D hD) (ha n) ih
  have hm : ∀ r, Monotone (fun n => c n r) := by
    intro r i j hij
    by_cases hi : P r < i
    · have hj : P r < j := lt_of_lt_of_le hi hij
      simp [c, hi, hj]
    · by_cases hj : P r < j
      · simpa [c, hi, hj] using hz (a (P r) r)
      · simp [c, hi, hj]
  have he : (fun r => a (P r) r) = fun r => ωSup (⟨fun n => c n r, hm r⟩ : Chain A) := by
    funext r
    apply le_antisymm
    · have h := le_ωSup (⟨fun n => c n r, hm r⟩ : Chain A) (P r + 1)
      change c (P r + 1) r ≤ _ at h
      simpa [c] using h
    · apply ωSup_le
      intro n
      change c n r ≤ a (P r) r
      by_cases h : P r < n <;> simp [c, h, hz]
  rw [he]
  exact omegaClosed seed c hm hc

/-- If seeds have a bottom and already admit reparameterization and binary
splicing, the V3 generated closure is exactly their omega-only closure. -/
theorem generated_eq_omega {seed : Set (ℝ → A)} (z : A) (hz : ∀ x : A, z ≤ x)
    (hzseed : (fun _ : ℝ => z) ∈ seed)
    (hr : ∀ a ∈ seed, ∀ φ : ℝ → ℝ, Measurable φ → a ∘ φ ∈ seed)
    (hg : ∀ D : Set ℝ, MeasurableSet D → ∀ a ∈ seed, ∀ b ∈ seed, splice D a b ∈ seed) :
    generated seed = omegaGenerated seed := by
  apply Set.Subset.antisymm
  · apply minimal
    · exact { reparam := fun ha hφ => omega_reparam (fun _ h => hr _ h _ hφ) ha
              glue := fun hP ha => omega_glue z hz hzseed hg hP ha
              sup := omegaClosed seed }
    · exact fun _ ha => omegaSeed ha
  · exact omega_subset_generated seed
end GeneratedOmegaQBS

namespace RandomizedExpectation
open GeneratedOmegaQBS
local instance : OmegaCompletePartialOrder ℝ≥0∞ := scalarCPO
local instance (X : Type*) [OmegaCompletePartialOrder X] :
    OmegaCompletePartialOrder (WithBot X) := OrderedPartiality.orderedWithBotCPO X
local instance {A : Type*} [OmegaCompletePartialOrder A] (s : Set (ℝ → A)) :
    OmegaCompletePartialOrder (GeneratedOmegaQBS.Carrier s) := GeneratedOmegaQBS.carrierCPO s

/-- All-domain failure is a real randomization; its expectation is zero. -/
def failedRandomization {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :
    OmegaQBSHom seed (OrderedPartiality.liftOrdered oX) where
  toHom := {
    toFun := fun _ => ⊥
    monotone' := fun _ _ _ => le_rfl
    map_ωSup' := by
      intro c
      apply le_antisymm
      · exact bot_le
      · exact ωSup_le _ _ (fun _ => le_rfl) }
  map_mem _ := (OrderedPartiality.liftOrdered oX).const ⊥

abbrev zeroExpectation {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :=
  (expectationHom oX).toHom (failedRandomization oX)

theorem zeroExpectation_eval {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X)
    (w : OmegaQBSHom oX scalar) : (zeroExpectation oX).toHom w = 0 := by
  change (∫⁻ r : ℝ, integrand (failedRandomization oX) w r) = 0
  have he : integrand (failedRandomization oX) w = fun _ => 0 := rfl
  rw [he, lintegral_zero]

theorem zeroExpectation_le {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X)
    (p : OmegaQBSHom (Tests oX) scalar) : zeroExpectation oX ≤ p := by
  intro w
  change (zeroExpectation oX).toHom w ≤ p.toHom w
  rw [zeroExpectation_eval]
  exact zero_le

theorem zeroExpectation_seed {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :
    (fun _ : ℝ => zeroExpectation oX) ∈ statisticalSeeds oX :=
  ⟨fun _ => failedRandomization oX, (randomizationSpace oX).const _, rfl⟩

theorem statisticalSeed_reparam {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X)
    (a : ℝ → OmegaQBSHom (Tests oX) scalar) (ha : a ∈ statisticalSeeds oX)
    (φ : ℝ → ℝ) (hφ : Measurable φ) : a ∘ φ ∈ statisticalSeeds oX := by
  obtain ⟨b, hb, rfl⟩ := ha
  exact ⟨b ∘ φ, (randomizationSpace oX).reparam hb hφ, rfl⟩

theorem statisticalSeed_splice {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X)
    (D : Set ℝ) (hD : MeasurableSet D)
    (a : ℝ → OmegaQBSHom (Tests oX) scalar) (ha : a ∈ statisticalSeeds oX)
    (b : ℝ → OmegaQBSHom (Tests oX) scalar) (hb : b ∈ statisticalSeeds oX) :
    splice D a b ∈ statisticalSeeds oX := by
  obtain ⟨u, hu, rfl⟩ := ha
  obtain ⟨v, hv, rfl⟩ := hb
  refine ⟨splice D u v, qbs_splice (randomizationSpace oX).toQBS D hD hu hv, ?_⟩
  funext r
  by_cases hr : r ∈ D <;> simp [splice, Function.comp_def, hr]

theorem statisticalPlot_density {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) :
    generated (statisticalSeeds oX) = omegaGenerated (statisticalSeeds oX) :=
  generated_eq_omega (zeroExpectation oX) (zeroExpectation_le oX) (zeroExpectation_seed oX)
    (statisticalSeed_reparam oX) (statisticalSeed_splice oX)

end RandomizedExpectation
end CGB.GenerativeCausalDomain
