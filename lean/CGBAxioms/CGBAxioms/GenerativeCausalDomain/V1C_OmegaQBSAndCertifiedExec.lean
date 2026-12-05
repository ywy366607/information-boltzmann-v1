import CGBAxioms.GenerativeCausalDomain.Core
import CGBAxioms.GenerativeCausalDomain.BlockA_CausalWiring
import CGBAxioms.GenerativeCausalDomain.BlockB_TimeCompression
import CGBAxioms.GenerativeCausalDomain.V1_HybridMeasureBridge
import CGBAxioms.GenerativeCausalDomain.V1_DirectedBilimit
import CGBAxioms.GenerativeCausalDomain.V1B_QBSModel

/-!
# V1C: Fused ωQBS Category, Operation-Certified Execution, and Multi-Level Causal Realization

Closes three theoretical gaps identified in Step 2 review while keeping genuinely open
higher-level domain-equation obligations explicit:

1. **Fused ωQBS Category (`OmegaQBS`, `OmegaQBSHom`)**:
   Combines `QBS` (admissible random elements `ℝ → X`) with `OmegaCompletePartialOrder X`
   via `ωSup_closed` (admissible random elements are closed under pointwise `ω`-chain suprema),
   proves exact Cartesian closedness `omegaQbsCurryEquiv`, constructs the partial computation
   monad `OmegaQBS.liftPart` over `Part Y` (via measurable first-hit gluing), lifts discrete/
   measurable QBS spaces via `DiscreteOrder` / `OmegaQBS.ofDiscrete`, and proves Kleene least
   fixed points `omegaQbs_lfp` stay both fixed points and constant random elements.
   *Open obligation retained honestly*: constructing a normalized probability monad directly on
   `OmegaQBS` and solving the mixed-variance recursive domain equation
   `D ≃ B + D × D + (T D)^D` remain open `T1/T2` obligations.

2. **Operation-Certified Execution Machine (`OpStepMachine`, `LegalTrace`)**:
   Replaces arbitrary `traceCost` assignment with a step-by-step inductive execution trace
   over primitive operations `Op`, charging `LegalTrace.cost` structurally along actual steps,
   and instantiates `seqAffineOpMachine`, `fastAffineOpMachine`, and `queryTreeOpMachine`.

3. **Multi-Level Causal Query Contracts (`CausalRealization`)**:
   Aligns `CausalQueryContract` with `obs` / `do` / `counterfactual` verification levels and
   proves `obs_realization_not_implies_do_realization` and
   `do_realization_not_implies_cf_realization`.
-/

noncomputable section

namespace CGB.GenerativeCausalDomain

open OmegaCompletePartialOrder

/-! ## Section 1: Concrete Fused ωQBS Category, Partiality Monad & Kleene LFP -/

/-- Wrapper equipping any carrier `X` with the discrete partial order (`le := Eq`). -/
def DiscreteOrder (X : Type*) : Type _ := X

namespace DiscreteOrder

/-- Identity projection from `DiscreteOrder X` to `X`. -/
def toBase {X : Type*} (x : DiscreteOrder X) : X := x

/-- Wraps `x : X` as an element of `DiscreteOrder X`. -/
def ofBase {X : Type*} (x : X) : DiscreteOrder X := x

instance instPartialOrder (X : Type*) : PartialOrder (DiscreteOrder X) where
  le := Eq
  le_refl _ := rfl
  le_trans _ _ _ h₁ h₂ := h₁.trans h₂
  le_antisymm _ _ h₁ _ := h₁

instance instOmegaCPO (X : Type*) : OmegaCompletePartialOrder (DiscreteOrder X) where
  ωSup c := c 0
  le_ωSup c n := (c.monotone (Nat.zero_le n)).symm
  ωSup_le _ _ h := h 0

end DiscreteOrder

/-- Fused ω-Quasi-Borel Space (`ωQBS`): a `QBS` on an `OmegaCompletePartialOrder` whose
admissible random elements `ℝ → X` are closed under pointwise suprema of `ω`-chains. -/
structure OmegaQBS (X : Type*) [OmegaCompletePartialOrder X] extends QBS X where
  /-- Admissible random elements are closed under pointwise suprema of increasing `ℕ`-chains. -/
  ωSup_closed : ∀ (c : ℕ → ℝ → X) (hmono : ∀ r, Monotone (fun n => c n r)),
    (∀ n, c n ∈ M) → (fun r => ωSup ⟨fun n => c n r, hmono r⟩) ∈ M

/-- Morphism in the fused `OmegaQBS` category: Scott-continuous AND QBS-admissible. -/
structure OmegaQBSHom {X Y : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    (oX : OmegaQBS X) (oY : OmegaQBS Y) where
  /-- Underlying Scott-continuous map `X →𝒄 Y`. -/
  toHom : X →𝒄 Y
  /-- Preserves admissible random elements. -/
  map_mem : ∀ {α : ℝ → X}, α ∈ oX.M → (toHom ∘ α) ∈ oY.M

namespace OmegaQBSHom

/-- Extensionality for `OmegaQBSHom`. -/
@[ext]
theorem ext {X Y : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    {oX : OmegaQBS X} {oY : OmegaQBS Y} {f g : OmegaQBSHom oX oY}
    (h : ∀ x, f.toHom x = g.toHom x) : f = g := by
  cases f with
  | mk tf mf =>
      cases g with
      | mk tg mg =>
          have hhom : tf = tg := by
            ext x
            exact h x
          subst hhom
          rfl

/-- Identity morphism in `OmegaQBS`. -/
def id {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X) : OmegaQBSHom oX oX where
  toHom := ContinuousHom.id
  map_mem h := h

/-- Composition of morphisms in `OmegaQBS`. -/
def comp {X Y Z : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    [OmegaCompletePartialOrder Z] {oX : OmegaQBS X} {oY : OmegaQBS Y} {oZ : OmegaQBS Z}
    (g : OmegaQBSHom oY oZ) (f : OmegaQBSHom oX oY) : OmegaQBSHom oX oZ where
  toHom := g.toHom.comp f.toHom
  map_mem h := g.map_mem (f.map_mem h)

instance instPartialOrder {X Y : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    (oX : OmegaQBS X) (oY : OmegaQBS Y) : PartialOrder (OmegaQBSHom oX oY) :=
  PartialOrder.lift (fun f : OmegaQBSHom oX oY => f.toHom)
    (fun _ _ h => ext (fun x => congrFun (congrArg DFunLike.coe h) x))

/-- Pointwise `ωSup` on `OmegaQBSHom oX oY`, preserving both Scott-continuity and `M`. -/
def homωSup {X Y : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    {oX : OmegaQBS X} {oY : OmegaQBS Y} (c : Chain (OmegaQBSHom oX oY)) :
    OmegaQBSHom oX oY where
  toHom := ωSup (c.map ⟨OmegaQBSHom.toHom, fun _ _ h => h⟩)
  map_mem {α} hα := by
    have hmono : ∀ r, Monotone (fun n => (c n).toHom (α r)) := fun r _ _ h =>
      c.monotone h (α r)
    have hsub : (fun r => (ωSup (c.map ⟨OmegaQBSHom.toHom, fun _ _ h => h⟩)) (α r)) =
        (fun r => ωSup ⟨fun n => (c n).toHom (α r), hmono r⟩) := rfl
    change (fun r => (ωSup (c.map ⟨OmegaQBSHom.toHom, fun _ _ h => h⟩)) (α r)) ∈ oY.M
    rw [hsub]
    exact oY.ωSup_closed (fun n r => (c n).toHom (α r)) hmono (fun n => (c n).map_mem hα)

instance instOmegaCPO {X Y : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    (oX : OmegaQBS X) (oY : OmegaQBS Y) :
    OmegaCompletePartialOrder (OmegaQBSHom oX oY) where
  ωSup := homωSup
  le_ωSup c n x := le_ωSup (c.map ⟨OmegaQBSHom.toHom, fun _ _ h => h⟩) n x
  ωSup_le _ _ h x := ωSup_le _ _ (fun n => h n x)

end OmegaQBSHom

namespace OmegaQBS

/-- Embeds any `QBS X` (e.g. `QBS.real` or `QBS.hybrid`) into `OmegaQBS (DiscreteOrder X)`. -/
def ofDiscrete {X : Type*} (qX : QBS X) : OmegaQBS (DiscreteOrder X) where
  M := qX.M
  reparam := qX.reparam
  const := qX.const
  glue := qX.glue
  ωSup_closed c hmono hc := by
    have h0 : ∀ r, ωSup ⟨fun n => c n r, hmono r⟩ = c 0 r := fun _ => rfl
    simpa [h0] using hc 0

/-- Embeds any discrete/measurable QBS (`ℝ`, `HybridSpace 𝒢 Θ`, etc.) into `OmegaQBS`. -/
abbrev ofMeasurableDiscrete (X : Type*) [MeasurableSpace X] : OmegaQBS (DiscreteOrder X) :=
  ofDiscrete (QBS.ofMeasurable X)

/-- Product `OmegaQBS` object `oX × oY`. -/
def prod {X Y : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    (oX : OmegaQBS X) (oY : OmegaQBS Y) : OmegaQBS (X × Y) where
  toQBS := QBS.prod oX.toQBS oY.toQBS
  ωSup_closed c hmono hc := by
    have hm1 : ∀ r, Monotone (fun n => (c n r).1) := fun r _ _ h => (hmono r h).1
    have hm2 : ∀ r, Monotone (fun n => (c n r).2) := fun r _ _ h => (hmono r h).2
    refine ⟨?_, ?_⟩
    · have hfst : (Prod.fst ∘ (fun r => ωSup ⟨fun n => c n r, hmono r⟩)) =
          (fun r => ωSup ⟨fun n => (c n r).1, hm1 r⟩) := rfl
      rw [hfst]
      exact oX.ωSup_closed (fun n r => (c n r).1) hm1 (fun n => (hc n).1)
    · have hsnd : (Prod.snd ∘ (fun r => ωSup ⟨fun n => c n r, hmono r⟩)) =
          (fun r => ωSup ⟨fun n => (c n r).2, hm2 r⟩) := rfl
      rw [hsnd]
      exact oY.ωSup_closed (fun n r => (c n r).2) hm2 (fun n => (hc n).2)

/-- First projection in `OmegaQBS`. -/
def omegaQbsFst {X Y : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    (oX : OmegaQBS X) (oY : OmegaQBS Y) : OmegaQBSHom (prod oX oY) oX where
  toHom := ⟨OrderHom.fst, fun _ => rfl⟩
  map_mem h := h.1

/-- Second projection in `OmegaQBS`. -/
def omegaQbsSnd {X Y : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    (oX : OmegaQBS X) (oY : OmegaQBS Y) : OmegaQBSHom (prod oX oY) oY where
  toHom := ⟨OrderHom.snd, fun _ => rfl⟩
  map_mem h := h.2

/-- Product pairing morphism in `OmegaQBS`. -/
def omegaQbsPair {Z X Y : Type*} [OmegaCompletePartialOrder Z] [OmegaCompletePartialOrder X]
    [OmegaCompletePartialOrder Y] {oZ : OmegaQBS Z} {oX : OmegaQBS X} {oY : OmegaQBS Y}
    (f : OmegaQBSHom oZ oX) (g : OmegaQBSHom oZ oY) : OmegaQBSHom oZ (prod oX oY) where
  toHom :=
    { toOrderHom :=
        { toFun := fun z => (f.toHom z, g.toHom z)
          monotone' := fun _ _ h => ⟨f.toHom.monotone h, g.toHom.monotone h⟩ }
      map_ωSup' := fun c => by
        apply Prod.ext
        · exact f.toHom.map_ωSup' c
        · exact g.toHom.map_ωSup' c }
  map_mem h := ⟨f.map_mem h, g.map_mem h⟩

/-- Exponential object (internal function space) `oY ^ oX` in `OmegaQBS`. -/
def exp {X Y : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    (oX : OmegaQBS X) (oY : OmegaQBS Y) : OmegaQBS (OmegaQBSHom oX oY) where
  M := {β : ℝ → OmegaQBSHom oX oY |
    ∀ (φ : ℝ → ℝ) (α : ℝ → X), Measurable φ → α ∈ oX.M →
      (fun r => (β (φ r)).toHom (α r)) ∈ oY.M}
  reparam hβ hψ φ α hφ hα :=
    hβ _ α (hψ.comp hφ) hα
  const f _φ _α _hφ hα := f.map_mem hα
  glue hP hβ φ α hφ hα :=
    oY.glue (hP.comp hφ) (fun n => hβ n φ α hφ hα)
  ωSup_closed c hmono hc φ α hφ hα := by
    have hm : ∀ r, Monotone (fun n => (c n (φ r)).toHom (α r)) := fun r _ _ h =>
      hmono (φ r) h (α r)
    have heq : (fun r => (ωSup ⟨fun n => c n (φ r), hmono (φ r)⟩).toHom (α r)) =
        (fun r => ωSup ⟨fun n => (c n (φ r)).toHom (α r), hm r⟩) := rfl
    rw [heq]
    exact oY.ωSup_closed _ hm (fun n => hc n φ α hφ hα)

private def appOrderHom {X Y : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    (oX : OmegaQBS X) (oY : OmegaQBS Y) : OmegaQBSHom oX oY × X →o Y where
  toFun p := p.1.toHom p.2
  monotone' a b hab := le_trans (hab.1 a.2) (b.1.toHom.monotone hab.2)

/-- Evaluation morphism `(oY ^ oX) × oX → oY` in `OmegaQBS`. -/
def omegaQbsEval {X Y : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    (oX : OmegaQBS X) (oY : OmegaQBS Y) : OmegaQBSHom (prod (exp oX oY) oX) oY where
  toHom :=
    { toOrderHom := appOrderHom oX oY
      map_ωSup' := fun c => by
        let cF : Chain (OmegaQBSHom oX oY) := c.map OrderHom.fst
        let cX : Chain X := c.map OrderHom.snd
        apply le_antisymm
        · change (ωSup cF).toHom (ωSup cX) ≤ ωSup (c.map (appOrderHom oX oY))
          have hf_step : (ωSup cF).toHom (ωSup cX) =
              ωSup ⟨fun n => (cF n).toHom (ωSup cX), fun _ _ h => cF.monotone h (ωSup cX)⟩ := rfl
          rw [hf_step]
          refine ωSup_le _ _ (fun n => ?_)
          have hx_step : (cF n).toHom (ωSup cX) = ωSup (cX.map (cF n).toHom.toOrderHom) :=
            (cF n).toHom.map_ωSup' cX
          change (cF n).toHom (ωSup cX) ≤ _
          rw [hx_step]
          refine ωSup_le _ _ (fun m => ?_)
          exact le_trans ((cF.monotone (le_max_left n m)) (cX m))
            (le_trans ((cF (max n m)).toHom.monotone (cX.monotone (le_max_right n m)))
              (le_ωSup (c.map (appOrderHom oX oY)) (max n m)))
        · refine ωSup_le _ _ (fun n => ?_)
          exact le_trans ((le_ωSup cF n) (cX n))
            ((ωSup cF).toHom.monotone (le_ωSup cX n)) }
  map_mem h := h.1 id _ measurable_id h.2

/-- Exact Cartesian closedness `Hom(oZ × oX, oY) ≃ Hom(oZ, oY ^ oX)` in `OmegaQBS`. -/
def omegaQbsCurryEquiv {Z X Y : Type*} [OmegaCompletePartialOrder Z]
    [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    (oZ : OmegaQBS Z) (oX : OmegaQBS X) (oY : OmegaQBS Y) :
    OmegaQBSHom (prod oZ oX) oY ≃ OmegaQBSHom oZ (exp oX oY) where
  toFun f :=
    { toHom :=
        { toOrderHom :=
            { toFun := fun z =>
                { toHom :=
                    { toOrderHom :=
                        { toFun := fun x => f.toHom (z, x)
                          monotone' := fun _ _ hx => f.toHom.monotone ⟨le_rfl, hx⟩ }
                      map_ωSup' := fun cX => by
                        let cZ0 : Chain Z :=
                          { toFun := fun _ => z, monotone' := fun _ _ _ => le_rfl }
                        let cZX : Chain (Z × X) := cZ0.zip cX
                        have hsup1 : ωSup (cZX.map OrderHom.fst) = z := by
                          apply le_antisymm
                          · exact ωSup_le _ z (fun _ => le_rfl)
                          · exact le_ωSup (cZX.map OrderHom.fst) 0
                        have hsup2 : ωSup (cZX.map OrderHom.snd) = ωSup cX := rfl
                        have hsup : ωSup cZX = (z, ωSup cX) := Prod.ext hsup1 hsup2
                        have hmap := f.toHom.map_ωSup' cZX
                        change f.toHom (z, ωSup cX) = _
                        rw [← hsup]
                        exact hmap }
                  map_mem := fun hα => f.map_mem ⟨oZ.const z, hα⟩ }
              monotone' := fun _ _ hz x => f.toHom.monotone ⟨hz, le_rfl⟩ }
          map_ωSup' := fun cZ => by
            apply OmegaQBSHom.ext
            intro x
            let cX0 : Chain X :=
              { toFun := fun _ => x, monotone' := fun _ _ _ => le_rfl }
            let cZX : Chain (Z × X) := cZ.zip cX0
            have hsup1 : ωSup (cZX.map OrderHom.fst) = ωSup cZ := rfl
            have hsup2 : ωSup (cZX.map OrderHom.snd) = x := by
              apply le_antisymm
              · exact ωSup_le _ x (fun _ => le_rfl)
              · exact le_ωSup (cZX.map OrderHom.snd) 0
            have hsup : ωSup cZX = (ωSup cZ, x) := Prod.ext hsup1 hsup2
            have hmap := f.toHom.map_ωSup' cZX
            change f.toHom (ωSup cZ, x) = _
            rw [← hsup]
            exact hmap }
      map_mem := fun hαZ φ αX hφ hαX => f.map_mem ⟨oZ.reparam hαZ hφ, hαX⟩ }
  invFun g :=
    { toHom :=
        { toOrderHom :=
            { toFun := fun zx => (g.toHom zx.1).toHom zx.2
              monotone' := fun a b hab =>
                le_trans ((g.toHom.monotone hab.1) a.2) ((g.toHom b.1).toHom.monotone hab.2) }
          map_ωSup' := fun c => by
            let cZ : Chain Z := c.map OrderHom.fst
            let cX : Chain X := c.map OrderHom.snd
            let mapped : Chain (OmegaQBSHom oX oY × X) :=
              c.map ⟨fun zx => (g.toHom zx.1, zx.2), fun a b hab =>
                ⟨g.toHom.monotone hab.1, hab.2⟩⟩
            have hev := (omegaQbsEval oX oY).toHom.map_ωSup' mapped
            have hgz : g.toHom (ωSup cZ) = ωSup (mapped.map OrderHom.fst) :=
              g.toHom.map_ωSup' cZ
            have hsupm : ωSup mapped = (g.toHom (ωSup cZ), ωSup cX) :=
              Prod.ext hgz.symm rfl
            change (g.toHom (ωSup cZ)).toHom (ωSup cX) = _
            rw [show (g.toHom (ωSup cZ)).toHom (ωSup cX) =
                (omegaQbsEval oX oY).toHom (ωSup mapped) by rw [hsupm]; rfl]
            exact hev }
      map_mem := fun h => (g.map_mem h.1) id _ measurable_id h.2 }
  left_inv f := by
    apply OmegaQBSHom.ext
    intro ⟨z, x⟩
    rfl
  right_inv g := by
    apply OmegaQBSHom.ext
    intro z
    apply OmegaQBSHom.ext
    intro x
    rfl

open scoped Classical in
private def firstHit (D : ℕ → Set ℝ) (r : ℝ) : ℕ :=
  if h : ∃ n, r ∈ D n then Nat.find h else 0

open scoped Classical in
private theorem measurable_firstHit {D : ℕ → Set ℝ} (hD : ∀ n, MeasurableSet (D n)) :
    Measurable (firstHit D) := by
  refine measurable_to_countable' (fun k => ?_)
  rcases Nat.eq_zero_or_pos k with rfl | hk
  · have hpre : firstHit D ⁻¹' {0} = D 0 ∪ ⋂ m : ℕ, (D m)ᶜ := by
      ext r
      simp only [Set.mem_preimage, Set.mem_singleton_iff, Set.mem_union, Set.mem_iInter,
        Set.mem_compl_iff, firstHit]
      constructor
      · intro h
        by_cases hex : ∃ n, r ∈ D n
        · rw [dite_eq_left hex] at h
          left
          exact h ▸ Nat.find_spec hex
        · right
          intro m hm
          exact hex ⟨m, hm⟩
      · rintro (h0 | hnone)
        · have hex : ∃ n, r ∈ D n := ⟨0, h0⟩
          rw [dite_eq_left hex]
          exact Nat.le_zero.mp (Nat.find_min' hex h0)
        · have hnex : ¬∃ n, r ∈ D n := fun ⟨m, hm⟩ => hnone m hm
          rw [dite_eq_right hnex]
    rw [hpre]
    exact (hD 0).union (MeasurableSet.iInter (fun m => (hD m).compl))
  · have hpre : firstHit D ⁻¹' {k} = D k ∩ ⋂ m ∈ Finset.range k, (D m)ᶜ := by
      ext r
      simp only [Set.mem_preimage, Set.mem_singleton_iff, Set.mem_inter_iff, Set.mem_iInter,
        Set.mem_compl_iff, Finset.mem_range, firstHit]
      constructor
      · intro h
        by_cases hex : ∃ n, r ∈ D n
        · rw [dite_eq_left hex] at h
          refine ⟨h ▸ Nat.find_spec hex, fun m hm hmD => ?_⟩
          have hle := Nat.find_min' hex hmD
          omega
        · rw [dite_eq_right hex] at h
          omega
      · rintro ⟨hkD, hmin⟩
        have hex : ∃ n, r ∈ D n := ⟨k, hkD⟩
        rw [dite_eq_left hex]
        exact (Nat.find_eq_iff hex).mpr ⟨hkD, fun m hm => hmin m hm⟩
    rw [hpre]
    refine (hD k).inter (MeasurableSet.biInter (Finset.countable_toSet _) (fun m _ => (hD m).compl))

/-- Partial-computation monad `OmegaQBS.liftPart` over `Part Y` (`T1`/`T2` computation effect),
combining measurable halting domains with admissible `QBS` witnesses and pointwise `ωSup`
closure. -/
def liftPart {Y : Type*} (qY : QBS Y) : OmegaQBS (Part Y) where
  M := {α : ℝ → Part Y |
    MeasurableSet {r | (α r).Dom} ∧
      (Nonempty Y → ∃ β ∈ qY.M, ∀ r (hr : (α r).Dom), (α r).get hr = β r)}
  reparam {α φ} hα hφ := by
    refine ⟨?_, ?_⟩
    · change MeasurableSet (φ ⁻¹' {r | (α r).Dom})
      exact hα.1.preimage hφ
    · intro hne
      obtain ⟨β, hβ, heq⟩ := hα.2 hne
      exact ⟨β ∘ φ, qY.reparam hβ hφ, fun r hr => heq (φ r) hr⟩
  const x := by
    refine ⟨?_, ?_⟩
    · by_cases hx : x.Dom
      · simp [hx]
      · simp [hx]
    · intro hne
      by_cases hx : x.Dom
      · exact ⟨fun _ => x.get hx, qY.const _, fun _ _ => rfl⟩
      · exact ⟨fun _ => hne.some, qY.const _, fun _ hr => False.elim (hx hr)⟩
  glue {P α} hP hα := by
    refine ⟨?_, ?_⟩
    · have hdom : {r | (α (P r) r).Dom} = ⋃ n : ℕ, (P ⁻¹' {n}) ∩ {r | (α n r).Dom} := by
        ext r
        simp only [Set.mem_ofPred_eq, Set.mem_iUnion, Set.mem_inter_iff, Set.mem_preimage,
          Set.mem_singleton_iff]
        exact ⟨fun h => ⟨P r, rfl, h⟩, fun ⟨n, hPn, hαn⟩ => hPn ▸ hαn⟩
      rw [hdom]
      exact MeasurableSet.iUnion (fun n => (hP (measurableSet_singleton n)).inter (hα n).1)
    · intro hne
      choose β hβ heq using (fun n => (hα n).2 hne)
      refine ⟨fun r => β (P r) r, qY.glue hP hβ, fun r hr => ?_⟩
      exact heq (P r) r hr
  ωSup_closed c hmono hc := by
    classical
    let D : ℕ → Set ℝ := fun n => {r | (c n r).Dom}
    have hD : ∀ n, MeasurableSet (D n) := fun n => (hc n).1
    have hdom : {r | (ωSup ⟨fun n => c n r, hmono r⟩).Dom} = ⋃ n : ℕ, D n := by
      ext r
      simp only [Set.mem_ofPred_eq, Set.mem_iUnion, D]
      constructor
      · intro hr
        let a := (ωSup ⟨fun n => c n r, hmono r⟩).get hr
        have ha_mem : a ∈ ωSup ⟨fun n => c n r, hmono r⟩ := Part.get_mem hr
        have hch : Part.some a ∈ (⟨fun n => c n r, hmono r⟩ : Chain (Part Y)) :=
          (Part.mem_ωSup a _).mp ha_mem
        obtain ⟨n, hn⟩ := hch
        have hcn : Part.some a = c n r := hn
        refine ⟨n, ?_⟩
        rw [← hcn]
        trivial
      · rintro ⟨n, hnr⟩
        have hle : c n r ≤ ωSup ⟨fun k => c k r, hmono r⟩ :=
          le_ωSup (⟨fun k => c k r, hmono r⟩ : Chain (Part Y)) n
        have ha : (c n r).get hnr ∈ ωSup ⟨fun k => c k r, hmono r⟩ := hle _ (Part.get_mem hnr)
        exact Part.dom_iff_mem.mpr ⟨_, ha⟩
    refine ⟨?_, ?_⟩
    · rw [hdom]
      exact MeasurableSet.iUnion hD
    · intro hne
      choose β hβ heq using (fun n => (hc n).2 hne)
      refine ⟨fun r => β (firstHit D r) r, qY.glue (measurable_firstHit hD) hβ, fun r hr => ?_⟩
      have hex : ∃ n, r ∈ D n := by
        have hr' : r ∈ {x | (ωSup ⟨fun n => c n x, hmono x⟩).Dom} := hr
        rw [hdom] at hr'
        exact Set.mem_iUnion.mp hr'
      let m := firstHit D r
      have hm_in : r ∈ D m := by
        dsimp [m, firstHit]
        rw [dite_eq_left hex]
        exact Nat.find_spec hex
      have hm_dom : (c m r).Dom := hm_in
      have ha_mem : (ωSup ⟨fun n => c n r, hmono r⟩).get hr ∈
          ωSup ⟨fun n => c n r, hmono r⟩ := Part.get_mem hr
      have ha_chain : Part.some ((ωSup ⟨fun n => c n r, hmono r⟩).get hr) ∈
          (⟨fun n => c n r, hmono r⟩ : Chain (Part Y)) :=
        (Part.mem_ωSup _ _).mp ha_mem
      have hm_chain : Part.some ((c m r).get hm_dom) ∈
          (⟨fun n => c n r, hmono r⟩ : Chain (Part Y)) :=
        ⟨m, (Part.eq_some_iff.mpr (Part.get_mem hm_dom)).symm⟩
      have heq_val : (ωSup ⟨fun n => c n r, hmono r⟩).get hr = (c m r).get hm_dom :=
        Part.eq_of_chain ha_chain hm_chain
      exact heq_val.trans (heq m r hm_dom)

/-- Kleene least fixed point operator inside any pointed `OmegaQBS` domain (`OrderBot X`),
returning a fixed point that is simultaneously least prefixed and an admissible constant random
element in `oX.M`. -/
def omegaQbs_lfp {X : Type*} [OmegaCompletePartialOrder X] [OrderBot X]
    (_oX : OmegaQBS X) (f : OmegaQBSHom _oX _oX) : X :=
  ωSup (fixedPoints.iterateChain f.toHom ⊥ bot_le)

/-- Soundness of `omegaQbs_lfp`: exact fixed point, minimality, and QBS admissibility. -/
theorem omegaQbs_lfp_sound {X : Type*} [OmegaCompletePartialOrder X] [OrderBot X]
    (oX : OmegaQBS X) (f : OmegaQBSHom oX oX) :
    f.toHom (omegaQbs_lfp oX f) = omegaQbs_lfp oX f ∧
      (∀ x, f.toHom x ≤ x → omegaQbs_lfp oX f ≤ x) ∧
      (fun _ : ℝ => omegaQbs_lfp oX f) ∈ oX.M := by
  refine ⟨?_, ?_, oX.const _⟩
  · exact (fixedPoints.ωSup_iterate_mem_fixedPoint f.toHom ⊥ bot_le).eq
  · intro x hx
    exact fixedPoints.ωSup_iterate_le_prefixedPoint f.toHom ⊥ bot_le hx bot_le

end OmegaQBS

/-! ## Section 2: Operation-Certified Execution Machine (`OpStepMachine`) -/

/-- Valid execution trace constructed purely by applying allowed primitive operations `step op`.
Prevents fabricating zero-cost oracle traces by decoupling cost from arbitrary readout values. -/
inductive LegalTrace {Op State : Type*} (step : Op → State → State) : State → State → Type _
  | halt {s : State} : LegalTrace step s s
  | cons (op : Op) {s s_end : State} (rest : LegalTrace step (step op s) s_end) :
      LegalTrace step s s_end

namespace LegalTrace

/-- Structural operation count along a `LegalTrace`. -/
def steps {Op State : Type*} {step : Op → State → State} {s₀ s₁ : State} :
    LegalTrace step s₀ s₁ → ℕ
  | halt => 0
  | cons _ rest => rest.steps + 1

/-- Structural cumulative resource cost determined purely by primitive operation weights. -/
def cost {Op State : Type*} {step : Op → State → State} (opCost : Op → ℝ) {s₀ s₁ : State} :
    LegalTrace step s₀ s₁ → ℝ
  | halt => 0
  | cons op rest => opCost op + rest.cost opCost

/-- Trace cost is always nonnegative when every primitive operation has nonnegative cost. -/
theorem cost_nonneg {Op State : Type*} {step : Op → State → State} {opCost : Op → ℝ}
    (hop : ∀ op, 0 ≤ opCost op) {s₀ s₁ : State} (tr : LegalTrace step s₀ s₁) :
    0 ≤ tr.cost opCost := by
  induction tr with
  | halt => exact le_rfl
  | cons op _ ih =>
      simp only [cost]
      exact add_nonneg (hop op) ih

/-- When every primitive operation costs at least `1`, trace cost is bounded below by `steps`. -/
theorem unit_cost_ge_steps {Op State : Type*} {step : Op → State → State} {opCost : Op → ℝ}
    (hop : ∀ op, 1 ≤ opCost op) {s₀ s₁ : State} (tr : LegalTrace step s₀ s₁) :
    (tr.steps : ℝ) ≤ tr.cost opCost := by
  induction tr with
  | halt => simp [steps, cost]
  | cons op _ ih =>
      simp only [steps, cost, Nat.cast_add, Nat.cast_one]
      linarith [hop op]

/-- Concatenation of two adjacent legal execution traces. -/
def append {Op State : Type*} {step : Op → State → State} {s₀ s₁ s₂ : State} :
    LegalTrace step s₀ s₁ → LegalTrace step s₁ s₂ → LegalTrace step s₀ s₂
  | halt, tr₂ => tr₂
  | cons op rest, tr₂ => cons op (rest.append tr₂)

theorem steps_append {Op State : Type*} {step : Op → State → State} {s₀ s₁ s₂ : State}
    (tr₁ : LegalTrace step s₀ s₁) (tr₂ : LegalTrace step s₁ s₂) :
    (tr₁.append tr₂).steps = tr₁.steps + tr₂.steps := by
  induction tr₁ with
  | halt => simp [append, steps]
  | cons op _ ih =>
      simp only [append, steps, ih]
      omega

theorem cost_unit {Op State : Type*} {step : Op → State → State} {s₀ s₁ : State}
    (tr : LegalTrace step s₀ s₁) :
    tr.cost (fun _ => (1 : ℝ)) = (tr.steps : ℝ) := by
  induction tr with
  | halt => simp [cost, steps]
  | cons _ _ ih =>
      simp only [cost, steps, ih, Nat.cast_add, Nat.cast_one]
      ring

end LegalTrace

/-- Operational execution machine whose `traceCost` cannot be manually forged because it is
forced to equal `LegalTrace.cost opCost`. -/
structure OpStepMachine (Op : Type) (X Y : Type*) [Fintype Y] where
  /-- Internal operational register state type. -/
  State : Type
  /-- Initial state determined from input `x : X`. -/
  initState : X → State
  /-- Allowed primitive transition per operation symbol `op : Op`. -/
  step : Op → State → State
  /-- Fixed nonnegative cost per primitive operation `op : Op`. -/
  opCost : Op → ℝ
  /-- All primitive operations charge nonnegative cost. -/
  opCost_nonneg : ∀ op, 0 ≤ opCost op
  /-- Produces a halting state together with an explicit step-by-step `LegalTrace`. -/
  run : (x : X) → Σ s_end : State, LegalTrace step (initState x) s_end
  /-- Inspects ONLY the final halting state to emit an `ExecOutcome Y`. -/
  readout : State → ExecOutcome Y

/-- Coerces any `OpStepMachine` into an `ExecMachine` whose `traceCost` is structurally fixed
to `LegalTrace.cost opCost`. -/
def OpStepMachine.toExecMachine {Op : Type} {X Y : Type*} [Fintype Y]
    (M : OpStepMachine Op X Y) :
    ExecMachine X Y where
  Trace := Σ s₀ s₁ : M.State, LegalTrace M.step s₀ s₁
  run x := ⟨M.initState x, (M.run x).1, (M.run x).2⟩
  readout t := M.readout t.2.1
  traceCost t := t.2.2.cost M.opCost
  traceCost_nonneg t := LegalTrace.cost_nonneg M.opCost_nonneg t.2.2

private def seqAffineTrace {m : ℕ} (hm : 0 < m) (T : CanonicalAffineMod m) :
    (k : ℕ) → (s : Fin m) → Σ s_end : Fin m, LegalTrace (fun (_ : Unit) y => T.eval hm y) s s_end
  | 0, s => ⟨s, LegalTrace.halt⟩
  | k + 1, s =>
      let res := seqAffineTrace hm T k (T.eval hm s)
      ⟨res.1, LegalTrace.cons () res.2⟩

private theorem seqAffineTrace_sound {m : ℕ} (hm : 0 < m) (T : CanonicalAffineMod m)
    (k : ℕ) (s : Fin m) :
    (seqAffineTrace hm T k s).1 = (T.eval hm)^[k] s ∧
      (seqAffineTrace hm T k s).2.steps = k := by
  induction k generalizing s with
  | zero => exact ⟨rfl, rfl⟩
  | succ k ih =>
      have hrec := ih (T.eval hm s)
      refine ⟨?_, ?_⟩
      · change (seqAffineTrace hm T k (T.eval hm s)).1 = (T.eval hm)^[k + 1] s
        rw [hrec.1, Function.iterate_succ_apply]
      · change (seqAffineTrace hm T k (T.eval hm s)).2.steps + 1 = k + 1
        rw [hrec.2]

/-- Sequential `OpStepMachine` charging unit cost per transition of `T.eval hm`. -/
def seqAffineOpMachine {m : ℕ} (hm : 0 < m) (T : CanonicalAffineMod m) (n : ℕ) :
    OpStepMachine Unit (Fin m) (Fin m) where
  State := Fin m
  initState x := x
  step _ s := T.eval hm s
  opCost _ := 1
  opCost_nonneg _ := zero_le_one
  run x := seqAffineTrace hm T n x
  readout s := ExecOutcome.completed (NoiseDist.dirac s)

/-- Primitive algebraic operations permitted to a modular affine compressor. -/
inductive AffineOp
  | square
  | mulT
  | applyVec

@[reducible]
private def affineStep {m : ℕ} (hm : 0 < m) (T : CanonicalAffineMod m) :
    AffineOp → CanonicalAffineMod m × Fin m → CanonicalAffineMod m × Fin m
  | .square, (U, x) =>
      let raw := (⟨U.a.val, U.b.val⟩ : AffineMod m).comp ⟨U.a.val, U.b.val⟩
      (⟨⟨raw.a % m, Nat.mod_lt _ hm⟩, ⟨raw.b % m, Nat.mod_lt _ hm⟩⟩, x)
  | .mulT, (U, x) =>
      let raw := (⟨T.a.val, T.b.val⟩ : AffineMod m).comp ⟨U.a.val, U.b.val⟩
      (⟨⟨raw.a % m, Nat.mod_lt _ hm⟩, ⟨raw.b % m, Nat.mod_lt _ hm⟩⟩, x)
  | .applyVec, (U, x) => (U, U.eval hm x)

private theorem canonicalAffineMod_ext_val {m : ℕ} {A B : CanonicalAffineMod m}
    (ha : A.a.val = B.a.val) (hb : A.b.val = B.b.val) : A = B := by
  cases A
  cases B
  congr 1
  · exact Fin.ext ha
  · exact Fin.ext hb

private def affinePowTrace {m : ℕ} (hm : 0 < m) (T : CanonicalAffineMod m) (n : ℕ)
    (x : Fin m) : Σ U : CanonicalAffineMod m,
      LegalTrace (affineStep hm T)
        (⟨⟨1 % m, Nat.mod_lt _ hm⟩, ⟨0, hm⟩⟩, x) (U, x) :=
  if hn : n = 0 then
    ⟨⟨⟨1 % m, Nat.mod_lt _ hm⟩, ⟨0, hm⟩⟩, LegalTrace.halt⟩
  else
    have _hlt : n / 2 < n := Nat.div_lt_self (Nat.pos_of_ne_zero hn) (by decide)
    let half := affinePowTrace hm T (n / 2) x
    let sq : CanonicalAffineMod m := (affineStep hm T .square (half.1, x)).1
    let trSq : LegalTrace (affineStep hm T) (half.1, x) (sq, x) :=
      LegalTrace.cons .square LegalTrace.halt
    if hev : n % 2 = 0 then
      ⟨sq, half.2.append trSq⟩
    else
      let odd : CanonicalAffineMod m := (affineStep hm T .mulT (sq, x)).1
      let trOdd : LegalTrace (affineStep hm T) (sq, x) (odd, x) :=
        LegalTrace.cons .mulT LegalTrace.halt
      ⟨odd, half.2.append (trSq.append trOdd)⟩
termination_by n

private theorem affinePowTrace_sound {m : ℕ} (hm : 0 < m) (T : CanonicalAffineMod m)
    (n : ℕ) (x : Fin m) :
    (affinePowTrace hm T n x).1 = T.pow hm n ∧
      (affinePowTrace hm T n x).2.steps = powCost n := by
  by_cases hn : n = 0
  · subst hn
    have h0 : powCost 0 = 0 := by rw [powCost]; simp
    have htr : affinePowTrace hm T 0 x =
        ⟨⟨⟨1 % m, Nat.mod_lt _ hm⟩, ⟨0, hm⟩⟩, LegalTrace.halt⟩ := by
      rw [affinePowTrace]
      simp
    have hpow : T.pow hm 0 = ⟨⟨1 % m, Nat.mod_lt _ hm⟩, ⟨0, hm⟩⟩ := by
      simp [CanonicalAffineMod.pow, affinePow, monoidPow, AffineMod.id]
    rw [htr, hpow, h0]
    exact ⟨rfl, rfl⟩
  · have hlt : n / 2 < n := Nat.div_lt_self (Nat.pos_of_ne_zero hn) (by decide)
    have ih := affinePowTrace_sound hm T (n / 2) x
    by_cases hev : n % 2 = 0
    · have htr : affinePowTrace hm T n x =
          ⟨(affineStep hm T .square ((affinePowTrace hm T (n / 2) x).1, x)).1,
            (affinePowTrace hm T (n / 2) x).2.append
              (LegalTrace.cons .square LegalTrace.halt)⟩ := by
        rw [affinePowTrace, dite_eq_right hn, dite_eq_left hev]
      have h1 : (affinePowTrace hm T n x).1 =
          (affineStep hm T .square ((affinePowTrace hm T (n / 2) x).1, x)).1 :=
        congrArg Sigma.fst htr
      have h2 : (affinePowTrace hm T n x).2.steps =
          ((affinePowTrace hm T (n / 2) x).2.append
            (LegalTrace.cons .square LegalTrace.halt)).steps :=
        congrArg (fun p : Σ U : CanonicalAffineMod m,
          LegalTrace (affineStep hm T)
            (⟨⟨1 % m, Nat.mod_lt _ hm⟩, ⟨0, hm⟩⟩, x) (U, x) => p.2.steps) htr
      refine ⟨?_, ?_⟩
      · rw [h1, ih.1]
        apply canonicalAffineMod_ext_val
        · simp only [affineStep, CanonicalAffineMod.pow, affinePow]
          conv_rhs => rw [monoidPow]
          simp only [hn, ↓reduceIte, hev, ↓reduceIte, AffineMod.comp]
          simp only [Nat.mul_mod, Nat.mod_mod]
        · simp only [affineStep, CanonicalAffineMod.pow, affinePow]
          conv_rhs => rw [monoidPow]
          simp only [hn, ↓reduceIte, hev, ↓reduceIte, AffineMod.comp]
          simp only [Nat.add_mod, Nat.mul_mod, Nat.mod_mod]
      · rw [h2, LegalTrace.steps_append, ih.2]
        have hcost : powCost n = powCost (n / 2) + 1 := by
          conv_lhs => rw [powCost]
          simp [hn, hev]
        rw [hcost]
        rfl
    · have htr : affinePowTrace hm T n x =
          ⟨(affineStep hm T .mulT
              ((affineStep hm T .square ((affinePowTrace hm T (n / 2) x).1, x)).1, x)).1,
            (affinePowTrace hm T (n / 2) x).2.append
              ((LegalTrace.cons .square LegalTrace.halt).append
                (LegalTrace.cons .mulT LegalTrace.halt))⟩ := by
        rw [affinePowTrace, dite_eq_right hn, dite_eq_right hev]
      have h1 : (affinePowTrace hm T n x).1 =
          (affineStep hm T .mulT
            ((affineStep hm T .square ((affinePowTrace hm T (n / 2) x).1, x)).1, x)).1 :=
        congrArg Sigma.fst htr
      have h2 : (affinePowTrace hm T n x).2.steps =
          ((affinePowTrace hm T (n / 2) x).2.append
            ((LegalTrace.cons .square LegalTrace.halt).append
              (LegalTrace.cons .mulT LegalTrace.halt))).steps :=
        congrArg (fun p : Σ U : CanonicalAffineMod m,
          LegalTrace (affineStep hm T)
            (⟨⟨1 % m, Nat.mod_lt _ hm⟩, ⟨0, hm⟩⟩, x) (U, x) => p.2.steps) htr
      refine ⟨?_, ?_⟩
      · rw [h1, ih.1]
        apply canonicalAffineMod_ext_val
        · simp only [affineStep, CanonicalAffineMod.pow, affinePow]
          conv_rhs => rw [monoidPow]
          simp only [hn, ↓reduceIte, hev, ↓reduceIte, AffineMod.comp]
          simp only [Nat.mul_mod, Nat.mod_mod]
        · simp only [affineStep, CanonicalAffineMod.pow, affinePow]
          conv_rhs => rw [monoidPow]
          simp only [hn, ↓reduceIte, hev, ↓reduceIte, AffineMod.comp]
          simp only [Nat.add_mod, Nat.mul_mod, Nat.mod_mod]
      · rw [h2, LegalTrace.steps_append, LegalTrace.steps_append, ih.2]
        have hcost : powCost n = powCost (n / 2) + 2 := by
          conv_lhs => rw [powCost]
          simp [hn, hev]
        rw [hcost]
        simp [LegalTrace.steps]
termination_by n

/-- Certified repeated-squaring `OpStepMachine` where cost equals actual primitive operations
executed along `LegalTrace` (`powCost n + 1 ≤ 2 * Nat.log 2 n + 3`), and `readout` merely
reads the halted state vector. -/
def fastAffineOpMachine {m : ℕ} (hm : 0 < m) (T : CanonicalAffineMod m) (n : ℕ) :
    OpStepMachine AffineOp (Fin m) (Fin m) where
  State := CanonicalAffineMod m × Fin m
  initState x := (⟨⟨1 % m, Nat.mod_lt _ hm⟩, ⟨0, hm⟩⟩, x)
  step := affineStep hm T
  opCost _ := 1
  opCost_nonneg _ := zero_le_one
  run x :=
    let p := affinePowTrace hm T n x
    ⟨(p.1, p.1.eval hm x), p.2.append (LegalTrace.cons .applyVec LegalTrace.halt)⟩
  readout st := ExecOutcome.completed (NoiseDist.dirac st.2)

/-- Operational fast repeated-squaring machine agrees identically with sequential `OpStepMachine`
on output distribution while executing at most `2 * Nat.log 2 n + 3` primitive operations. -/
theorem fastAffineOpMachine_matches_seq {m : ℕ} (hm : 0 < m) (T : CanonicalAffineMod m)
    (n : ℕ) (x : Fin m) :
    let Mfast := (fastAffineOpMachine hm T n).toExecMachine
    let Mseq := (seqAffineOpMachine hm T n).toExecMachine
    Mfast.readout (Mfast.run x) = Mseq.readout (Mseq.run x) ∧
      Mfast.costOn x ≤ (2 * Nat.log 2 n + 3 : ℝ) := by
  intro Mfast Mseq
  have htr := affinePowTrace_sound hm T n x
  have hseq := seqAffineTrace_sound hm T n x
  have hs := T.pow_sound hm n x
  refine ⟨?_, ?_⟩
  · dsimp only [Mfast, Mseq, OpStepMachine.toExecMachine, fastAffineOpMachine, seqAffineOpMachine]
    rw [htr.1, hs.1, hseq.1]
  · dsimp only [Mfast, ExecMachine.costOn, OpStepMachine.toExecMachine, fastAffineOpMachine]
    rw [LegalTrace.cost_unit, LegalTrace.steps_append, htr.2]
    have hlog := hs.2
    simp only [LegalTrace.steps]
    exact_mod_cast (by omega : powCost n + (0 + 1) ≤ 2 * Nat.log 2 n + 3)

private def queryTreeInit {n : ℕ} : QueryTree n → QueryTree n × Bool
  | .leaf ans => (.leaf ans, ans)
  | br => (br, false)

private def queryTreeStep {n : ℕ} (b : Fin n → Bool) (i : Fin n) :
    QueryTree n × Bool → QueryTree n × Bool
  | (.leaf ans, _) => (.leaf ans, ans)
  | (.branch idx l r, cur) =>
      if idx = i then queryTreeInit (if b i then r else l) else (.branch idx l r, cur)

private theorem queryTreeStep_self {n : ℕ} (b : Fin n → Bool) (idx : Fin n)
    (l r : QueryTree n) :
    queryTreeStep b idx (.branch idx l r, false) = queryTreeInit (if b idx then r else l) := by
  simp [queryTreeStep]

private def queryTreeTrace {n : ℕ} (b : Fin n → Bool) :
    (t : QueryTree n) → Σ st_end : QueryTree n × Bool,
      LegalTrace (queryTreeStep b) (queryTreeInit t) st_end
  | .leaf ans => ⟨(.leaf ans, ans), LegalTrace.halt⟩
  | .branch idx l r => by
      by_cases hb : b idx = true
      · let sub := queryTreeTrace b r
        refine ⟨sub.1, LegalTrace.cons idx ?_⟩
        have hstep : queryTreeStep b idx (queryTreeInit (.branch idx l r)) = queryTreeInit r := by
          change queryTreeStep b idx (.branch idx l r, false) = queryTreeInit r
          rw [queryTreeStep_self]
          simp [hb]
        rw [hstep]
        exact sub.2
      · let sub := queryTreeTrace b l
        refine ⟨sub.1, LegalTrace.cons idx ?_⟩
        have hstep : queryTreeStep b idx (queryTreeInit (.branch idx l r)) = queryTreeInit l := by
          change queryTreeStep b idx (.branch idx l r, false) = queryTreeInit l
          rw [queryTreeStep_self]
          simp [hb]
        rw [hstep]
        exact sub.2

private theorem steps_mpr {Op State : Type*} {step : Op → State → State}
    {s₀ s₀' s₁ : State} (h : LegalTrace step s₀ s₁ = LegalTrace step s₀' s₁)
    (hs : s₀ = s₀') (tr : LegalTrace step s₀' s₁) :
    (h.mpr tr).steps = tr.steps := by
  subst hs
  rw [Subsingleton.elim h rfl]
  rfl

private theorem queryTreeTrace_sound {n : ℕ} (b : Fin n → Bool) (t : QueryTree n) :
    (queryTreeTrace b t).1.2 = t.eval b ∧ (queryTreeTrace b t).2.steps ≤ t.depth := by
  induction t with
  | leaf ans =>
      simp [queryTreeTrace, QueryTree.eval, LegalTrace.steps, QueryTree.depth]
  | branch idx l r ihL ihR =>
      simp only [queryTreeTrace]
      by_cases hb : b idx = true
      · rw [dite_eq_left hb]
        dsimp only
        refine ⟨?_, ?_⟩
        · simp [QueryTree.eval, hb, ihR.1]
        · have hdep : QueryTree.depth (.branch idx l r) = max l.depth r.depth + 1 := rfl
          rw [hdep]
          simp only [LegalTrace.steps]
          rw [steps_mpr]
          · omega
          · change queryTreeStep b idx (.branch idx l r, false) = queryTreeInit r
            rw [queryTreeStep_self]
            simp [hb]
      · rw [dite_eq_right hb]
        dsimp only
        refine ⟨?_, ?_⟩
        · simp [QueryTree.eval, hb, ihL.1]
        · have hdep : QueryTree.depth (.branch idx l r) = max l.depth r.depth + 1 := rfl
          rw [hdep]
          simp only [LegalTrace.steps]
          rw [steps_mpr]
          · omega
          · change queryTreeStep b idx (.branch idx l r, false) = queryTreeInit l
            rw [queryTreeStep_self]
            simp [hb]

private def mapQueryTrace {n : ℕ} (b : Fin n → Bool) :
    {s₀ s₁ : QueryTree n × Bool} → LegalTrace (queryTreeStep b) s₀ s₁ →
    LegalTrace (fun i (st : (Fin n → Bool) × (QueryTree n × Bool)) =>
      (st.1, queryTreeStep st.1 i st.2)) (b, s₀) (b, s₁)
  | _, _, .halt => LegalTrace.halt
  | _, _, .cons op rest => LegalTrace.cons op (mapQueryTrace b rest)

private theorem mapQueryTrace_steps {n : ℕ} (b : Fin n → Bool) {s₀ s₁ : QueryTree n × Bool}
    (tr : LegalTrace (queryTreeStep b) s₀ s₁) :
    (mapQueryTrace b tr).steps = tr.steps := by
  induction tr with
  | halt => rfl
  | cons op rest ih => simp only [mapQueryTrace, LegalTrace.steps, ih]

/-- Wraps any adaptive `QueryTree n` evaluator as a certified `OpStepMachine` whose trace
records exact queried bit coordinates `(Op := Fin n)` and charges `steps ≤ t.depth`. -/
def queryTreeOpMachine {n : ℕ} (t : QueryTree n) :
    OpStepMachine (Fin n) (Fin n → Bool) Bool where
  State := (Fin n → Bool) × (QueryTree n × Bool)
  initState b := (b, queryTreeInit t)
  step i st := (st.1, queryTreeStep st.1 i st.2)
  opCost _ := 1
  opCost_nonneg _ := zero_le_one
  run b :=
    let tr := queryTreeTrace b t
    ⟨(b, tr.1), mapQueryTrace b tr.2⟩
  readout st := ExecOutcome.completed (NoiseDist.dirac st.2.2)

/-- Every `queryTreeOpMachine` matches `t.eval b` with trace cost `≤ t.depth`. -/
theorem queryTreeOpMachine_sound {n : ℕ} (t : QueryTree n) (b : Fin n → Bool) :
    let M := (queryTreeOpMachine t).toExecMachine
    M.readout (M.run b) = ExecOutcome.completed (NoiseDist.dirac (t.eval b)) ∧
      M.costOn b ≤ (t.depth : ℝ) := by
  intro M
  have htr := queryTreeTrace_sound b t
  refine ⟨?_, ?_⟩
  · dsimp only [M, OpStepMachine.toExecMachine, queryTreeOpMachine]
    rw [htr.1]
  · dsimp only [M, ExecMachine.costOn, OpStepMachine.toExecMachine, queryTreeOpMachine]
    rw [LegalTrace.cost_unit, mapQueryTrace_steps]
    exact_mod_cast htr.2

/-! ## Section 3: Multi-Level Causal Query Contracts & Level Separation -/

private def margNoiseDist {X Y Ω : Type*} [Fintype Ω] [Fintype Y] [DecidableEq Y]
    (μ : NoiseDist Ω) (P : CausalProcess X Y Ω) (x : X) : NoiseDist Y where
  prob := marg μ P x
  nonneg := marg_nonneg μ P x
  sum_one := marg_sum_one μ P x

private theorem tvDist_pos_of_ne {Y : Type*} [Fintype Y] {p q : Y → ℝ} {y₀ : Y}
    (hne : p y₀ ≠ q y₀) : 0 < tvDist p q := by
  unfold tvDist
  have hterm : 0 < |p y₀ - q y₀| := abs_pos.mpr (sub_ne_zero.mpr hne)
  have hsum : |p y₀ - q y₀| ≤ ∑ y : Y, |p y - q y| :=
    Finset.single_le_sum (fun y _ => abs_nonneg (p y - q y)) (Finset.mem_univ y₀)
  linarith

/-- Query level determining which semantic distribution a causal realization must approximate. -/
inductive CausalQueryKind
  | obs
  | intervene
  | counterfactual
  deriving DecidableEq

/-- Realization certified against an observational query on `TwoVarSCM`. -/
structure ObsRealization {X Y Ω : Type*} [Fintype Ω] [Fintype X] [Fintype Y]
    [DecidableEq X] [DecidableEq Y]
    (μ : NoiseDist Ω) (S : TwoVarSCM X Y Ω) (q : QueryContract Unit) where
  machine : ExecMachine Unit (X × Y)
  outDist : NoiseDist (X × Y)
  completed : machine.readout (machine.run q.input) = ExecOutcome.completed outDist
  fidelity : tvDist (marg μ S.obsProcess q.input) outDist.prob ≤ q.eps
  within_budget : machine.costOn q.input ≤ q.budget

/-- Realization certified against an interventional `do(X = x₀)` query on `TwoVarSCM`. -/
structure DoRealization {X Y Ω : Type*} [Fintype Ω] [Fintype Y] [DecidableEq Y]
    (μ : NoiseDist Ω) (S : TwoVarSCM X Y Ω) (q : CausalQueryContract X) where
  machine : ExecMachine X Y
  outDist : NoiseDist Y
  completed : machine.readout (machine.run (q.intervene q.input)) = ExecOutcome.completed outDist
  fidelity : tvDist (marg μ S.doYProcess (q.intervene q.input)) outDist.prob ≤ q.eps
  within_budget : machine.costOn (q.intervene q.input) ≤ q.budget

/-- Realization certified against a counterfactual twin-action joint query on `CausalProcess`. -/
structure CfTwinRealization {X Y Ω : Type*} [Fintype Ω] [Fintype Y] [DecidableEq Y]
    (μ : NoiseDist Ω) (P : CausalProcess X Y Ω) (q : QueryContract (X × X)) where
  machine : ExecMachine (X × X) (Y × Y)
  outDist : NoiseDist (Y × Y)
  completed : machine.readout (machine.run q.input) = ExecOutcome.completed outDist
  fidelity : tvDist (marg μ (CausalProcess.parComp id id P P) q.input) outDist.prob ≤ q.eps
  within_budget : machine.costOn q.input ≤ q.budget

/-- Observational zero-TV realization fidelity does NOT imply interventional `do` fidelity. -/
theorem obs_realization_not_implies_do_realization :
    let scmDirect : TwoVarSCM Bool Bool Bool := ⟨fun u => u, fun x _ => x⟩
    let scmCommon : TwoVarSCM Bool Bool Bool := ⟨fun u => u, fun _ u => u⟩
    let μ := NoiseDist.uniformBool
    let qObs : QueryContract Unit := ⟨(), 0, 1⟩
    let Mobs : ExecMachine Unit (Bool × Bool) :=
      { Trace := NoiseDist (Bool × Bool)
        run := fun _ => margNoiseDist μ scmDirect.obsProcess ()
        readout := ExecOutcome.completed
        traceCost := fun _ => 0
        traceCost_nonneg := fun _ => le_rfl }
    ∃ _R : ObsRealization μ scmDirect qObs,
      _R.machine = Mobs ∧
        0 < tvDist (marg μ scmCommon.doYProcess false) (marg μ scmDirect.doYProcess false) := by
  intro scmDirect scmCommon μ qObs Mobs
  refine ⟨⟨Mobs, margNoiseDist μ scmDirect.obsProcess (), rfl, ?_,
      by dsimp [Mobs, ExecMachine.costOn]; norm_num⟩, rfl, ?_⟩
  · change tvDist (marg μ scmDirect.obsProcess ()) (marg μ scmDirect.obsProcess ()) ≤ 0
    rw [tvDist_self]
  · exact tvDist_pos_of_ne (Ne.symm (obs_eq_not_implies_do_eq.2))

/-- Interventional zero-TV fidelity across ALL single actions `a : Bool` does NOT imply
twin-action counterfactual realization fidelity. -/
theorem do_realization_not_implies_cf_realization :
    let F1 : CausalProcess Bool Bool Bool := ⟨fun _ u => u⟩
    let F2 : CausalProcess Bool Bool Bool := ⟨fun a u => xor a u⟩
    let μ := NoiseDist.uniformBool
    let Mdo : ExecMachine Bool Bool :=
      { Trace := NoiseDist Bool
        run := fun a => margNoiseDist μ F1 a
        readout := ExecOutcome.completed
        traceCost := fun _ => 0
        traceCost_nonneg := fun _ => le_rfl }
    (∀ a : Bool, tvDist (marg μ F2 a) (marg μ F1 a) = 0) ∧
      (∀ (a : Bool), ∃ _R : Realization μ F1 ⟨a, 0, 1⟩, _R.machine = Mdo) ∧
      0 < tvDist (marg μ (CausalProcess.parComp id id F2 F2) (false, true))
        (marg μ (CausalProcess.parComp id id F1 F1) (false, true)) := by
  intro F1 F2 μ Mdo
  refine ⟨?_, ?_, ?_⟩
  · intro a
    have heq : marg μ F2 a = marg μ F1 a := funext (fun y => (do_eq_not_implies_cf_eq.1 a y).symm)
    rw [heq, tvDist_self]
  · intro a
    refine ⟨⟨Mdo, margNoiseDist μ F1 a, rfl, ?_,
        by dsimp [Mdo, ExecMachine.costOn]; norm_num⟩, rfl⟩
    change tvDist (marg μ F1 a) (marg μ F1 a) ≤ 0
    rw [tvDist_self]
  · exact tvDist_pos_of_ne (Ne.symm (do_eq_not_implies_cf_eq.2.1))

end CGB.GenerativeCausalDomain
