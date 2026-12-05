import CGBAxioms.GenerativeCausalDomain.Core
import CGBAxioms.GenerativeCausalDomain.V1_HybridMeasureBridge
import Mathlib.MeasureTheory.Constructions.BorelSpace.Basic

/-!
# V1B: Concrete Quasi-Borel Space (QBS) Model & Cartesian Closedness (`T1`)

Provides a concrete, zero-`sorry` Lean 4 model of Heunen–Kammar–Staton Quasi-Borel Spaces:
* `QBS X`: set of admissible random elements `ℝ → X` closed under measurable
  reparameterization, constants, and countable measurable gluing;
* `QBS.ofMeasurable`: embeds every `MeasurableSpace` (including `ℝ`, finite spaces, and
  `HybridSpace 𝒢 Θ`) as a `QBS`;
* `QBS.prod` and `QBS.exp` with `qbsEval` and exact Cartesian closedness `qbsCurryEquiv`;
* `CausalProcess.toQBSHom` and curried `CausalProcess.toQBSRandomFun`, lifting `Core.lean`
  processes faithfully into the Cartesian-closed QBS category.
-/

noncomputable section

namespace CGB.GenerativeCausalDomain

/-- Quasi-Borel Space structure on carrier `X` via admissible random elements `ℝ → X`. -/
structure QBS (X : Type*) where
  /-- Set of admissible random elements `ℝ → X`. -/
  M : Set (ℝ → X)
  /-- Closure under precomposition with measurable maps `ℝ → ℝ`. -/
  reparam : ∀ {α : ℝ → X} {φ : ℝ → ℝ}, α ∈ M → Measurable φ → (α ∘ φ) ∈ M
  /-- Closure under all constant random elements. -/
  const : ∀ x : X, (fun _ : ℝ => x) ∈ M
  /-- Closure under countable measurable partitioning and gluing. -/
  glue : ∀ {P : ℝ → ℕ} {α : ℕ → ℝ → X},
    Measurable P → (∀ n, α n ∈ M) → (fun r => α (P r) r) ∈ M

/-- Morphism between two Quasi-Borel Spaces preserving admissible random elements. -/
@[ext]
structure QBSHom {X Y : Type*} (qX : QBS X) (qY : QBS Y) where
  /-- Underlying carrier map. -/
  toFun : X → Y
  /-- Preservation of admissible random elements. -/
  map_mem : ∀ {α : ℝ → X}, α ∈ qX.M → (toFun ∘ α) ∈ qY.M

namespace QBSHom

/-- Identity QBS morphism. -/
def id {X : Type*} (qX : QBS X) : QBSHom qX qX where
  toFun x := x
  map_mem h := h

/-- Composition of QBS morphisms. -/
def comp {X Y Z : Type*} {qX : QBS X} {qY : QBS Y} {qZ : QBS Z}
    (g : QBSHom qY qZ) (f : QBSHom qX qY) : QBSHom qX qZ where
  toFun x := g.toFun (f.toFun x)
  map_mem h := g.map_mem (f.map_mem h)

end QBSHom

namespace QBS

/-- Canonical QBS induced by any `MeasurableSpace X`: random elements are measurable `ℝ → X`. -/
def ofMeasurable (X : Type*) [MeasurableSpace X] : QBS X where
  M := {α : ℝ → X | Measurable α}
  reparam hα hφ := hα.comp hφ
  const _ := measurable_const
  glue := fun {P α} hP hα s hs => by
    have hpre : (fun r => α (P r) r) ⁻¹' s = ⋃ n : ℕ, (P ⁻¹' {n}) ∩ ((α n) ⁻¹' s) := by
      ext r
      simp only [Set.mem_preimage, Set.mem_iUnion, Set.mem_inter_iff, Set.mem_singleton_iff]
      exact ⟨fun h => ⟨P r, rfl, h⟩, fun ⟨n, hPn, hαn⟩ => hPn ▸ hαn⟩
    rw [hpre]
    exact MeasurableSet.iUnion (fun n =>
      (hP (measurableSet_singleton n)).inter (hα n hs))

/-- Standard real QBS `QBS.ofMeasurable ℝ`. -/
abbrev real : QBS ℝ := ofMeasurable ℝ

/-- Discrete–continuous coproduct `HybridSpace 𝒢 Θ` forms a legitimate QBS object. -/
abbrev hybrid {𝒢 : Type*} {Θ : 𝒢 → Type*} [∀ G, MeasurableSpace (Θ G)] :
    QBS (HybridSpace 𝒢 Θ) :=
  ofMeasurable (HybridSpace 𝒢 Θ)

/-- Product QBS `qX × qY`. -/
def prod {X Y : Type*} (qX : QBS X) (qY : QBS Y) : QBS (X × Y) where
  M := {α : ℝ → X × Y | (Prod.fst ∘ α) ∈ qX.M ∧ (Prod.snd ∘ α) ∈ qY.M}
  reparam hα hφ := ⟨qX.reparam hα.1 hφ, qY.reparam hα.2 hφ⟩
  const p := ⟨qX.const p.1, qY.const p.2⟩
  glue hP hα :=
    ⟨qX.glue hP (fun n => (hα n).1), qY.glue hP (fun n => (hα n).2)⟩

/-- First projection out of `QBS.prod`. -/
def qbsFst {X Y : Type*} (qX : QBS X) (qY : QBS Y) : QBSHom (prod qX qY) qX where
  toFun := Prod.fst
  map_mem h := h.1

/-- Second projection out of `QBS.prod`. -/
def qbsSnd {X Y : Type*} (qX : QBS X) (qY : QBS Y) : QBSHom (prod qX qY) qY where
  toFun := Prod.snd
  map_mem h := h.2

/-- Universal product pairing in QBS. -/
def qbsPair {Z X Y : Type*} {qZ : QBS Z} {qX : QBS X} {qY : QBS Y}
    (f : QBSHom qZ qX) (g : QBSHom qZ qY) : QBSHom qZ (prod qX qY) where
  toFun z := (f.toFun z, g.toFun z)
  map_mem h := ⟨f.map_mem h, g.map_mem h⟩

/-- Internal function space (exponential object) `qY ^ qX` in QBS. -/
def exp {X Y : Type*} (qX : QBS X) (qY : QBS Y) : QBS (QBSHom qX qY) where
  M := {β : ℝ → QBSHom qX qY |
    ∀ (φ : ℝ → ℝ) (α : ℝ → X), Measurable φ → α ∈ qX.M →
      (fun r => (β (φ r)).toFun (α r)) ∈ qY.M}
  reparam hβ hψ φ α hφ hα :=
    hβ _ α (hψ.comp hφ) hα
  const f _φ _α _hφ hα := f.map_mem hα
  glue hP hβ φ α hφ hα :=
    qY.glue (hP.comp hφ) (fun n => hβ n φ α hφ hα)

/-- Evaluation QBS morphism `(qY ^ qX) × qX → qY`. -/
def qbsEval {X Y : Type*} (qX : QBS X) (qY : QBS Y) :
    QBSHom (prod (exp qX qY) qX) qY where
  toFun p := p.1.toFun p.2
  map_mem h := h.1 id _ measurable_id h.2

/-- Exact Cartesian closedness equivalence `Hom(Z × X, Y) ≃ Hom(Z, Y^X)` in QBS. -/
def qbsCurryEquiv {Z X Y : Type*} (qZ : QBS Z) (qX : QBS X) (qY : QBS Y) :
    QBSHom (prod qZ qX) qY ≃ QBSHom qZ (exp qX qY) where
  toFun f :=
    { toFun := fun z =>
        { toFun := fun x => f.toFun (z, x)
          map_mem := fun hα => f.map_mem ⟨qZ.const z, hα⟩ }
      map_mem := fun hαZ φ αX hφ hαX =>
        f.map_mem ⟨qZ.reparam hαZ hφ, hαX⟩ }
  invFun g :=
    { toFun := fun zx => (g.toFun zx.1).toFun zx.2
      map_mem := fun h => (g.map_mem h.1) id _ measurable_id h.2 }
  left_inv f := by ext ⟨z, x⟩; rfl
  right_inv g := by ext z x; rfl

end QBS

namespace CausalProcess

/-- Lifts any finite/discrete `CausalProcess X Y Ω` into a `QBSHom` out of `Ω × X`. -/
def toQBSHom {X Y Ω : Type*}
    [MeasurableSpace X] [DiscreteMeasurableSpace X]
    [MeasurableSpace Y]
    [MeasurableSpace Ω] [DiscreteMeasurableSpace Ω] [Countable Ω]
    (P : CausalProcess X Y Ω) :
    QBSHom (QBS.prod (QBS.ofMeasurable Ω) (QBS.ofMeasurable X)) (QBS.ofMeasurable Y) where
  toFun wx := P.eval wx.2 wx.1
  map_mem h := by
    intro s hs
    have h1 : Measurable (fun r => (Prod.fst ∘ _) r) := h.1
    have h2 : Measurable (fun r => (Prod.snd ∘ _) r) := h.2
    have hprod : Measurable (fun r => ((Prod.fst ∘ _) r, (Prod.snd ∘ _) r)) := h1.prodMk h2
    have hmap : Measurable (fun wx : Ω × X => P.eval wx.2 wx.1) :=
      measurable_from_prod_countable_right (fun _ _ _ => MeasurableSet.of_discrete)
    exact (hmap.comp hprod) hs

/-- Curried higher-order QBS random function `Ω →_qbs (Y ^ X)` representing `P` as a
first-class higher-order random object. -/
def toQBSRandomFun {X Y Ω : Type*}
    [MeasurableSpace X] [DiscreteMeasurableSpace X]
    [MeasurableSpace Y]
    [MeasurableSpace Ω] [DiscreteMeasurableSpace Ω] [Countable Ω]
    (P : CausalProcess X Y Ω) :
    QBSHom (QBS.ofMeasurable Ω) (QBS.exp (QBS.ofMeasurable X) (QBS.ofMeasurable Y)) :=
  (QBS.qbsCurryEquiv (QBS.ofMeasurable Ω) (QBS.ofMeasurable X) (QBS.ofMeasurable Y)) P.toQBSHom

end CausalProcess

end CGB.GenerativeCausalDomain
