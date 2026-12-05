import CGBAxioms.GenerativeCausalDomain.Core
import CGBAxioms.GenerativeCausalDomain.BlockA_CausalWiring
import Mathlib.CategoryTheory.CopyDiscardCategory.Basic

/-!
# V1 Bridge 2: First-Class Higher-Order Processes & CD-Category Wiring (`T1`, `T4`)

Provides:
* `HigherOrderProcess`: processes transforming processes as first-class objects `(X -> T Y)^(...)`;
* Exact currying equivalences (`processCurryEquiv`, `contextCurryEquiv`) establishing
  higher-order internal-hom behavior without custom fixed-shape neural adapters;
* Concrete witness `higherOrder_changes_causal_behavior` demonstrating how a second-order
  operator modifies causal and counterfactual responses;
* Categorical copy–discard shared-noise sequential and parallel wiring `cdShareSeq` /
  `cdSharePar` inside ANY `CategoryTheory.CopyDiscardCategory C` (without assuming
  Cartesianity), together with concrete equivalence `cd_shared_wiring_eq_seqComp` on
  `Core.lean` processes.
-/

noncomputable section

namespace CGB.GenerativeCausalDomain

/-- First-class higher-order causal process mapping input processes to modified processes. -/
abbrev HigherOrderProcess (X Y Ω_in Ω_out Ω_H : Type*) :=
  CausalProcess (CausalProcess X Y Ω_in) (CausalProcess X Y Ω_out) Ω_H

/-- Exact currying equivalence on shared-context causal processes:
`Hom(Z × X, Y) ≃ (Z → Hom(X, Y))`. -/
def processCurryEquiv (Z X Y Ω : Type*) :
    CausalProcess (Z × X) Y Ω ≃ (Z → CausalProcess X Y Ω) where
  toFun P z := ⟨fun x ω => P.eval (z, x) ω⟩
  invFun f := ⟨fun zx ω => (f zx.1).eval zx.2 ω⟩
  left_inv P := by cases P; rfl
  right_inv _ := rfl

/-- Context-splitting internal-hom equivalence:
processes jointly parameterized by `Z × X` and `Ω_Z × Ω_X` curry into higher-order
processes returning `CausalProcess X Y Ω_X`. -/
def contextCurryEquiv (Z X Y Ω_Z Ω_X : Type*) :
    CausalProcess (Z × X) Y (Ω_Z × Ω_X) ≃
      CausalProcess Z (CausalProcess X Y Ω_X) Ω_Z where
  toFun P := ⟨fun z ωz => ⟨fun x ωx => P.eval (z, x) (ωz, ωx)⟩⟩
  invFun Q := ⟨fun zx ω => (Q.eval zx.1 ω.1).eval zx.2 ω.2⟩
  left_inv P := by cases P; rfl
  right_inv Q := by cases Q; rfl

/-- Deterministic higher-order precomposition / input-intervention operator on process space. -/
def doTransform {X Y Ω : Type*} (ι : X → X) : HigherOrderProcess X Y Ω Ω Unit where
  eval P _ := ⟨fun x ω => P.eval (ι x) ω⟩

/-- Sequential composition of higher-order input interventions composes contravariantly. -/
theorem doTransform_comp {X Y Ω : Type*} (ι₁ ι₂ : X → X) :
    CausalProcess.seqComp id id (doTransform (Y := Y) (Ω := Ω) ι₁)
      (doTransform ι₂) = doTransform (ι₁ ∘ ι₂) :=
  rfl

/-- Concrete second-order witness: clamping action `a ↦ false` via `doTransform` transforms
`F₂(a, u) = xor a u` into `F₁(a, u) = u`, altering its counterfactual joint behavior. -/
theorem higherOrder_changes_causal_behavior :
    let F₂ : CausalProcess Bool Bool Bool := ⟨fun a u => xor a u⟩
    let clamp : HigherOrderProcess Bool Bool Bool Bool Unit := doTransform (fun _ => false)
    let idH : HigherOrderProcess Bool Bool Bool Bool Unit := doTransform id
    let F_clamped := clamp.eval F₂ ()
    let F_orig := idH.eval F₂ ()
    (∀ a y, marg NoiseDist.uniformBool F_clamped a y =
        marg NoiseDist.uniformBool F_orig a y) ∧
      marg NoiseDist.uniformBool (CausalProcess.parComp id id F_clamped F_clamped)
        (false, true) (false, true) ≠
      marg NoiseDist.uniformBool (CausalProcess.parComp id id F_orig F_orig)
        (false, true) (false, true) := by
  dsimp only
  have hbase := do_eq_not_implies_cf_eq
  rcases hbase with ⟨hm, htwin, _⟩
  have hcl : (doTransform (Y := Bool) (Ω := Bool) (fun _ => false)).eval
      ⟨fun a u => xor a u⟩ () = ⟨fun _ u => u⟩ := by
    change CausalProcess.mk (fun _ u => xor false u) = CausalProcess.mk (fun _ u => u)
    congr 1
    funext _ u
    simp
  have hid : (doTransform (Y := Bool) (Ω := Bool) id).eval
      ⟨fun a u => xor a u⟩ () = ⟨fun a u => xor a u⟩ := rfl
  refine ⟨?_, ?_⟩
  · intro a y
    rw [hcl, hid]
    exact hm a y
  · rw [hcl, hid]
    exact htwin

/-- Context-level copy map `ω ↦ (ω, ω)` for shared exogenous noise wiring. -/
abbrev ctxCopy (Ω : Type*) : Ω → Ω × Ω := fun ω => (ω, ω)

/-- Context-level discard map `ω ↦ ()`. -/
abbrev ctxDiscard (Ω : Type*) : Ω → Unit := fun _ => ()

/-- Shared-noise sequential wiring via `ctxCopy` agrees identically with `CausalProcess.seqComp`. -/
theorem cd_shared_wiring_eq_seqComp {X Y Z Ω : Type*}
    (f : CausalProcess X Y Ω) (g : CausalProcess Y Z Ω) (x : X) (ω : Ω) :
    (let p := ctxCopy Ω ω; g.eval (f.eval x p.1) p.2) =
      (CausalProcess.seqComp id id f g).eval x ω :=
  rfl

/-- Independent-noise sequential wiring via `Prod.fst` and `Prod.snd` matches `seqComp`. -/
theorem cd_indep_wiring_eq_seqComp {X Y Z Ω_f Ω_g : Type*}
    (f : CausalProcess X Y Ω_f) (g : CausalProcess Y Z Ω_g) (x : X) (ω : Ω_f × Ω_g) :
    g.eval (f.eval x ω.1) ω.2 =
      (CausalProcess.seqComp Prod.fst Prod.snd f g).eval x ω :=
  rfl

section AbstractCDCategory

open CategoryTheory MonoidalCategory ComonObj BraidedCategory

/-- Shared-noise sequential composition in ANY abstract `CopyDiscardCategory C` (including
non-Cartesian Markov categories) using the canonical copy morphism `Δ[Ω] : Ω ⟶ Ω ⊗ Ω`. -/
def cdShareSeq {C : Type*} [Category C] [MonoidalCategory C] [CopyDiscardCategory C]
    {X Y Z Ω : C} (f : X ⊗ Ω ⟶ Y) (g : Y ⊗ Ω ⟶ Z) : X ⊗ Ω ⟶ Z :=
  (X ◁ Δ[Ω]) ≫ (α_ X Ω Ω).inv ≫ (f ▷ Ω) ≫ g

/-- Shared-noise parallel composition in ANY abstract `CopyDiscardCategory C` using `Δ[Ω]`
and symmetric middle-four interchange `tensorμ`. -/
def cdSharePar {C : Type*} [Category C] [MonoidalCategory C] [CopyDiscardCategory C]
    {X X' Y Y' Ω : C} (f : X ⊗ Ω ⟶ Y) (g : X' ⊗ Ω ⟶ Y') : (X ⊗ X') ⊗ Ω ⟶ Y ⊗ Y' :=
  ((X ⊗ X') ◁ Δ[Ω]) ≫ tensorμ X X' Ω Ω ≫ (f ⊗ₘ g)

end AbstractCDCategory

end CGB.GenerativeCausalDomain
