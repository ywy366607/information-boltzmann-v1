import CGBAxioms.GenerativeCausalDomain.V4_StatisticalBind
import CGBAxioms.GenerativeCausalDomain.V3_SemanticBilimit

/-! Candidate V4: preservation of identity recovery by T and the mixed-variance
exponential, and an explicit comparison isomorphism for recovering EP cones.
The original unlifted recursive type equation still needs the partial-map
category, coproduct construction and the iterated mixed-variance chain. -/
noncomputable section
open OmegaCompletePartialOrder
open scoped ENNReal Classical
namespace CGB.GenerativeCausalDomain

namespace RandomizedExpectation
local instance : OmegaCompletePartialOrder ℝ≥0∞ := scalarCPO
local instance (X : Type*) [OmegaCompletePartialOrder X] :
    OmegaCompletePartialOrder (WithBot X) := OrderedPartiality.orderedWithBotCPO X
local instance {A : Type*} [OmegaCompletePartialOrder A] (s : Set (ℝ → A)) :
    OmegaCompletePartialOrder (GeneratedOmegaQBS.Carrier s) := GeneratedOmegaQBS.carrierCPO s

/-- A locally continuous functor preserves a chain of deflations recovering
identity. This uses V3's local continuity, not a new preservation axiom. -/
theorem statistical_recovery {X : Type*} [OmegaCompletePartialOrder X] (oX : OmegaQBS X)
    (c : Chain (OmegaQBSHom oX oX)) (hc : ωSup c = OmegaQBSHom.id oX) :
    ωSup (c.map ⟨statisticalMap, fun _ _ h => statisticalMap_mono h⟩) =
      OmegaQBSHom.id (statisticalSpace oX) := by
  rw [← statisticalMap_ωSup, hc, statisticalMap_id]
end RandomizedExpectation

namespace OmegaSemanticEP

/-- Diagonal approximation in a mixed-variance exponential: sandwich by
input/output deflations. Both deflations are increasing here, even though
the embeddings/projections occupy opposite positions. -/
def exponentialApproxChain {X Y : Type*} [OmegaCompletePartialOrder X]
    [OmegaCompletePartialOrder Y] {oX : OmegaQBS X} {oY : OmegaQBS Y}
    (c : Chain (OmegaQBSHom oX oX)) (d : Chain (OmegaQBSHom oY oY)) :
    Chain (OmegaQBSHom (OmegaQBS.exp oX oY) (OmegaQBS.exp oX oY)) :=
  ⟨fun n => sandwich (c n) (d n), fun i j hij f x => by
    change (d i).toHom (f.toHom ((c i).toHom x)) ≤ (d j).toHom (f.toHom ((c j).toHom x))
    exact le_trans (d.monotone hij _) ((d j).toHom.monotone (f.toHom.monotone (c.monotone hij x)))⟩

/-- If both component approximation chains recover identity, their diagonal
sandwich chain recovers every higher-order map, not just each finite example.
The max(i,j) argument avoids interchanging two unrelated limits. -/
theorem exponential_recovery {X Y : Type*} [OmegaCompletePartialOrder X]
    [OmegaCompletePartialOrder Y] (oX : OmegaQBS X) (oY : OmegaQBS Y)
    (c : Chain (OmegaQBSHom oX oX)) (d : Chain (OmegaQBSHom oY oY))
    (hc : ωSup c = OmegaQBSHom.id oX) (hd : ωSup d = OmegaQBSHom.id oY) :
    ωSup (exponentialApproxChain c d) = OmegaQBSHom.id (OmegaQBS.exp oX oY) := by
  apply OmegaQBSHom.ext
  intro f
  apply OmegaQBSHom.ext
  intro x
  let dx : Chain X := ⟨fun n => (c n).toHom x,fun _ _ h => c.monotone h x⟩
  let diag : Chain Y := ⟨fun n => (d n).toHom (f.toHom ((c n).toHom x)),fun i j hij =>
    le_trans (d.monotone hij _) ((d j).toHom.monotone (f.toHom.monotone (c.monotone hij x)))⟩
  have hx : ωSup dx = x := congrArg (fun g : OmegaQBSHom oX oX => g.toHom x) hc
  have hy (y : Y) : ωSup (⟨fun n => (d n).toHom y,fun _ _ h => d.monotone h y⟩ : Chain Y) = y :=
    congrArg (fun g : OmegaQBSHom oY oY => g.toHom y) hd
  have hcl (n : ℕ) (x' : X) : (c n).toHom x' ≤ x' := by
    have h := le_ωSup c n
    rw [hc] at h
    exact h x'
  have hdl (n : ℕ) (y : Y) : (d n).toHom y ≤ y := by
    have h := le_ωSup d n
    rw [hd] at h
    exact h y
  change ωSup diag = f.toHom x
  apply le_antisymm
  · apply ωSup_le
    intro n
    exact le_trans (hdl n _) (f.toHom.monotone (hcl n x))
  · calc
      f.toHom x = f.toHom (ωSup dx) := congrArg f.toHom hx.symm
      _ = ωSup (dx.map f.toHom.toOrderHom) := f.toHom.map_ωSup' dx
      _ ≤ ωSup diag := by
        apply ωSup_le
        intro i
        let y := f.toHom ((c i).toHom x)
        let dy : Chain Y := ⟨fun j => (d j).toHom y,fun _ _ h => d.monotone h y⟩
        change y ≤ ωSup diag
        calc
          y = ωSup dy := (hy y).symm
          _ ≤ ωSup diag := by
            apply ωSup_le
            intro j
            let n := max i j
            exact le_trans (d.monotone (le_max_right i j) y)
              (le_trans ((d n).toHom.monotone (f.toHom.monotone (c.monotone (le_max_left i j) x)))
                (le_ωSup diag n))

/-- EP maps are adjoint at the order level. This is derived from retract and
deflate, and will give embedding coherence from projection coherence. -/
theorem adjunction {X Y : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    {oX : OmegaQBS X} {oY : OmegaQBS Y} (E : OmegaSemanticEP oX oY) (x : X) (y : Y) :
    E.e.toHom x ≤ y ↔ x ≤ E.p.toHom y := by
  constructor
  · intro h
    have h' := E.p.toHom.monotone h
    rwa [E.retract] at h'
  · intro h
    exact le_trans (E.e.toHom.monotone h) (E.deflate y)
end OmegaSemanticEP

namespace SemanticBilimit

/-- A recovering cone for the existing natural-number EP system. The last
condition is the identity recovery property expressed by its universal
upper-bound clause, not a hypothesis asserting an isomorphism. -/
structure RecoveringCone {S : DirectedEPSystem ℕ} (P : Presentation S)
    {A : Type*} [OmegaCompletePartialOrder A] (oA : OmegaQBS A) where
  stage : ∀ n, OmegaSemanticEP (P.obj n) oA
  project_coherent : ∀ {i j : ℕ} (h : i ≤ j) (x : A),
    (S.ep h).p ((stage j).p.toHom x) = (stage i).p.toHom x
  recover : ∀ x y : A, (∀ n, (stage n).e.toHom ((stage n).p.toHom x) ≤ y) → x ≤ y

variable {S : DirectedEPSystem ℕ} {P : Presentation S}
variable {A : Type*} [OmegaCompletePartialOrder A] {oA : OmegaQBS A}

/-- The left adjoints are forced by the coherent right adjoints. -/
theorem RecoveringCone.embedding_coherent (C : RecoveringCone P oA) {i j : ℕ}
    (h : i ≤ j) (x : S.D i) :
    (C.stage i).e.toHom x = (C.stage j).e.toHom ((S.ep h).e x) := by
  have ha (y : A) : (C.stage i).e.toHom x ≤ y ↔ (C.stage j).e.toHom ((S.ep h).e x) ≤ y := by
    rw [OmegaSemanticEP.adjunction (C.stage i),OmegaSemanticEP.adjunction (C.stage j),
      ← C.project_coherent h y]
    constructor
    · intro hx
      exact le_trans ((S.ep h).e.monotone hx) ((S.ep h).deflate _)
    · intro hx
      have hz := (S.ep h).p.monotone hx
      rwa [(S.ep h).retract] at hz
  exact le_antisymm ((ha _).2 le_rfl) ((ha _).1 le_rfl)

def RecoveringCone.toLimit (C : RecoveringCone P oA) : OmegaQBSHom oA (space P) :=
  coneHom oA P (fun n => (C.stage n).p) C.project_coherent

def RecoveringCone.fromLimitChain (C : RecoveringCone P oA) :
    Chain (OmegaQBSHom (space P) oA) :=
  ⟨fun n => (C.stage n).e.comp (projection P n),fun i j hij z => by
    change (C.stage i).e.toHom (z.val i) ≤ (C.stage j).e.toHom (z.val j)
    rw [C.embedding_coherent hij,← z.compat hij]
    exact (C.stage j).e.toHom.monotone ((S.ep hij).deflate (z.val j))⟩

def RecoveringCone.fromLimit (C : RecoveringCone P oA) : OmegaQBSHom (space P) oA :=
  ωSup C.fromLimitChain

/-- Recovery and the stage deflation laws give one inverse directly. -/
theorem RecoveringCone.from_to (C : RecoveringCone P oA) :
    C.fromLimit.comp C.toLimit = OmegaQBSHom.id oA := by
  apply OmegaQBSHom.ext
  intro x
  let d : Chain A := ⟨fun n => (C.fromLimitChain n).toHom (C.toLimit.toHom x),
    fun _ _ h => C.fromLimitChain.monotone h _⟩
  change ωSup d = x
  have he (n : ℕ) : d n = (C.stage n).e.toHom ((C.stage n).p.toHom x) := rfl
  apply le_antisymm
  · apply ωSup_le
    intro n
    rw [he]
    exact (C.stage n).deflate x
  · apply C.recover
    intro n
    rw [← he]
    exact le_ωSup d n

/-- The opposite inverse is proved coordinatewise, by eventual exactness of
projections and continuity of each coordinate. -/
theorem RecoveringCone.to_from (C : RecoveringCone P oA) :
    C.toLimit.comp C.fromLimit = OmegaQBSHom.id (space P) := by
  apply OmegaQBSHom.ext
  intro z
  ext i
  let d : Chain A := ⟨fun n => (C.fromLimitChain n).toHom z,fun _ _ h => C.fromLimitChain.monotone h z⟩
  change (C.stage i).p.toHom.toFun (ωSup d) = z.val i
  rw [(C.stage i).p.toHom.map_ωSup' d]
  have htail (j : ℕ) (hij : i ≤ j) : (C.stage i).p.toHom (d j) = z.val i := by
    change (C.stage i).p.toHom ((C.stage j).e.toHom (z.val j)) = z.val i
    rw [← C.project_coherent hij,(C.stage j).retract,z.compat hij]
  apply le_antisymm
  · apply ωSup_le
    intro j
    change (C.stage i).p.toHom (d j) ≤ z.val i
    by_cases h : i ≤ j
    · exact (htail j h).le
    · exact le_trans ((C.stage i).p.toHom.monotone (d.monotone (Nat.le_of_lt (Nat.lt_of_not_ge h))))
        (htail i le_rfl).le
  · have hh := le_ωSup (d.map (C.stage i).p.toHom.toOrderHom) i
    change (C.stage i).p.toHom (d i) ≤ _ at hh
    rwa [htail i le_rfl] at hh

/-- Thus any recovering cone on the same stages is genuinely isomorphic to
the existing semantic bilimit, via two admissible inverse maps. -/
theorem RecoveringCone.iso (C : RecoveringCone P oA) :
    ∃ (fold : OmegaQBSHom (space P) oA) (unfold : OmegaQBSHom oA (space P)),
      fold.comp unfold = OmegaQBSHom.id oA ∧ unfold.comp fold = OmegaQBSHom.id (space P) :=
  ⟨C.fromLimit,C.toLimit,C.from_to,C.to_from⟩

end SemanticBilimit
end CGB.GenerativeCausalDomain
