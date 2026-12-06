import CGBAxioms.GenerativeCausalDomain.V2_OrderedRecursionBridge
import CGBAxioms.GenerativeCausalDomain.V1_DirectedBilimit

/-! Candidate: enrich the existing DirectedEPSystem and BilimitObj with
ωQBS random elements. No duplicated order-only bilimit is introduced. -/
noncomputable section
open scoped Classical
namespace CGB.GenerativeCausalDomain
open OmegaCompletePartialOrder

namespace SemanticBilimit
variable {I : Type*} [Preorder I]

/-- The existing order-theoretic system, equipped with admissible stage
objects and random-element-preserving refinement arrows. -/
structure Presentation (S : DirectedEPSystem I) where
  obj : ∀ i, OmegaQBS (S.D i)
  e_mem : ∀ {i j : I} (h : i ≤ j) {a : ℝ → S.D i},
    a ∈ (obj i).M → ((S.ep h).e ∘ a) ∈ (obj j).M
  p_mem : ∀ {i j : I} (h : i ≤ j) {a : ℝ → S.D j},
    a ∈ (obj j).M → ((S.ep h).p ∘ a) ∈ (obj i).M

variable {S : DirectedEPSystem I}

/-- Compatible families with coordinatewise admissibility. The previous
order-level coordinatewise supremum already preserves compatibility. -/
def space (P : Presentation S) : OmegaQBS (BilimitObj S) where
  M := {a | ∀ i, (fun r => (a r).val i) ∈ (P.obj i).M}
  reparam ha hφ i := (P.obj i).reparam (ha i) hφ
  const x i := (P.obj i).const (x.val i)
  glue hP ha i := (P.obj i).glue hP (fun n => ha n i)
  ωSup_closed c hm hc i := by
    change (fun r => ωSup (⟨fun n => (c n r).val i, fun n m h => hm r h i⟩ : Chain (S.D i))) ∈ (P.obj i).M
    exact (P.obj i).ωSup_closed (fun n r => (c n r).val i) (fun r n m h => hm r h i) (fun n => hc n i)

def projection (P : Presentation S) (i : I) : OmegaQBSHom (space P) (P.obj i) where
  toHom := BilimitObj.projInf S i
  map_mem h := h i

def embedding (P : Presentation S) (i : I) : OmegaQBSHom (P.obj i) (space P) where
  toHom := BilimitObj.embInf S i
  map_mem {a} ha j := by
    let hk := Classical.choose_spec (S.directed i j)
    change (fun r => (S.ep hk.2).p ((S.ep hk.1).e (a r))) ∈ (P.obj j).M
    exact P.p_mem hk.2 (P.e_mem hk.1 ha)

/-- Every stage embeds and projects in the *same* ωQBS semantics. -/
def stageEP (P : Presentation S) (i : I) : OmegaSemanticEP (P.obj i) (space P) where
  e := embedding P i
  p := projection P i
  retract := (BilimitObj.bilimitEPPair S i).retract
  deflate := (BilimitObj.bilimitEPPair S i).deflate

/-- The compatible-family cone lifts admissible maps, not just bare values. -/
def coneHom {Z : Type*} [OmegaCompletePartialOrder Z] (oZ : OmegaQBS Z)
    (P : Presentation S) (f : ∀ i, OmegaQBSHom oZ (P.obj i))
    (hf : ∀ {i j : I} (h : i ≤ j) (z : Z), (S.ep h).p ((f j).toHom z) = (f i).toHom z) :
    OmegaQBSHom oZ (space P) where
  toHom := {
    toFun := fun z => ⟨fun i => (f i).toHom z, fun h => hf h z⟩
    monotone' := fun _ _ h i => (f i).toHom.monotone h
    map_ωSup' := by
      intro c
      ext i
      exact (f i).toHom.map_ωSup' c }
  map_mem ha i := (f i).map_mem ha

theorem cone_projection {Z : Type*} [OmegaCompletePartialOrder Z] (oZ : OmegaQBS Z)
    (P : Presentation S) (f : ∀ i, OmegaQBSHom oZ (P.obj i))
    (hf : ∀ {i j : I} (h : i ≤ j) (z : Z), (S.ep h).p ((f j).toHom z) = (f i).toHom z)
    (i : I) : (projection P i).comp (coneHom oZ P f hf) = f i := by
  apply OmegaQBSHom.ext
  intro z
  rfl

theorem cone_unique {Z : Type*} [OmegaCompletePartialOrder Z] {oZ : OmegaQBS Z}
    (P : Presentation S) (f g : OmegaQBSHom oZ (space P))
    (h : ∀ i, (projection P i).comp f = (projection P i).comp g) : f = g := by
  apply OmegaQBSHom.ext
  intro z
  ext i
  have he := congrArg (fun k : OmegaQBSHom oZ (P.obj i) => k.toHom z) (h i)
  exact he

/-! Cofinal recovery in `BilimitObj.bilimit_cofinal_chain_recovery` is unchanged:
the embeddings and projections in `stageEP` have exactly those underlying
maps. This constructs the inverse-limit universal property, not the complete
algebraic compactness theorem for locally continuous mixed-variance functors. -/
end SemanticBilimit
end CGB.GenerativeCausalDomain
