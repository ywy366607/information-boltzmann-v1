import CGBAxioms.GenerativeCausalDomain.V1C_OrderedPartiality

noncomputable section
open OmegaCompletePartialOrder
namespace CGB.GenerativeCausalDomain.OrderedPartiality
local instance restrictLiftCPO (X : Type*) [OmegaCompletePartialOrder X] :
    OmegaCompletePartialOrder (WithBot X) := orderedWithBotCPO X

variable {X Y : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
  {oX : OmegaQBS X} {oY : OmegaQBS Y}

/-- A lifted morphism that takes defined inputs to defined outputs restricts
to the old, unlifted ωQBS. No additional choice of plots is required. -/
def restrictDefined (f : OmegaQBSHom (liftOrdered oX) (liftOrdered oY))
    (hf : ∀ x : X, f.toHom (x : WithBot X) ≠ ⊥) : OmegaQBSHom oX oY := by
  let g : X → Y := fun x => (f.toHom (x : WithBot X)).unbot (hf x)
  have hg (x : X) : (g x : WithBot Y) = f.toHom (x : WithBot X) := WithBot.coe_unbot _ _
  have hm : Monotone g := by
    intro x y hxy
    apply WithBot.coe_le_coe.mp
    rw [hg, hg]
    exact f.toHom.monotone (WithBot.coe_le_coe.mpr hxy)
  let G : X →o Y := ⟨g, hm⟩
  refine ⟨⟨G, ?_⟩, ?_⟩
  · intro c
    apply WithBot.coe_injective
    change (g (ωSup c) : WithBot Y) = (pureHom oY).toHom.toFun (ωSup (c.map G))
    rw [(pureHom oY).toHom.map_ωSup', hg]
    let e := (pureHom oX).toHom.toOrderHom
    have he := (pureHom oX).toHom.map_ωSup' c
    change ((ωSup c : X) : WithBot X) = ωSup (c.map e) at he
    rw [he]
    change f.toHom.toFun (ωSup (c.map e)) = _
    rw [f.toHom.map_ωSup']
    apply congrArg (fun c' : Chain (WithBot Y) => ωSup c')
    apply Chain.ext
    funext n
    exact (hg (c n)).symm
  · intro α hα
    have hplot := f.map_mem ((pureHom oX).map_mem hα)
    change (fun r => f.toHom (α r : WithBot X)) ∈ (liftQBS oY.toQBS).M at hplot
    obtain ⟨b, hb, he⟩ := hplot.2 ⟨g (α 0)⟩
    have h : (fun r => g (α r)) = b := by
      funext r
      exact WithBot.coe_injective ((hg (α r)).trans (he r (hf (α r))))
    change (fun r => g (α r)) ∈ oY.M
    rw [h]
    exact hb

@[simp] theorem restrictDefined_coe (f : OmegaQBSHom (liftOrdered oX) (liftOrdered oY))
    (hf : ∀ x : X, f.toHom (x : WithBot X) ≠ ⊥) (x : X) :
    ((restrictDefined f hf).toHom x : WithBot Y) = f.toHom (x : WithBot X) :=
  WithBot.coe_unbot _ _

theorem preserves_defined_of_inverse (f : OmegaQBSHom (liftOrdered oX) (liftOrdered oY))
    (g : OmegaQBSHom (liftOrdered oY) (liftOrdered oX)) (h : g.comp f = OmegaQBSHom.id _)
    (hg : g.toHom ⊥ = ⊥) (x : X) : f.toHom (x : WithBot X) ≠ ⊥ := by
  intro he
  have hi := congrArg (fun k : OmegaQBSHom (liftOrdered oX) (liftOrdered oX) =>
    k.toHom (x : WithBot X)) h
  change g.toHom (f.toHom (x : WithBot X)) = (x : WithBot X) at hi
  rw [he, hg] at hi
  exact WithBot.coe_ne_bot hi.symm

end CGB.GenerativeCausalDomain.OrderedPartiality
