import CGBAxioms.GenerativeCausalDomain.Core

/-!
# V1 Bridge 3: Directed Bilimits, Cofinal Recovery & Recursive ωCPO Domains (`T2`, `T3`)

Generalizes `EPPair` from `Core.lean` to arbitrary directed partial orders (`DirectedEPSystem`),
constructs the bilimit domain `BilimitObj S` with its canonical `OmegaCompletePartialOrder`,
proves `bilimit_cofinal_chain_recovery` (`id = ⊔_n (e_n^∞ ∘ p_n^∞)`), and connects finite
`Core.lean` processes (`CausalProcess.toPartMap`) into the Kleene least-fixed-point domain
`PartDomain X Y Ω` for recursive unfolding (`T2`).
-/

noncomputable section

namespace CGB.GenerativeCausalDomain

open OmegaCompletePartialOrder

/-- Directed inverse/direct system of ωCPOs connected by functorial embedding–projection pairs. -/
structure DirectedEPSystem (I : Type*) [Preorder I] where
  /-- Any two resolution indices admit a common upper refinement index. -/
  directed : ∀ i j : I, ∃ k : I, i ≤ k ∧ j ≤ k
  /-- Family of domain approximations indexed by `I`. -/
  D : I → Type*
  /-- Each resolution stage carries an ω-complete partial order. -/
  instCPO : ∀ i, OmegaCompletePartialOrder (D i)
  /-- Embedding–projection pair for every refinement step `i ≤ j`. -/
  ep : ∀ {i j : I}, i ≤ j → @EPPair (D i) (D j) (instCPO i) (instCPO j)
  /-- Identity refinement acts as the identity EP pair. -/
  ep_id : ∀ i, (ep (le_refl i)).e = ContinuousHom.id ∧ (ep (le_refl i)).p = ContinuousHom.id
  /-- Embeddings compose functorially. -/
  ep_comp_e : ∀ {i j k : I} (hij : i ≤ j) (hjk : j ≤ k) (x : D i),
    (ep hjk).e ((ep hij).e x) = (ep (hij.trans hjk)).e x
  /-- Projections compose contravariantly and functorially. -/
  ep_comp_p : ∀ {i j k : I} (hij : i ≤ j) (hjk : j ≤ k) (z : D k),
    (ep hij).p ((ep hjk).p z) = (ep (hij.trans hjk)).p z

attribute [instance] DirectedEPSystem.instCPO

/-- Projective/bilimit domain consisting of mutually compatible families across all `i : I`. -/
@[ext]
structure BilimitObj {I : Type*} [Preorder I] (S : DirectedEPSystem I) where
  /-- Value at each local resolution index `i`. -/
  val : ∀ i : I, S.D i
  /-- Mutual projection compatibility across any refinement edge `i ≤ j`. -/
  compat : ∀ {i j : I} (h : i ≤ j), (S.ep h).p (val j) = val i

namespace BilimitObj

variable {I : Type*} [Preorder I] {S : DirectedEPSystem I}

instance : PartialOrder (BilimitObj S) :=
  PartialOrder.lift BilimitObj.val (fun a b h => by ext i; exact congrFun h i)

private theorem le_iff_val {a b : BilimitObj S} : a ≤ b ↔ ∀ i, a.val i ≤ b.val i :=
  Iff.rfl

private def projOrderHom (S : DirectedEPSystem I) (i : I) : BilimitObj S →o S.D i where
  toFun y := y.val i
  monotone' _ _ h := h i

/-- Coordinatewise `ωSup` on `BilimitObj S`, preserving projection compatibility via continuity. -/
def bilimitωSup (c : Chain (BilimitObj S)) : BilimitObj S where
  val i := ωSup (c.map (projOrderHom S i))
  compat {i j} h := by
    let p_ij := (S.ep h).p
    change p_ij.toFun (ωSup (c.map (projOrderHom S j))) = ωSup (c.map (projOrderHom S i))
    rw [p_ij.map_ωSup' (c.map (projOrderHom S j))]
    congr 1
    ext n
    exact (c n).compat h

instance instOmegaCPO : OmegaCompletePartialOrder (BilimitObj S) where
  ωSup := bilimitωSup
  le_ωSup c n i := le_ωSup (c.map (projOrderHom S i)) n
  ωSup_le _ x hx i := ωSup_le _ (x.val i) (fun n => hx n i)

/-- Canonical Scott-continuous projection from `BilimitObj S` to resolution stage `S.D i`. -/
def projInf (S : DirectedEPSystem I) (i : I) : BilimitObj S →𝒄 S.D i where
  toOrderHom := projOrderHom S i
  map_ωSup' _ := rfl

private theorem embCoord_indep (S : DirectedEPSystem I) {i j k₁ k₂ : I}
    (hik₁ : i ≤ k₁) (hjk₁ : j ≤ k₁) (hik₂ : i ≤ k₂) (hjk₂ : j ≤ k₂) (x : S.D i) :
    (S.ep hjk₁).p ((S.ep hik₁).e x) = (S.ep hjk₂).p ((S.ep hik₂).e x) := by
  obtain ⟨k₃, hk₁₃, hk₂₃⟩ := S.directed k₁ k₂
  have h1 : (S.ep hjk₁).p ((S.ep hik₁).e x) =
      (S.ep (hjk₁.trans hk₁₃)).p ((S.ep (hik₁.trans hk₁₃)).e x) := by
    rw [← S.ep_comp_e hik₁ hk₁₃ x, ← S.ep_comp_p hjk₁ hk₁₃, (S.ep hk₁₃).retract]
  have h2 : (S.ep hjk₂).p ((S.ep hik₂).e x) =
      (S.ep (hjk₂.trans hk₂₃)).p ((S.ep (hik₂.trans hk₂₃)).e x) := by
    rw [← S.ep_comp_e hik₂ hk₂₃ x, ← S.ep_comp_p hjk₂ hk₂₃, (S.ep hk₂₃).retract]
  exact h1.trans h2.symm

private def embVal (S : DirectedEPSystem I) (i : I) (x : S.D i) (j : I) : S.D j :=
  let hk := Classical.choose_spec (S.directed i j)
  (S.ep hk.2).p ((S.ep hk.1).e x)

private theorem embVal_compat (S : DirectedEPSystem I) (i : I) (x : S.D i)
    {j₁ j₂ : I} (hj : j₁ ≤ j₂) :
    (S.ep hj).p (embVal S i x j₂) = embVal S i x j₁ := by
  have hk₂ := Classical.choose_spec (S.directed i j₂)
  dsimp [embVal]
  rw [S.ep_comp_p hj hk₂.2]
  exact embCoord_indep S hk₂.1 (hj.trans hk₂.2)
    (Classical.choose_spec (S.directed i j₁)).1
    (Classical.choose_spec (S.directed i j₁)).2 x

private def embOrderHom (S : DirectedEPSystem I) (i : I) : S.D i →o BilimitObj S where
  toFun x := ⟨embVal S i x, fun h => embVal_compat S i x h⟩
  monotone' _ _ hxy j := by
    let hk := Classical.choose_spec (S.directed i j)
    exact (S.ep hk.2).p.monotone ((S.ep hk.1).e.monotone hxy)

/-- Canonical Scott-continuous embedding from stage `S.D i` into the bilimit `BilimitObj S`. -/
def embInf (S : DirectedEPSystem I) (i : I) : S.D i →𝒄 BilimitObj S where
  toOrderHom := embOrderHom S i
  map_ωSup' c := by
    ext j
    let hk := Classical.choose_spec (S.directed i j)
    change (S.ep hk.2).p.toFun ((S.ep hk.1).e.toFun (ωSup c)) =
      ωSup ((c.map (embOrderHom S i)).map (projOrderHom S j))
    rw [(S.ep hk.1).e.map_ωSup', (S.ep hk.2).p.map_ωSup']
    congr 1

/-- Every stage `S.D i` forms a valid `EPPair` with the global bilimit `BilimitObj S`. -/
def bilimitEPPair (S : DirectedEPSystem I) (i : I) : EPPair (S.D i) (BilimitObj S) where
  e := embInf S i
  p := projInf S i
  retract x := by
    let k := Classical.choose (S.directed i i)
    have hk := Classical.choose_spec (S.directed i i)
    change (S.ep hk.2).p ((S.ep hk.1).e x) = x
    have hid := embCoord_indep S hk.1 hk.2 (le_refl i) (le_refl i) x
    rw [hid, (S.ep_id i).1, (S.ep_id i).2]
    rfl
  deflate y j := by
    let k := Classical.choose (S.directed i j)
    have hk := Classical.choose_spec (S.directed i j)
    change (S.ep hk.2).p ((S.ep hk.1).e (y.val i)) ≤ y.val j
    rw [← y.compat hk.1, ← y.compat hk.2]
    exact (S.ep hk.2).p.monotone ((S.ep hk.1).deflate (y.val k))

/-- Along any monotone cofinal chain `c : ℕ →o I`, every element `y : BilimitObj S` is recovered
exactly as `y = ⊔_n embInf (c n) (projInf (c n) y)` (`id_{D_∞} = ⊔_n (e_n^∞ ∘ p_n^∞)`). -/
theorem bilimit_cofinal_chain_recovery (S : DirectedEPSystem I)
    (c : ℕ →o I) (hcofinal : ∀ j : I, ∃ n : ℕ, j ≤ c n) (y : BilimitObj S) :
    let approx : ℕ →o BilimitObj S :=
      { toFun := fun n => embInf S (c n) (projInf S (c n) y)
        monotone' := fun m n hmn j => by
          have hcmn : c m ≤ c n := c.monotone hmn
          let km := Classical.choose (S.directed (c m) j)
          have hkm := Classical.choose_spec (S.directed (c m) j)
          let kn := Classical.choose (S.directed (c n) j)
          have hkn := Classical.choose_spec (S.directed (c n) j)
          obtain ⟨u, hkm_u, hkn_u⟩ := S.directed km kn
          have h1 : embVal S (c m) (y.val (c m)) j =
              (S.ep (hkm.2.trans hkm_u)).p
                ((S.ep (hkm.1.trans hkm_u)).e (y.val (c m))) := by
            dsimp [embVal]
            rw [← S.ep_comp_e hkm.1 hkm_u, ← S.ep_comp_p hkm.2 hkm_u, (S.ep hkm_u).retract]
          have h2 : embVal S (c n) (y.val (c n)) j =
              (S.ep (hkn.2.trans hkn_u)).p
                ((S.ep (hkn.1.trans hkn_u)).e (y.val (c n))) := by
            dsimp [embVal]
            rw [← S.ep_comp_e hkn.1 hkn_u, ← S.ep_comp_p hkn.2 hkn_u, (S.ep hkn_u).retract]
          change embVal S (c m) (y.val (c m)) j ≤ embVal S (c n) (y.val (c n)) j
          rw [h1, h2]
          rw [← y.compat hcmn]
          rw [← S.ep_comp_e hcmn (hkn.1.trans hkn_u)]
          exact (S.ep (hkn.2.trans hkn_u)).p.monotone
            ((S.ep (hkn.1.trans hkn_u)).e.monotone ((S.ep hcmn).deflate (y.val (c n)))) }
    ωSup ⟨approx, approx.monotone⟩ = y := by
  intro approx
  apply le_antisymm
  · refine ωSup_le _ y (fun n => ?_)
    exact (bilimitEPPair S (c n)).deflate y
  · intro j
    obtain ⟨n, hjn⟩ := hcofinal j
    have hproj : (approx n).val j = y.val j := by
      change embVal S (c n) (y.val (c n)) j = y.val j
      have hc : embVal S (c n) (y.val (c n)) j =
          (S.ep hjn).p ((S.ep (le_refl (c n))).e (y.val (c n))) :=
        embCoord_indep S (Classical.choose_spec (S.directed (c n) j)).1
          (Classical.choose_spec (S.directed (c n) j)).2 (le_refl (c n)) hjn (y.val (c n))
      rw [hc, (S.ep_id (c n)).1]
      exact y.compat hjn
    calc
      y.val j = (approx n).val j := hproj.symm
      _ ≤ (ωSup ⟨approx, approx.monotone⟩).val j :=
          le_ωSup (⟨approx, approx.monotone⟩ : Chain (BilimitObj S)) n j

end BilimitObj

/-- Flat Kleene partial-function ωCPO domain `(X × Ω) → Part Y` hosting recursive unfolding. -/
abbrev PartDomain (X Y Ω : Type*) := (X × Ω) → Part Y

/-- Least fixed point `lfp = ⊔_n F^n(⊥)` of any Scott-continuous operator on `PartDomain`. -/
theorem causal_recursive_lfp {X Y Ω : Type*}
    (F : PartDomain X Y Ω →𝒄 PartDomain X Y Ω) :
    let bot : PartDomain X Y Ω := fun _ => ⊥
    let hbot : bot ≤ F bot := fun _ => bot_le
    let lfp : PartDomain X Y Ω := ωSup (fixedPoints.iterateChain F bot hbot)
    F lfp = lfp ∧ (∀ a, F a ≤ a → lfp ≤ a) ∧
      (∀ n : ℕ, F^[n] bot ≤ lfp) := by
  intro bot hbot lfp
  refine ⟨?_, ?_, ?_⟩
  · exact (fixedPoints.ωSup_iterate_mem_fixedPoint F bot hbot).eq
  · intro a ha
    exact fixedPoints.ωSup_iterate_le_prefixedPoint F bot hbot ha (fun _ => bot_le)
  · intro n
    exact le_ωSup (fixedPoints.iterateChain F bot hbot) n

/-- Every finite `Core.lean` `CausalProcess` embeds as a everywhere-defined maximal element
inside `PartDomain X Y Ω`. -/
theorem toPartMap_total {X Y Ω : Type*} (P : CausalProcess X Y Ω) (xw : X × Ω) :
    (P.toPartMap xw).Dom :=
  trivial

end CGB.GenerativeCausalDomain
