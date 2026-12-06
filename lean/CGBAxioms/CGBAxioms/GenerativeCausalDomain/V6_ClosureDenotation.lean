import CGBAxioms.GenerativeCausalDomain.V6_FiniteClosureEdit
import Mathlib.MeasureTheory.Function.Floor

/-! The executable fragment denotes objects of the *same* V5 D and V4 T.
Each finite row is transported to a real randomization using the proved V4
finite-measure theorem. There is no assumption that D is computable in full. -/
noncomputable section
open OmegaCompletePartialOrder MeasureTheory Set
open scoped ENNReal BigOperators
namespace CGB.GenerativeCausalDomain.V6
open MixedRecursiveDomain OrderedPartiality RandomizedExpectation GeneratedOmegaQBS
local instance v6LiftCPO (X : Type*) [OmegaCompletePartialOrder X] :
    OmegaCompletePartialOrder (WithBot X) := orderedWithBotCPO X
local instance v6ScalarCPO : OmegaCompletePartialOrder ℝ≥0∞ := scalarCPO
local instance v6CarrierCPO {A : Type*} [OmegaCompletePartialOrder A] (s : Set (ℝ → A)) :
    OmegaCompletePartialOrder (Carrier s) := carrierCPO s

def base : Obj := ⟨DiscreteOrder Nat, inferInstance, OmegaQBS.ofMeasurableDiscrete Nat⟩
abbrev body := recursiveObj base
abbrev D := Domain base
abbrev oD := domainSpace base
abbrev sumObj := OmegaCoproduct.space (OmegaQBS.prod oD oD) (OmegaQBS.exp oD (statisticalSpace oD))

def embedNatHom : OmegaQBSHom base.space oD :=
  (fold base).comp (OmegaCoproduct.inl base.space sumObj)

abbrev embedNat (n : Nat) : D := embedNatHom.toHom n

def encodeTree : Tree → D
  | .leaf n => embedNat n
  | .fork l r => (fold base).toHom (.inr (.inl (encodeTree l,encodeTree r)))

/-- A function from the countable discrete ground object is a morphism:
arbitrary countable values glue along measurable fibers. -/
def fromNat {A : Type*} [OmegaCompletePartialOrder A] (oA : OmegaQBS A)
    (f : Nat → A) : OmegaQBSHom base.space oA where
  toHom := {
    toFun := f
    monotone' := by
      intro x y h
      change x = y at h
      rw [h]
    map_ωSup' := by
      intro c
      change f (c 0) = _
      let d : Chain A := ⟨fun n => f (c n), fun i j h => by
        have he : c i = c j := c.monotone h
        change f (c i) ≤ f (c j)
        rw [he]⟩
      change f (c 0) = ωSup d
      refine le_antisymm (le_ωSup d 0) (ωSup_le d _ ?_)
      intro i
      have he : c 0 = c i := c.monotone (Nat.zero_le i)
      change f (c i) ≤ f (c 0)
      rw [he] }
  map_mem {a} ha :=
    oA.glue (show @Measurable ℝ Nat _ _ a from ha) (fun n => oA.const (f n))

def decode (n : Nat) : Query := ⟨(Nat.unpair n).1,(Nat.unpair n).2⟩
def encodeQuery (q : Query) : Nat := Nat.pair q.threshold q.bump

@[simp] theorem decode_encode (q : Query) : decode (encodeQuery q) = q := by
  cases q
  simp [decode, encodeQuery]

def massWeight (k : Closure) (q : Query) (s : Seed) : ℝ≥0∞ :=
  ENNReal.ofReal (((k q s).map Outcome.weight16 |>.getD 0 : Nat) / (16 : ℝ))

def outcomeNat (k : Closure) (q : Query) (n : Nat) : Nat :=
  if h : n < 4 then ((k q ⟨n,h⟩).map Outcome.value).getD 0 else 0

def seedMeasure (k : Closure) (q : Query) : Measure (ℝ × ℝ) :=
  ∑ s : Seed, massWeight k q s • Measure.dirac (((s.val : Nat) : ℝ),0)

theorem seedMeasure_finite (k : Closure) (q : Query) :
    seedMeasure k q univ ≠ ∞ := by
  classical
  unfold seedMeasure
  rw [Measure.finsetSum_apply]
  simp only [Measure.smul_apply, Measure.dirac_apply_of_mem (mem_univ _), smul_eq_mul, mul_one]
  exact ENNReal.sum_ne_top.mpr (fun s hs => ENNReal.ofReal_ne_top)

/-- A witness from V4, using the same pushforward theorem for all finite rows. -/
def realRep (k : Closure) (q : Query) :
    {pair : (ℝ → ℝ × ℝ) × Set ℝ //
      Measurable pair.1 ∧ MeasurableSet pair.2 ∧
        Measure.map pair.1 (volume.restrict pair.2) = seedMeasure k q} :=
  let h := finiteMeasure_realSeed (seedMeasure k q) (seedMeasure_finite k q)
  ⟨(h.choose,h.choose_spec.choose),h.choose_spec.choose_spec⟩

def rowPlot (k : Closure) (q : Query) : ℝ → WithBot D :=
  let p := (realRep k q).val
  splice p.2 (fun r => (embedNat (outcomeNat k q (Nat.floor (p.1 r).1)) : WithBot D))
    (fun _ => ⊥)

theorem rowPlot_mem (k : Closure) (q : Query) : rowPlot k q ∈ (liftOrdered oD).M := by
  let p := (realRep k q).val
  have hg := (realRep k q).property.1
  have hm : Measurable (fun r : ℝ => Nat.floor (p.1 r).1) :=
    Nat.measurable_floor.comp (measurable_fst.comp hg)
  have ha : (fun r : ℝ => (embedNat (outcomeNat k q (Nat.floor (p.1 r).1)) : WithBot D))
      ∈ (liftOrdered oD).M := by
    apply (pureHom oD).map_mem
    exact (fromNat oD (fun n => embedNat (outcomeNat k q n))).map_mem hm
  exact qbs_splice (liftOrdered oD).toQBS p.2 (realRep k q).property.2.1 ha
    ((liftOrdered oD).const _)

def rowRandomization (k : Closure) (q : Query) :
    OmegaQBSHom seed (liftOrdered oD) :=
  seedHomOfPlot (liftOrdered oD) (rowPlot k q) (rowPlot_mem k q)

def denotedRow (k : Closure) (q : Query) : StatisticalCarrier oD :=
  ⟨(expectationHom oD).toHom (rowRandomization k q), by
    have hs : (fun _ : ℝ => (expectationHom oD).toHom (rowRandomization k q)) ∈ statisticalSeeds oD :=
      ⟨fun _ => rowRandomization k q,(randomizationSpace oD).const _,rfl⟩
    exact seed_mem hs⟩

/-- Exact denotational equality on all admissible test functions:
zero returned weight contributes zero mass, distinct seeds retain their
specified exact rational weights before any tests are applied. -/
theorem denotedRow_test (k : Closure) (q : Query) (w : OmegaQBSHom oD scalar) :
    (denotedRow k q).val.toHom w =
      ∑ s : Seed, massWeight k q s *
        w.toHom (embedNat (((k q s).map Outcome.value).getD 0)) := by
  classical
  let p := (realRep k q).val
  let H : ℝ × ℝ → ℝ≥0∞ := fun z => w.toHom (embedNat (outcomeNat k q (Nat.floor z.1)))
  have hH : Measurable H := by
    have hm : Measurable (fun n : Nat => w.toHom (embedNat (outcomeNat k q n))) :=
      measurable_of_countable _
    exact hm.comp (Nat.measurable_floor.comp measurable_fst)
  have hS : MeasurableSet p.2 := (realRep k q).property.2.1
  have hp : Measurable p.1 := (realRep k q).property.1
  have hrep : Measure.map p.1 (volume.restrict p.2) = seedMeasure k q := (realRep k q).property.2.2
  change (∫⁻ r : ℝ, integrand (rowRandomization k q) w r) = _
  have he : integrand (rowRandomization k q) w = p.2.indicator (H ∘ p.1) := by
    funext r
    change WithBot.recBotCoe (C := fun _ => ℝ≥0∞) 0 (fun x => w.toHom x) (rowPlot k q r) = _
    by_cases hr : r ∈ p.2
    · change WithBot.recBotCoe (C := fun _ => ℝ≥0∞) 0 (fun x => w.toHom x)
          (splice p.2 (fun r => (embedNat (outcomeNat k q (Nat.floor (p.1 r).1)) : WithBot D))
            (fun _ => ⊥) r) = _
      simp [splice, hr, H, Function.comp_def]
    · change WithBot.recBotCoe (C := fun _ => ℝ≥0∞) 0 (fun x => w.toHom x)
          (splice p.2 (fun r => (embedNat (outcomeNat k q (Nat.floor (p.1 r).1)) : WithBot D))
            (fun _ => ⊥) r) = _
      simp [splice, hr]
  rw [he, lintegral_indicator hS]
  change (∫⁻ r, H (p.1 r) ∂volume.restrict p.2) = _
  rw [← lintegral_map hH hp, hrep, seedMeasure, lintegral_finsetSum_measure]
  apply Finset.sum_congr rfl
  intro s hs
  rw [lintegral_smul_measure, lintegral_dirac]
  simp [H, outcomeNat, s.isLt, smul_eq_mul]

/-- The represented code takes a ground query and returns an element of V4 T.
Non-ground arguments return zero; this finite code is not an arbitrary
semantic map or a universal evaluator. -/
def restZero : OmegaQBSHom sumObj (statisticalSpace oD) where
  toHom := {
    toFun := fun _ => statisticalZero oD
    monotone' := fun _ _ _ => le_rfl
    map_ωSup' := by
      intro c
      let d : Chain (StatisticalCarrier oD) :=
        ⟨fun _ => statisticalZero oD, fun _ _ _ => le_rfl⟩
      change statisticalZero oD = ωSup d
      exact le_antisymm (le_ωSup d 0) (ωSup_le d _ (fun _ => le_rfl)) }
  map_mem _ := (statisticalSpace oD).const _

def denotedKernel (k : Closure) : OmegaQBSHom oD (statisticalSpace oD) :=
  let ground := fromNat (statisticalSpace oD) (fun n => denotedRow k (decode n))
  (OmegaCoproduct.copair base.space sumObj ground restZero).comp (unfoldDomain base)

def encodeClosure (k : Closure) : D :=
  (fold base).toHom (.inr (.inr (denotedKernel k)))

theorem denotedKernel_call (k : Closure) (q : Query) :
    (denotedKernel k).toHom (embedNat (encodeQuery q)) = denotedRow k q := by
  have h := congrArg (fun f : OmegaQBSHom (generatedDomainSpace base) (generatedDomainSpace base) =>
    f.toHom (.inl (encodeQuery q))) (unfold_fold base)
  have hk : (unfoldDomain base).toHom (embedNat (encodeQuery q)) =
      (Sum.inl (encodeQuery q) : base.A ⊕ ((D × D) ⊕ OmegaQBSHom oD (statisticalSpace oD))) := h
  change (OmegaCoproduct.copair base.space sumObj
      (fromNat (statisticalSpace oD) (fun n => denotedRow k (decode n))) restZero).toHom
      ((unfoldDomain base).toHom (embedNat (encodeQuery q))) = _
  rw [hk]
  change denotedRow k (decode (encodeQuery q)) = _
  rw [decode_encode]

/-- The higher-order value is literally the third constructor of V5. -/
theorem encodeClosure_unfold (k : Closure) :
    (unfoldDomain base).toHom (encodeClosure k) =
      (Sum.inr (Sum.inr (denotedKernel k)) :
        base.A ⊕ ((D × D) ⊕ OmegaQBSHom oD (statisticalSpace oD))) :=
  congrArg (fun f : OmegaQBSHom (generatedDomainSpace base) (generatedDomainSpace base) =>
    f.toHom (.inr (.inr (denotedKernel k)))) (unfold_fold base)

/-- Cache maintenance and fresh execution change the same higher-order value
in the solved recursive domain, not merely the same integer in a reference test. -/
theorem recursive_closure_rewrite_exact (t : Tree) (p : Path) (v : Nat) :
    (rewritePaid v (compilePaid t).1 p).1.map (fun c => encodeClosure (closeCached c)) =
      (t.rewriteLeaf v p).map (fun u => encodeClosure (closeFresh u)) := by
  have h := congrArg (fun o : Option Closure => o.map encodeClosure) (rewritePaid_closure t p v)
  simpa only [Option.map_map, Function.comp_def] using h

def addNat : OmegaQBSHom (base.space.prod base.space) base.space :=
  (OmegaQBS.omegaQbsCurryEquiv base.space base.space base.space).symm
    (fromNat (OmegaQBS.exp base.space base.space) (fun n => fromNat base.space (fun m => n+m)))

def constantHom {A X : Type*} [OmegaCompletePartialOrder A] [OmegaCompletePartialOrder X]
    (oA : OmegaQBS A) (oX : OmegaQBS X) (a : A) : OmegaQBSHom oX oA where
  toHom := {
    toFun := fun _ => a
    monotone' := fun _ _ _ => le_rfl
    map_ωSup' := by
      intro c
      let d : Chain A := ⟨fun _ => a, fun _ _ _ => le_rfl⟩
      change a = ωSup d
      exact le_antisymm (le_ωSup d 0) (ωSup_le d _ (fun _ => le_rfl)) }
  map_mem _ := oA.const _

def treeReader (onPair : OmegaQBSHom (oD.prod oD) (liftOrdered base.space)) :
    OmegaQBSHom oD (liftOrdered base.space) :=
  (OmegaCoproduct.copair base.space sumObj (pureHom base.space)
    (OmegaCoproduct.copair (oD.prod oD) (OmegaQBS.exp oD (statisticalSpace oD))
      onPair (constantHom (liftOrdered base.space) (OmegaQBS.exp oD (statisticalSpace oD)) ⊥))).comp
    (unfoldDomain base)

/-- Interpret the same recursive sum *inside* D via unfold and strict
products. Fuel is explicit; a non-tree or an insufficient fuel fails. -/
def readTreeFuel : Nat → OmegaQBSHom oD (liftOrdered base.space)
  | 0 => treeReader (constantHom (liftOrdered base.space) (oD.prod oD) ⊥)
  | n+1 => treeReader ((mapHom addNat).comp
      ((PartialSemanticEP.liftPair base.space base.space).comp
        (OmegaQBS.omegaQbsPair ((readTreeFuel n).comp (OmegaQBS.omegaQbsFst oD oD))
          ((readTreeFuel n).comp (OmegaQBS.omegaQbsSnd oD oD)))))

def Tree.depth : Tree → Nat
  | .leaf _ => 0
  | .fork l r => 1 + max l.depth r.depth

theorem treeReader_leaf (f : OmegaQBSHom (oD.prod oD) (liftOrdered base.space)) (n : Nat) :
    (treeReader f).toHom (encodeTree (.leaf n)) = some (α := DiscreteOrder Nat) n := by
  let g := OmegaCoproduct.copair base.space sumObj (pureHom base.space)
    (OmegaCoproduct.copair (oD.prod oD) (OmegaQBS.exp oD (statisticalSpace oD))
      f (constantHom (liftOrdered base.space) (OmegaQBS.exp oD (statisticalSpace oD)) ⊥))
  change g.toHom ((unfoldDomain base).toHom ((fold base).toHom (Sum.inl n))) = _
  have h := congrArg (fun u : OmegaQBSHom (generatedDomainSpace base) (generatedDomainSpace base) =>
    u.toHom (Sum.inl n)) (unfold_fold base)
  change (unfoldDomain base).toHom ((fold base).toHom (Sum.inl n)) = Sum.inl n at h
  rw [h]
  rfl

theorem treeReader_fork (f : OmegaQBSHom (oD.prod oD) (liftOrdered base.space)) (l r : Tree) :
    (treeReader f).toHom (encodeTree (.fork l r)) = f.toHom (encodeTree l,encodeTree r) := by
  let g := OmegaCoproduct.copair base.space sumObj (pureHom base.space)
    (OmegaCoproduct.copair (oD.prod oD) (OmegaQBS.exp oD (statisticalSpace oD))
      f (constantHom (liftOrdered base.space) (OmegaQBS.exp oD (statisticalSpace oD)) ⊥))
  let pair : base.A ⊕ ((D × D) ⊕ OmegaQBSHom oD (statisticalSpace oD)) :=
    .inr (.inl (encodeTree l,encodeTree r))
  change g.toHom ((unfoldDomain base).toHom ((fold base).toHom pair)) = _
  have h := congrArg (fun u : OmegaQBSHom (generatedDomainSpace base) (generatedDomainSpace base) =>
    u.toHom pair) (unfold_fold base)
  change (unfoldDomain base).toHom ((fold base).toHom pair) = pair at h
  rw [h]
  rfl

theorem readTreeFuel_exact (t : Tree) (n : Nat) (h : t.depth ≤ n) :
    (readTreeFuel n).toHom (encodeTree t) = some (α := DiscreteOrder Nat) t.sum := by
  induction n generalizing t with
  | zero =>
    cases t with
    | leaf v => exact treeReader_leaf _ v
    | fork l r => simp [Tree.depth] at h
  | succ k ih =>
    cases t with
    | leaf v => exact treeReader_leaf _ v
    | fork l r =>
      have hm : max l.depth r.depth ≤ k := by
        change 1 + max l.depth r.depth ≤ k + 1 at h
        omega
      have hl := ih l ((le_max_left l.depth r.depth).trans hm)
      have hr := ih r ((le_max_right l.depth r.depth).trans hm)
      rw [readTreeFuel, treeReader_fork]
      change (mapHom addNat).toHom ((PartialSemanticEP.liftPair base.space base.space).toHom
        ((readTreeFuel k).toHom (encodeTree l),(readTreeFuel k).toHom (encodeTree r))) = _
      rw [hl, hr]
      have he := PartialSemanticEP.liftPair_eval base.space base.space
        (some (α := DiscreteOrder Nat) l.sum) (some (α := DiscreteOrder Nat) r.sum)
      exact congrArg (mapHom addNat).toHom he

/-- Returning a first-class closure from a captured value. This map is
partial on arbitrary D but checked total on any encoded tree up to fuel. -/
def semanticCapture (n : Nat) :
    OmegaQBSHom oD (liftOrdered (OmegaQBS.exp oD (statisticalSpace oD))) :=
  ((mapHom (fromNat (OmegaQBS.exp oD (statisticalSpace oD))
    (fun a => denotedKernel (decideCall a))))).comp (readTreeFuel n)

theorem semanticCapture_exact (t : Tree) (n : Nat) (h : t.depth ≤ n) :
    (semanticCapture n).toHom (encodeTree t) =
      (denotedKernel (closeFresh t) : WithBot (OmegaQBSHom oD (statisticalSpace oD))) := by
  change (mapHom (fromNat (OmegaQBS.exp oD (statisticalSpace oD))
    (fun a => denotedKernel (decideCall a)))).toHom ((readTreeFuel n).toHom (encodeTree t)) = _
  rw [readTreeFuel_exact t n h]
  rfl

/-- The paid closure update also agrees with the semantics of the edited
recursive value before either closure is called. -/
theorem paid_capture_rewrite (t u : Tree) (p : Path) (v n : Nat)
    (h : t.rewriteLeaf v p = some u) (fuel : u.depth ≤ n) :
    (rewritePaid v (compilePaid t).1 p).1.map
      (fun c => (denotedKernel (closeCached c) : WithBot (OmegaQBSHom oD (statisticalSpace oD)))) =
      some ((semanticCapture n).toHom (encodeTree u)) := by
  have he := congrArg (fun q : Option Closure =>
    q.map (fun k => (denotedKernel k : WithBot (OmegaQBSHom oD (statisticalSpace oD)))))
    (rewritePaid_closure t p v)
  simp only [Option.map_map, Function.comp_def, h, Option.map_some] at he
  rw [semanticCapture_exact u n fuel]
  exact he

/-- Observations of the paid updater agree exactly with the finite weighted
rows produced by the uncached restricted machine. No coupling is discarded:
the equality used here is pointwise in the *same* s. -/
theorem paid_call_denotation (t : Tree) (p : Path) (v : Nat) (q : Query)
    (w : OmegaQBSHom oD scalar) :
    ((denotedKernel (fun q s => (incrementalRun (compile t) p v q s).1)).toHom
      (embedNat (encodeQuery q))).val.toHom w =
      ∑ s : Seed,
        massWeight (fun q s => (noCacheRun t p v q s).1) q s *
          w.toHom (embedNat ((((noCacheRun t p v q s).1).map Outcome.value).getD 0)) := by
  rw [denotedKernel_call, denotedRow_test]
  have h : (fun q s => (incrementalRun (compile t) p v q s).1) =
      (fun q s => (noCacheRun t p v q s).1) := by
    funext q' s
    exact paid_outcome_exact t p v q' s
  rw [h]
  simp only [paid_outcome_exact]

def observeMass (k : Closure) (q : Query) : ℝ :=
  ((denotedRow k q).val.toHom (constantHom scalar oD 1)).toReal

theorem observeMass_formula (k : Closure) (q : Query) :
    observeMass k q =
      ∑ s : Seed, (((k q s).map Outcome.weight16).getD 0 : ℝ) / 16 := by
  unfold observeMass
  rw [denotedRow_test]
  have h : (∑ s : Seed, massWeight k q s *
      (constantHom scalar oD 1).toHom (embedNat (((k q s).map Outcome.value).getD 0))) =
      ∑ s : Seed, massWeight k q s := by
    apply Finset.sum_congr rfl
    intro s hs
    exact mul_one _
  rw [h, ENNReal.toReal_sum (f := massWeight k q) (fun s _ => ENNReal.ofReal_ne_top)]
  apply Finset.sum_congr rfl
  intro s _
  exact ENNReal.toReal_ofReal (by positivity)

theorem observations_separate_closures {k k' : Closure} (q : Query)
    (h : observeMass k q ≠ observeMass k' q) : encodeClosure k ≠ encodeClosure k' := by
  intro he
  have hk := congrArg (unfoldDomain base).toHom he
  rw [encodeClosure_unfold, encodeClosure_unfold] at hk
  have hf := Sum.inr.inj (Sum.inr.inj hk)
  have hrow := congrArg (fun f : OmegaQBSHom oD (statisticalSpace oD) =>
    f.toHom (embedNat (encodeQuery q))) hf
  rw [denotedKernel_call, denotedKernel_call] at hrow
  exact h (congrArg (fun a : StatisticalCarrier oD =>
    (a.val.toHom (constantHom scalar oD 1)).toReal) hrow)

def tinyOld : Tree := .fork (.fork (.leaf 1) (.leaf 2)) (.leaf 3)
def tinyNew : Tree := .fork (.fork (.leaf 9) (.leaf 2)) (.leaf 3)
def tinyQuery : Query := ⟨7,5⟩

/-- This is a branch-switching effectful change to an actual higher-order
constructor of D, witnessed by a measurable scalar test (total mass). -/
theorem concrete_deep_edit_nonzero_in_D :
    (rewritePaid 9 (compilePaid tinyOld).1 [.left,.left]).1.map
      (fun c => encodeClosure (closeCached c)) = some (encodeClosure (closeFresh tinyNew)) ∧
    observeMass (closeFresh tinyOld) tinyQuery = 2/16 ∧
    observeMass (closeFresh tinyNew) tinyQuery = 11/16 ∧
    encodeClosure (closeFresh tinyOld) ≠ encodeClosure (closeFresh tinyNew) := by
  have ho : observeMass (closeFresh tinyOld) tinyQuery = 2/16 := by
    rw [observeMass_formula]
    norm_num [Fin.sum_univ_succ, tinyOld, tinyQuery, closeFresh, Tree.sum, decideCall, Fin.val_succ]
  have hn : observeMass (closeFresh tinyNew) tinyQuery = 11/16 := by
    rw [observeMass_formula]
    norm_num [Fin.sum_univ_succ, tinyNew, tinyQuery, closeFresh, Tree.sum, decideCall, Fin.val_succ]
  refine ⟨?_,ho,hn,observations_separate_closures tinyQuery ?_⟩
  · rw [recursive_closure_rewrite_exact]
    rfl
  · rw [ho, hn]
    norm_num

end CGB.GenerativeCausalDomain.V6
