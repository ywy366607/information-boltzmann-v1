import CGBAxioms.GenerativeCausalDomain.V5_GeneratorLaws

noncomputable section
open OmegaCompletePartialOrder
open scoped ENNReal
namespace CGB.GenerativeCausalDomain
namespace MixedRecursiveDomain
open OrderedPartiality RandomizedExpectation GeneratedOmegaQBS PartialSemanticEP
local instance : OmegaCompletePartialOrder ℝ≥0∞ := scalarCPO
local instance (X : Type*) [OmegaCompletePartialOrder X] :
    OmegaCompletePartialOrder (WithBot X) := orderedWithBotCPO X
local instance {A : Type*} [OmegaCompletePartialOrder A] (s : Set (ℝ → A)) :
    OmegaCompletePartialOrder (Carrier s) := carrierCPO s

universe u

/-- Package only a carrier, its order and the existing admissible plots. -/
structure Obj where
  A : Type u
  cpo : OmegaCompletePartialOrder A
  space : @OmegaQBS A cpo

attribute [instance] Obj.cpo

def next (B X : Obj.{u}) : Obj.{u} :=
  ⟨_, inferInstance, generatedSpace B.space X.space⟩

def zero : Obj.{u} := ⟨DiscreteOrder PEmpty.{u+1}, inferInstance, emptySpace⟩

/-- The concrete tower starts at the empty type and applies precisely
B + X×X + (T X)^X at every successor. -/
def stage (B : Obj.{u}) : ℕ → Obj.{u}
  | 0 => zero
  | n + 1 => next B (stage B n)

def edge (B : Obj.{u}) : (n : ℕ) → PartialSemanticEP (stage B n).space (stage B (n+1)).space
  | 0 => fromEmpty _
  | n+1 => generatedEP B.space (edge B n)

/-- Transitive closure of adjacent lifted EP pairs. The order witnesses do
not add any state to the original approximants. -/
def liftedEdge (B : Obj.{u}) (n : ℕ) :
    OmegaSemanticEP (liftOrdered (stage B n).space) (liftOrdered (stage B (n+1)).space) :=
  (edge B n).toLifted

def partialRefinement (B : Obj.{u}) (i : ℕ) {j : ℕ} (h : i ≤ j) :
    PartialSemanticEP (stage B i).space (stage B j).space :=
  Nat.leRec (motive := fun j _ => PartialSemanticEP (stage B i).space (stage B j).space)
    (PartialSemanticEP.id _) (fun {j} _ E => (edge B j).comp E) h

@[simp] theorem partialRefinement_refl (B : Obj.{u}) (i : ℕ) :
    partialRefinement B i (le_refl i) = PartialSemanticEP.id _ := by
  simp [partialRefinement]

@[simp] theorem partialRefinement_succ (B : Obj.{u}) (i j : ℕ) (h : i ≤ j) :
    partialRefinement B i (Nat.le_succ_of_le h) = (edge B j).comp (partialRefinement B i h) :=
  Nat.leRec_succ _ _ h

/-- The lifted refinement is the lift of the unique partial tower arrow,
not an independently defined refinement. -/
def refinement (B : Obj.{u}) (i : ℕ) {j : ℕ} (h : i ≤ j) :
    OmegaSemanticEP (liftOrdered (stage B i).space) (liftOrdered (stage B j).space) :=
  (partialRefinement B i h).toLifted

@[simp] theorem refinement_refl (B : Obj.{u}) (i : ℕ) :
    refinement B i (le_refl i) = OmegaSemanticEP.id _ := by
  rw [refinement, partialRefinement_refl, toLifted_id]

@[simp] theorem refinement_succ (B : Obj.{u}) (i j : ℕ) (h : i ≤ j) :
    refinement B i (Nat.le_succ_of_le h) = (refinement B i h).comp (liftedEdge B j) := by
  rw [refinement, partialRefinement_succ B i j h, toLifted_comp]
  rfl

theorem refinement_comp_e (B : Obj.{u}) {i j k : ℕ} (hij : i ≤ j) (hjk : j ≤ k)
    (x : WithBot (stage B i).A) :
    (refinement B j hjk).e.toHom ((refinement B i hij).e.toHom x) =
      (refinement B i (hij.trans hjk)).e.toHom x := by
  induction hjk with
  | refl => rw [refinement_refl]; rfl
  | @step k h ih =>
    rw [refinement_succ, show hij.trans (Nat.le_succ_of_le h) = Nat.le_succ_of_le (hij.trans h) from rfl,
      refinement_succ]
    change (liftedEdge B k).e.toHom ((refinement B j h).e.toHom ((refinement B i hij).e.toHom x)) = (liftedEdge B k).e.toHom ((refinement B i (hij.trans h)).e.toHom x)
    rw [ih]

theorem refinement_comp_p (B : Obj.{u}) {i j k : ℕ} (hij : i ≤ j) (hjk : j ≤ k)
    (x : WithBot (stage B k).A) :
    (refinement B i hij).p.toHom ((refinement B j hjk).p.toHom x) =
      (refinement B i (hij.trans hjk)).p.toHom x := by
  induction hjk with
  | refl => rw [refinement_refl]; rfl
  | @step k h ih =>
    rw [refinement_succ, show hij.trans (Nat.le_succ_of_le h) = Nat.le_succ_of_le (hij.trans h) from rfl,
      refinement_succ]
    exact ih ((liftedEdge B k).p.toHom x)

def directed (B : Obj.{u}) : DirectedEPSystem ℕ where
  directed i j := ⟨max i j, le_max_left i j, le_max_right i j⟩
  D n := WithBot (stage B n).A
  instCPO _ := inferInstance
  ep {i j} h := (refinement B i h).forget
  ep_id n := by simp [OmegaSemanticEP.forget, OmegaSemanticEP.id, OmegaQBSHom.id]
  ep_comp_e := refinement_comp_e B
  ep_comp_p := refinement_comp_p B

def presentation (B : Obj.{u}) : SemanticBilimit.Presentation (directed B) where
  obj n := liftOrdered (stage B n).space
  e_mem {i j} h := (refinement B i h).e.map_mem
  p_mem {i j} h := (refinement B i h).p.map_mem

/-- This is a constructed semantic bilimit, not an assumption of algebraic compactness. -/
def liftedLimit (B : Obj.{u}) : OmegaQBS (BilimitObj (directed B)) :=
  SemanticBilimit.space (presentation B)

end MixedRecursiveDomain
end CGB.GenerativeCausalDomain
