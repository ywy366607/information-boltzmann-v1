import reviews.GenerativeRequirement

/-! What can be kept from a solve? A positive demand and the earlier
    unsuccessful alternatives. Permissions include available operation slots. -/
namespace MengLi.ResidualRoute
open MengLi.Requirement

variable {I A Q V R : Type*}

/-- The order of alternatives also fixes the treatment of ties. -/
def First (need : A → Stock I) (before : Set A) (a : A) (x : Stock I) :=
  Covers x (need a) ∧ ∀ b ∈ before, ¬ Covers x (need b)

/-- Once a solution is found, spending rights can decrease and money
    can even increase: no earlier option was blocked by money alone. -/
theorem interval (need : A → Stock I) (prev : Set A) (a : A) (x y : Stock I)
    (price : ∀ b ∈ prev, (need b).cash ≤ (need a).cash)
    (old : First need prev a x) (sub : y.ways ⊆ x.ways) (enough : Covers y (need a)) :
    First need prev a y := by
  refine ⟨enough, ?_⟩
  intro b hb feasible
  exact old.2 b hb ⟨Set.Subset.trans feasible.1 sub, (price b hb).trans old.1.2⟩

theorem below_price (need : A → Stock I) (prev : Set A) (a : A) (x y : Stock I)
    (old : First need prev a x) (sub : y.ways ⊆ x.ways)
    (low : y.cash < (need a).cash)
    (ordered : ∀ b, b ∉ prev → (need a).cash ≤ (need b).cash) :
    ∀ b, ¬ Covers y (need b) := by
  intro b feasible
  by_cases h : b ∈ prev
  · exact old.2 b h ⟨Set.Subset.trans feasible.1 sub, feasible.2.trans (low.le.trans old.1.2)⟩
  · exact (not_le_of_gt low) ((ordered b h).trans feasible.2)

theorem no_route (need : A → Stock I) (x y : Stock I)
    (dead : ∀ b, ¬ Covers x (need b)) (smaller : Covers x y) :
    ∀ b, ¬ Covers y (need b) :=
  fun b h => dead b ⟨Set.Subset.trans h.1 smaller.1, h.2.trans smaller.2⟩

/-- A local solver can adapt its next read to the preceding reply. -/
inductive Solve (Q V R : Type*) where
  | done (r : R)
  | ask (q : Q) (next : V → Solve Q V R)

def run : Solve Q V R → (Q → V) → R
  | .done r, _ => r
  | .ask q k, w => run (k (w q)) w

def uses : Solve Q V R → (Q → V) → List Q
  | .done _, _ => []
  | .ask q k, w => q :: uses (k (w q)) w

/-- After a rebind or counterexample, only those questions actually read
    along this path have to agree, including reads with a negative answer. -/
theorem replay (p : Solve Q V R) (x y : Q → V)
    (agree : ∀ q ∈ uses p x, y q = x q) : run p y = run p x := by
  induction p with
  | done r => rfl
  | ask q k ih =>
    simp only [uses, List.mem_cons] at agree
    rw [run, run, agree q (Or.inl rfl)]
    exact ih (x q) (fun i hi => agree i (Or.inr hi))

def graft {Z : Type*} (p : Solve Q V R) (tail : R → Solve Q V Z) : Solve Q V Z :=
  match p with
  | .done r => tail r
  | .ask q k => .ask q (fun v => graft (k v) tail)

theorem enter_middle {Z : Type*} (p : Solve Q V R) (tail : R → Solve Q V Z)
    (w : Q → V) : run (graft p tail) w = run (tail (run p w)) w := by
  induction p with
  | done r => rfl
  | ask q k ih =>
    simp only [graft, run]
    exact ih (w q)

/-- Two cuts may have DIFFERENT oracles. Evaluate the suffix on the real
    successor; an earlier rehearsal suffices only when its observed reads agree. -/
theorem settle (tail : R → Solve Q V A) (issued : R) (forecast actual : Q → V)
    (agree : ∀ q ∈ uses (tail issued) forecast, actual q = forecast q) :
    run (tail issued) actual = run (tail issued) forecast :=
  replay _ _ _ agree

end MengLi.ResidualRoute
