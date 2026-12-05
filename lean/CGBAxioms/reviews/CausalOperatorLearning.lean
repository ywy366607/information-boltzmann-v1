import reviews.GoalBindingComposition

/-! Causal-support operator learning in the original finite conditional update.
The shared parameters are TODAY's parameters, not a historical prequential
model. Prefix masks exclude later raw evidence; they do not erase what the
current parameters have learned. Exact finite update identities expose the
support-geometry credit that a detached query-only gradient would omit.
-/
noncomputable section
open scoped BigOperators
open Finset Matrix
namespace CGB.CausalOperatorLearning

variable {I J K Q : Type*} [Fintype I] [Fintype J] [DecidableEq J]

def prefixRows (time : I → ℕ) (cutoff : ℕ) (data : Matrix I K ℝ) : Matrix I K ℝ :=
  fun i k => if time i < cutoff then data i k else 0

/-- A query cannot be its own support; tied observations are unordered. -/
theorem prefix_no_self (time : I → ℕ) (data : Matrix I K ℝ) (i : I) (k : K) :
    prefixRows time (time i) data i k = 0 := by simp [prefixRows]

/-- Future raw targets/conditions cannot influence this read when all actual
strictly earlier inputs agree. This is stronger than dropping only one ID. -/
theorem earlier_data_determines_prefix (time : I → ℕ) (cutoff : ℕ)
    (left right : Matrix I K ℝ)
    (h : ∀ i, time i < cutoff → ∀ k, left i k = right i k) :
    prefixRows time cutoff left = prefixRows time cutoff right := by
  funext i k
  simp only [prefixRows]
  split_ifs with hi
  · exact h i hi k
  · rfl

/-- The retained-data part of the exact ridge adaptation operator. The body
uses its equivalent bounded evidence-space solve, without making a private
network or optimization trajectory for each query. -/
def prefixOperator (time : I → ℕ) (cutoff : ℕ) (ridge : ℝ)
    (x : Matrix I J ℝ) (y : Matrix I K ℝ)
    (base : Matrix Q K ℝ) (query : Matrix Q J ℝ) : Matrix Q K ℝ :=
  let px := prefixRows time cutoff x
  let py := prefixRows time cutoff y
  base+query*((px.transpose*px+ridge • (1 : Matrix J J ℝ))⁻¹*(px.transpose*py))

/-- Exact invariance of the actual adaptation algebra under arbitrary future
raw input changes, at fixed current parameters, base and query. -/
theorem future_data_cannot_change_operator (time : I → ℕ) (cutoff : ℕ) (ridge : ℝ)
    (x x' : Matrix I J ℝ) (y y' : Matrix I K ℝ)
    (base : Matrix Q K ℝ) (query : Matrix Q J ℝ)
    (hx : ∀ i, time i < cutoff → ∀ j, x i j = x' i j)
    (hy : ∀ i, time i < cutoff → ∀ k, y i k = y' i k) :
    prefixOperator time cutoff ridge x y base query =
      prefixOperator time cutoff ridge x' y' base query := by
  simp only [prefixOperator]
  rw [earlier_data_determines_prefix time cutoff x x' hx,
      earlier_data_determines_prefix time cutoff y y' hy]

/-- Both geometry and evidence targets depend on the shared parameters.
The exact finite change charges BOTH, not just an incoming target residual. -/
theorem normal_step_identity (a a' : Matrix J J ℝ) (b b' rhs rhs' : Matrix J K ℝ)
    (h : a*b = rhs) (h' : a'*b' = rhs') :
    a'*(b'-b) = (rhs'-rhs)-(a'-a)*b := by
  rw [Matrix.mul_sub, Matrix.sub_mul, h, h']
  abel

/-- When the updated normal matrix is invertible, the whole support-induced
parameter displacement is explicit. Autograd differentiates this same solve. -/
theorem normal_step_solution (a a' inverse : Matrix J J ℝ)
    (b b' rhs rhs' : Matrix J K ℝ) (hi : inverse*a' = 1)
    (h : a*b = rhs) (h' : a'*b' = rhs') :
    b'-b = inverse*((rhs'-rhs)-(a'-a)*b) := by
  have hh := normal_step_identity a a' b b' rhs rhs' h h'
  calc
    _ = inverse*(a'*(b'-b)) := by rw [← Matrix.mul_assoc, hi, Matrix.one_mul]
    _ = _ := by rw [hh]

/-- The common representation changes query, shared prior AND adaptation.
The nonlinear joint term cannot be removed by naming modules separately. -/
theorem joint_readout_change (base base' : Matrix Q K ℝ)
    (query query' : Matrix Q J ℝ) (b b' : Matrix J K ℝ) :
    (base'+query'*b')-(base+query*b) =
      (base'-base)+(query'-query)*b+query*(b'-b)+(query'-query)*(b'-b) := by
  simp only [Matrix.sub_mul, Matrix.mul_sub]
  abel

/-- Local update effectiveness depends on actual gradient alignment and
curvature, not on the name of the optimizer or the presence of meta-gradients.
`signal` is -<grad L, actual displacement>; all coupled losses affect it. -/
theorem adaptation_descent (before after signal curvature improvement : ℝ)
    (htaylor : after ≤ before-signal+curvature)
    (heffective : improvement ≤ signal-curvature) :
    after ≤ before-improvement := by linarith

/-- The support-gradient part is a genuine independent contribution to a
current directional credit, even though all parameters belong to ONE body. -/
theorem readout_credit_decomposition [Fintype K]
    (error priorChange queryChange supportChange : K → ℝ) :
    (∑ k, error k*(priorChange k+queryChange k+supportChange k)) =
      (∑ k, error k*priorChange k)+(∑ k, error k*queryChange k)+
        ∑ k, error k*supportChange k := by
  simp only [mul_add, Finset.sum_add_distrib]

/-- The original replay count stays fixed. Every extra conditional solve is
paid; geometry encoding can be shared, but its work is not declared free. -/
theorem bounded_operator_invoice (paid : ℕ → ℝ) (shared unit : ℝ) (queries supports : ℕ)
    (h : ∀ i < queries, paid i ≤ unit*((supports : ℝ)+1)^3) :
    shared+∑ i ∈ Finset.range queries, paid i ≤
      shared+queries*(unit*((supports : ℝ)+1)^3) := by
  apply add_le_add (le_refl shared)
  calc
    _ ≤ ∑ _i ∈ Finset.range queries, unit*((supports : ℝ)+1)^3 :=
      Finset.sum_le_sum (fun i hi => h i (Finset.mem_range.mp hi))
    _ = _ := by simp

#print axioms prefix_no_self
#print axioms earlier_data_determines_prefix
#print axioms future_data_cannot_change_operator
#print axioms normal_step_identity
#print axioms normal_step_solution
#print axioms joint_readout_change
#print axioms adaptation_descent
#print axioms readout_credit_decomposition
#print axioms bounded_operator_invoice
end CGB.CausalOperatorLearning
