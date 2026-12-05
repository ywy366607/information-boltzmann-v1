import Mathlib.Analysis.SpecialFunctions.Pow.Real

namespace CGB.JointLearningDynamics

/-! Event-level projection of the v21 interfaces. The implementation's reads,
retention and optimizer state are carried in `X`, not replaced by these types. -/

structure Flow (X K B W P : Type) where
  fast : X
  knowledge : K
  condition : B
  world : W
  pending : P
  received : ℕ
  cost : ℕ

structure Transition (X K B W P V A Y : Type) where
  visible : W → V
  quiet : X → K → B → P → X × K × B × P × ℕ
  choose : X → K → B → V → A
  issue : W → X → K → B → P → A → X × K × B × W × P × ℕ
  arrive : W → W × ℕ
  consume : W → X → K → B → W × Option Y × ℕ
  revise : X → K → B → P → Y → X × K × B × P × ℕ

inductive Beat where
  | quiet | issue | arrive | receive

def evolve (d : Transition X K B W P V A Y) (s : Flow X K B W P) : Beat → Flow X K B W P
  | .quiet =>
    let (x,k,b,p,c) := d.quiet s.fast s.knowledge s.condition s.pending
    ⟨x,k,b,s.world,p,s.received,s.cost+c⟩
  | .issue =>
    let a := d.choose s.fast s.knowledge s.condition (d.visible s.world)
    let (x,k,b,w,p,c) := d.issue s.world s.fast s.knowledge s.condition s.pending a
    ⟨x,k,b,w,p,s.received,s.cost+c⟩
  | .arrive =>
    let (w,c) := d.arrive s.world
    { s with world := w, cost := s.cost+c }
  | .receive =>
    let (w,result,c) := d.consume s.world s.fast s.knowledge s.condition
    match result with
    | none => { s with world := w, cost := s.cost+c }
    | some y =>
      let (x,k,b,p,u) := d.revise s.fast s.knowledge s.condition s.pending y
      ⟨x,k,b,w,p,s.received+1,s.cost+c+u⟩

/-- Self-hearing can learn, but issuing and arrival do not count as real reads. -/
theorem issue_arrival_no_observation (d : Transition X K B W P V A Y) (s : Flow X K B W P) :
    (evolve d (evolve d s .issue) .arrive).received = s.received := by
  simp [evolve]

/-! A reusable local address is operational, not the name of a learned fact.
One valid branch advances the world; the other genuinely fails and costs work. -/

abbrev World := ℕ → Bool
abbrev Knowledge := ℕ → Option Bool

def extend (address : ℕ) (choice : Bool) : ℕ := 2 * address + choice.toNat

def address (w : World) : ℕ → ℕ
  | 0 => 1
  | n+1 => extend (address w n) (w n)

inductive Reply where
  | unavailable | rejected | opened (next : ℕ)
  deriving DecidableEq

def contact (w : World) (depth key : ℕ) (choice : Bool) : Reply :=
  if key ≠ address w depth then .unavailable
  else if choice = w depth then .opened (extend key choice) else .rejected

structure Learned where
  depth : ℕ
  key : ℕ
  facts : Knowledge
  work : ℕ

def initial : Learned := ⟨0, 1, fun _ => none, 0⟩

def commit (s : Learned) (b : Bool) (next attempts : ℕ) : Learned :=
  ⟨s.depth+1, next, Function.update s.facts s.depth (some b),
    s.work+(attempts+1)*(s.depth+1)⟩

def cycle (w : World) (s : Learned) : Learned :=
  match contact w s.depth s.key false with
  | .opened next => commit s false next 1
  | .rejected =>
    match contact w s.depth s.key true with
    | .opened next => commit s true next 2
    | _ => { s with work := s.work+3*(s.depth+1) }
  | .unavailable => { s with work := s.work+2*(s.depth+1) }

theorem cycle_valid (w : World) (s : Learned) (h : s.key = address w s.depth) :
    cycle w s = commit s (w s.depth) (address w (s.depth+1))
      (if w s.depth then 2 else 1) := by
  cases hb : w s.depth <;> simp [cycle, contact, h, hb, address]

def life (w : World) : ℕ → Learned
  | 0 => initial
  | n+1 => cycle w (life w n)

theorem life_reaches (w : World) (n : ℕ) :
    (life w n).depth = n ∧ (life w n).key = address w n := by
  induction n with
  | zero => exact ⟨rfl,rfl⟩
  | succ n ih =>
    rw [life, cycle_valid w _ (ih.2.trans (congrArg (address w) ih.1.symm))]
    simp [commit, ih.1]

theorem fact_available (w : World) {j n : ℕ} (h : j < n) :
    (life w n).facts j = some (w j) := by
  induction n with
  | zero => omega
  | succ n ih =>
    have ⟨hd,hk⟩ := life_reaches w n
    rw [life, cycle_valid w _ (hk.trans (congrArg (address w) hd.symm))]
    by_cases hj : j = n
    · subst j; simp [commit, hd]
    · simpa [commit, hd, Function.update_of_ne hj] using ih (by omega)

/-- The same learnt bit predicts the contrast in every permitted context. -/
def outcome (w : World) (j : ℕ) (context : Bool) : Bool := xor (w j) context

def predict (s : Learned) (j : ℕ) (context : Bool) : Option Bool :=
  (s.facts j).map (fun b => xor b context)

theorem shared_prediction (w : World) {j n : ℕ} (h : j < n) (context : Bool) :
    predict (life w n) j context = some (outcome w j context) := by
  simp [predict, outcome, fact_available w h]

/-- A state recently created by learning can address the next intervention.
Reusing the OLD token for the same intervention supplies no learning label. -/
theorem opening_changes_available_evidence (w : World) (n : ℕ) :
    contact w (n+1) (life w n).key (w (n+1)) = .unavailable ∧
    contact w (n+1) (life w (n+1)).key (w (n+1)) = .opened (address w (n+2)) := by
  have pos : ∀ i, 0 < address w i := by
    intro i; induction i with
    | zero => simp [address]
    | succ i ih => simp [address, extend]; omega
  have ne : address w n ≠ extend (address w n) (w n) := by
    have := pos n
    unfold extend
    omega
  simp [contact, (life_reaches w n).2, (life_reaches w (n+1)).2, ne, address]

def keyFromFacts (facts : Knowledge) : ℕ → ℕ
  | 0 => 1
  | j+1 => extend (keyFromFacts facts j) ((facts j).getD false)

/-- The learned mechanisms construct the operational key; it is not an oracle label. -/
theorem learned_key (w : World) (n : ℕ) {j : ℕ} (h : j ≤ n) :
    keyFromFacts (life w n).facts j = address w j := by
  induction j with
  | zero => rfl
  | succ j ih =>
    rw [keyFromFacts, address, fact_available w (by omega : j < n)]
    simp [ih (by omega)]

/-- Terminal-only queries cannot distinguish two untried keys. -/
theorem terminal_unvisited_same (x y : ℕ) (probes : List ℕ)
    (hx : x ∉ probes) (hy : y ∉ probes) :
    probes.map (fun p => decide (p = x)) = probes.map (fun p => decide (p = y)) := by
  induction probes with
  | nil => rfl
  | cons p rest ih =>
    have nx : p ≠ x := fun h => hx (by simp [h])
    have ny : p ≠ y := fun h => hy (by simp [h])
    have rx : x ∉ rest := fun h => hx (List.mem_cons_of_mem _ h)
    have ry : y ∉ rest := fun h => hy (List.mem_cons_of_mem _ h)
    simp [nx, ny, ih rx ry]

theorem address_bits (w : World) (n : ℕ) : 2^n ≤ address w n ∧ address w n < 2^(n+1) := by
  induction n with
  | zero => simp [address]
  | succ n ih =>
    have hn := ih.2
    rw [pow_succ] at hn
    rw [address, extend, pow_succ, pow_succ, pow_succ (2 : ℕ) n]
    cases w n <;> simp <;> omega

theorem unavailable_does_not_learn (w : World) (s : Learned) (h : s.key ≠ address w s.depth) :
    (cycle w s).facts = s.facts ∧ (cycle w s).work = s.work+2*(s.depth+1) := by
  simp [cycle, contact, h]

theorem work_upper (w : World) (n : ℕ) : (life w n).work ≤ 3*n*n := by
  induction n with
  | zero => simp [life, initial]
  | succ n ih =>
    have ⟨hd,hk⟩ := life_reaches w n
    rw [life, cycle_valid w _ (hk.trans (congrArg (address w) hd.symm))]
    cases hb : w n <;> simp [commit, hd, hb] <;> nlinarith

/-- Fixed evaluation mass of levels `n,…,n+m−1` not covered by that knowledge. -/
noncomputable def unresolvedMass (n : ℕ) : ℕ → ℝ
  | 0 => 0
  | m+1 => (1/2 : ℝ)^(n+1) + unresolvedMass (n+1) m

theorem tail_exact (n m : ℕ) :
    unresolvedMass n m = (1/2 : ℝ)^n - (1/2 : ℝ)^(n+m) := by
  induction m generalizing n with
  | zero => simp [unresolvedMass]
  | succ m ih =>
    rw [unresolvedMass, ih]
    have h : n+1+m = n+(m+1) := by omega
    rw [h, pow_succ _ n]
    ring

end CGB.JointLearningDynamics

/-!
## Body-usable coupling laws (2026-11-29)

The preceding binary world is retained as one existence construction. The laws
below use arbitrary finite body coordinates, actions and budget-bounded actual
observations; no binary mechanism, oracle key or built-in XOR predictor is used.
They expand algebra executed by the current body. Analytic envelope premises
are stated separately from these exact identities and are not asserted for a
checkpoint. See the runtime/equation mapping in the joint dynamics document.
-/

namespace CGB.JointLearningDynamics

open scoped BigOperators
open Finset

/-- One coordinate of the actual PastPresentField time update. -/
def workspaceMix (gate previous proposal : ℝ) : ℝ :=
  (1-gate)*previous + gate*proposal

/-- The varying gate is itself a coupling term. Bounding only the old-state
factor misses changes caused by language/query/encoder activity. -/
theorem workspace_coupled_difference (b c w v u z : ℝ) :
    workspaceMix b w u - workspaceMix c v z =
      (1-b)*(w-v) + b*(u-z) + (b-c)*(z-v) := by
  unfold workspaceMix
  ring

/-- Boundedness of an interpretation coordinate follows from the actual
convex write. This does not bound the language residual or the whole body. -/
theorem workspace_interval_preserved (b w u radius : ℝ)
    (hb : 0 ≤ b) (hb1 : b ≤ 1)
    (hw : -radius ≤ w ∧ w ≤ radius) (hu : -radius ≤ u ∧ u ≤ radius) :
    -radius ≤ workspaceMix b w u ∧ workspaceMix b w u ≤ radius := by
  unfold workspaceMix
  have h0 : 0 ≤ 1-b := by linarith
  constructor
  · nlinarith [mul_le_mul_of_nonneg_left hw.1 h0, mul_le_mul_of_nonneg_left hu.1 hb]
  · nlinarith [mul_le_mul_of_nonneg_left hw.2 h0, mul_le_mul_of_nonneg_left hu.2 hb]

/-- Exact shared-parameter transfer, not an independently fitted rule table.
`direction` is the EXECUTED parameter displacement direction (including any
optimizer/preconditioner/projection), and `row` a fixed linear readout. -/
theorem shared_write_changes_other_readout {I : Type*} [Fintype I]
    (parameter row direction : I → ℝ) (rate : ℝ) :
    (∑ i, row i * (parameter i - rate * direction i)) -
      (∑ i, row i * parameter i) = -rate * ∑ i, row i * direction i := by
  simp_rw [mul_sub]
  rw [Finset.sum_sub_distrib]
  have h : (∑ i, row i * (rate * direction i)) = rate * ∑ i, row i * direction i := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i hi
    ring
  rw [h]
  ring

/-- Transfer improves or hurts according to residual alignment AND step size;
parameter sharing alone supplies no positive-transfer guarantee. -/
theorem shared_write_loss_difference (residual rate transfer : ℝ) :
    (residual-rate*transfer)^2-residual^2 =
      rate^2*transfer^2 - 2*rate*residual*transfer := by ring

theorem shared_write_improves (residual rate transfer : ℝ)
    (hr : 0 < rate) (h : rate*transfer^2 < 2*residual*transfer) :
    (residual-rate*transfer)^2 < residual^2 := by
  have hh := mul_lt_mul_of_pos_left h hr
  nlinarith [shared_write_loss_difference residual rate transfer]

/-- Expected actual next update of coordinate i. Events include reception
identity/time/pending contract as needed; they are not merely reply embeddings.
The code of U can be fixed while its current arguments and evidence law change. -/
def effectiveUpdate {E I : Type*} [Fintype E]
    (mass : E → ℝ) (update : E → I → ℝ) (i : I) : ℝ :=
  ∑ e, mass e * update e i

/-- Exact finite-change expansion: changing both access to evidence and the
body's update map introduces a mixed term, of either sign. -/
theorem effective_update_coupling {E I : Type*} [Fintype E]
    (mass nextMass : E → ℝ) (update nextUpdate : E → I → ℝ) (i : I) :
    effectiveUpdate nextMass nextUpdate i - effectiveUpdate mass update i =
      (∑ e, mass e * (nextUpdate e i-update e i)) +
      (∑ e, (nextMass e-mass e) * update e i) +
      (∑ e, (nextMass e-mass e) * (nextUpdate e i-update e i)) := by
  unfold effectiveUpdate
  rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro e he
  ring

/-- Actual joint action/outcome evaluation. `score` may be a coordinate of the
executed write, a fixed external risk or a prespecified paid-cost readout. The
identity does not equate any one of those different observables. -/
def jointEvaluation {A Y : Type*} [Fintype A] [Fintype Y]
    (policy : A → ℝ) (channel score : A → Y → ℝ) : ℝ :=
  ∑ a, ∑ y, policy a * channel a y * score a y

/-- Policy, world/attention channel and body interpretation all change. Their
joint effect contains three pairwise interactions and one three-way term.
No smoothness of hard routing or differentiability of the world is assumed. -/
theorem joint_feedback_expansion {A Y : Type*} [Fintype A] [Fintype Y]
    (p dp : A → ℝ) (k dk v dv : A → Y → ℝ) :
    jointEvaluation (fun a => p a+dp a) (fun a y => k a y+dk a y)
      (fun a y => v a y+dv a y) - jointEvaluation p k v =
      ∑ a, ∑ y,
        (dp a*k a y*v a y + p a*dk a y*v a y + p a*k a y*dv a y +
         dp a*dk a y*v a y + dp a*k a y*dv a y + p a*dk a y*dv a y +
         dp a*dk a y*dv a y) := by
  unfold jointEvaluation
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro a ha
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro y hy
  ring

/-- Same current model update, different reachable evidence: this is one
precise way a fixed update program acquires a different effective operator. -/
theorem evidence_access_changes_update {E I : Type*} [Fintype E]
    (mass nextMass : E → ℝ) (update : E → I → ℝ) (i : I)
    (h : (∑ e, (nextMass e-mass e)*update e i) ≠ 0) :
    effectiveUpdate nextMass update i ≠ effectiveUpdate mass update i := by
  intro heq
  apply h
  have hsum : (∑ e, (nextMass e-mass e)*update e i) =
      effectiveUpdate nextMass update i-effectiveUpdate mass update i := by
    simp [effectiveUpdate, sub_mul, Finset.sum_sub_distrib]
  rw [hsum, heq, sub_self]

/-- The actual nonlinear displacement is useful when its improvement margin
pays for the entire nonlinear remainder, not just the linearized transfer. -/
theorem nonlinear_transfer_improves (before after linear remainder radius : ℝ)
    (h : after-before = linear+remainder) (hr : |remainder| ≤ radius)
    (hmargin : linear+radius < 0) : after < before := by
  have hh := (le_abs_self remainder).trans hr
  linarith

/-- A component error envelope for the FULL composed beat, including delayed
state. A is a finite-change gain bound, not a fixed five-organ wiring diagram.
The weighted COLUMN inequality accounts for every outgoing error influence. -/
theorem weighted_joint_error_bound {I : Type*} [Fintype I]
    (w old next noise : I → ℝ) (gain : I → I → ℝ) (rho : ℝ)
    (hw : ∀ i, 0 ≤ w i) (he : ∀ i, 0 ≤ old i)
    (hstep : ∀ i, next i ≤ (∑ j, gain i j*old j)+noise i)
    (hcolumns : ∀ j, (∑ i, w i*gain i j) ≤ rho*w j) :
    (∑ i, w i*next i) ≤ rho*(∑ i, w i*old i) + ∑ i, w i*noise i := by
  calc
    _ ≤ ∑ i, w i*((∑ j, gain i j*old j)+noise i) :=
      Finset.sum_le_sum (fun i hi => mul_le_mul_of_nonneg_left (hstep i) (hw i))
    _ = (∑ j, (∑ i, w i*gain i j)*old j) + ∑ i, w i*noise i := by
      simp_rw [mul_add, Finset.mul_sum, Finset.sum_add_distrib]
      rw [Finset.sum_comm]
      congr 1
      apply Finset.sum_congr rfl
      intro j hj
      rw [Finset.sum_mul]
      apply Finset.sum_congr rfl
      intro i hi
      ring
    _ ≤ (∑ j, (rho*w j)*old j) + ∑ i, w i*noise i := by
      have hs : (∑ j, (∑ i, w i*gain i j)*old j) ≤ ∑ j, (rho*w j)*old j := by
        apply Finset.sum_le_sum
        intro j hj
        exact mul_le_mul_of_nonneg_right (hcolumns j) (he j)
      linarith
    _ = _ := by simp_rw [mul_assoc]; rw [← Finset.mul_sum]

#print axioms workspace_coupled_difference
#print axioms workspace_interval_preserved
#print axioms shared_write_changes_other_readout
#print axioms shared_write_loss_difference
#print axioms shared_write_improves
#print axioms effective_update_coupling
#print axioms joint_feedback_expansion
#print axioms evidence_access_changes_update
#print axioms weighted_joint_error_bound
#print axioms nonlinear_transfer_improves

end CGB.JointLearningDynamics

namespace CGB.JointLearningDynamics
open scoped BigOperators
open Finset

/-- The current relation posterior uses this finite normal-equation block
when coordinates and the support set are held fixed. Updating it with an
actual new observation changes all query predictions through the same solve.
This statement does not replace the shared neural prior or its simultaneous
gradient update, and does not treat support eviction as append-only. -/
theorem dot_affine_write {I : Type*} [Fintype I]
    (x w u : I → ℝ) (c : ℝ) :
    (∑ j, x j*(w j+c*u j)) = (∑ j, x j*w j)+c*(∑ j, x j*u j) := by
  simp_rw [mul_add, Finset.sum_add_distrib]
  congr 1
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro j hj
  ring

/-- Exact Sherman--Morrison innovation update expressed by verifiable linear
solve certificates, without postulating a free inverse or a learned bit rule.
Each output coordinate of the vector-valued residual posterior obeys it. -/
theorem ridge_append_normal_equation {I : Type*} [Fintype I]
    (A : I → I → ℝ) (rhs w u x : I → ℝ) (y : ℝ)
    (hw : ∀ i, (∑ j, A i j*w j) = rhs i)
    (hu : ∀ i, (∑ j, A i j*u j) = x i)
    (hd : 1+(∑ j, x j*u j) ≠ 0) :
    ∀ i,
      (∑ j, (A i j+x i*x j) *
        (w j + ((y-(∑ k, x k*w k))/(1+(∑ k, x k*u k)))*u j)) =
        rhs i+x i*y := by
  let c := (y-(∑ k, x k*w k))/(1+(∑ k, x k*u k))
  have hc : c*(1+(∑ k, x k*u k)) = y-(∑ k, x k*w k) := by
    exact div_mul_cancel₀ _ hd
  intro i
  change (∑ j, (A i j+x i*x j)*(w j+c*u j)) = _
  have hsplit : (∑ j, (A i j+x i*x j)*(w j+c*u j)) =
      (∑ j, A i j*(w j+c*u j)) + x i*(∑ j, x j*(w j+c*u j)) := by
    simp_rw [add_mul, Finset.sum_add_distrib]
    congr 1
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro j hj
    ring
  rw [hsplit, dot_affine_write, dot_affine_write, hw, hu]
  calc
    _ = rhs i+x i*((∑ j, x j*w j)+c*(1+(∑ j, x j*u j))) := by ring
    _ = _ := by rw [hc]; ring

/-- The same actual observation shifts an arbitrary other query by its
conditional transfer times its innovation. The cross-query factor may have
either sign: corrections and negative transfer are explained by one formula. -/
theorem ridge_append_changes_query {I : Type*} [Fintype I]
    (w u x query : I → ℝ) (y : ℝ) :
    (∑ j, query j*(w j+((y-(∑ k, x k*w k))/(1+(∑ k, x k*u k)))*u j)) -
      (∑ j, query j*w j) =
      ((∑ j, query j*u j)/(1+(∑ k, x k*u k))) * (y-(∑ k, x k*w k)) := by
  rw [dot_affine_write]
  ring

/-- For fixed support coordinates and additive linear decision scores, a
real residual reverses a strict old preference precisely when its transfer
along the difference of the action features clears the old margin. -/
theorem ridge_append_reverses_choice {I : Type*} [Fintype I]
    (w u x a b : I → ℝ) (y : ℝ) (oldMargin : ℝ)
    (hm : oldMargin = (∑ j, b j*w j) - (∑ j, a j*w j)) :
    let c := (y-(∑ k, x k*w k))/(1+(∑ k, x k*u k))
    (∑ j, b j*(w j+c*u j)) < (∑ j, a j*(w j+c*u j)) ↔
      oldMargin < c*((∑ j, a j*u j)-(∑ j, b j*u j)) := by
  dsimp only
  rw [dot_affine_write, dot_affine_write, hm]
  constructor <;> intro h <;> linarith [mul_sub ((y-∑ k, x k*w k)/(1+∑ k, x k*u k))
    (∑ j, a j*u j) (∑ j, b j*u j)]

#print axioms ridge_append_reverses_choice
#print axioms dot_affine_write
#print axioms ridge_append_normal_equation
#print axioms ridge_append_changes_query

end CGB.JointLearningDynamics

namespace CGB.JointLearningDynamics
open scoped BigOperators
open Finset

/-- Compose actual phase envelopes before applying the whole-body criterion.
The result retains cross-component paths and transports earlier noise through
later dynamics. Individual phases need not be contractions. Repeated use gives
the ordered read/self-hearing/write/credit/commit cycle, with pending state
included among the arbitrary finite error components. -/
theorem two_stage_error_envelope {I : Type*} [Fintype I]
    (first second : I → I → ℝ) (old middle next firstNoise secondNoise : I → ℝ)
    (hsecond : ∀ i k, 0 ≤ second i k)
    (hfirst : ∀ k, middle k ≤ (∑ j, first k j*old j)+firstNoise k)
    (hlast : ∀ i, next i ≤ (∑ k, second i k*middle k)+secondNoise i) :
    ∀ i, next i ≤
      (∑ j, (∑ k, second i k*first k j)*old j) +
      (∑ k, second i k*firstNoise k)+secondNoise i := by
  intro i
  have hsum : (∑ k, second i k*middle k) ≤
      ∑ k, second i k*((∑ j, first k j*old j)+firstNoise k) := by
    apply Finset.sum_le_sum
    intro k hk
    exact mul_le_mul_of_nonneg_left (hfirst k) (hsecond i k)
  calc
    next i ≤ (∑ k, second i k*middle k)+secondNoise i := hlast i
    _ ≤ (∑ k, second i k*((∑ j, first k j*old j)+firstNoise k))+secondNoise i := by linarith
    _ = _ := by
      simp_rw [mul_add, Finset.mul_sum, Finset.sum_add_distrib]
      rw [Finset.sum_comm]
      congr 2
      apply Finset.sum_congr rfl
      intro j hj
      rw [Finset.sum_mul]
      apply Finset.sum_congr rfl
      intro k hk
      ring

#print axioms two_stage_error_envelope
end CGB.JointLearningDynamics


namespace CGB.JointLearningDynamics

/-- The new compression loss uses an existing posterior precision, fixed for
this write. Its unique mean target is the detached evidence-supported mean;
no policy reward or fabricated observation is implied. -/
noncomputable def sharedCompression (base teacher variance : ℝ) : ℝ :=
  (base-teacher)^2/(2*variance)

theorem shared_compression_nonnegative (base teacher variance : ℝ) (hv : 0 < variance) :
    0 ≤ sharedCompression base teacher variance := by
  exact div_nonneg (sq_nonneg _) (by linarith)

theorem shared_compression_zero_iff (base teacher variance : ℝ) (hv : 0 < variance) :
    sharedCompression base teacher variance = 0 ↔ base = teacher := by
  unfold sharedCompression
  rw [div_eq_zero_iff]
  have hne : 2*variance ≠ 0 := by positivity
  simp only [hne, or_false, sq_eq_zero_iff, sub_eq_zero]

/-- If the EXECUTED mean displacement has relative gain in (0,2), the demand
for that remembered correction decreases. An arbitrary neural optimizer is
not asserted to satisfy this gain bound for every query or every world. -/
theorem executed_shared_compression_decreases (base teacher gain : ℝ)
    (hg : 0 < gain) (hg2 : gain < 2) (hne : base ≠ teacher) :
    (base-gain*(base-teacher)-teacher)^2 < (base-teacher)^2 := by
  have he : 0 < (base-teacher)^2 := sq_pos_of_ne_zero (sub_ne_zero.mpr hne)
  have hc : 0 < gain*(2-gain) := mul_pos hg (by linarith)
  have hh := mul_pos hc he
  nlinarith

#print axioms shared_compression_nonnegative
#print axioms shared_compression_zero_iff
#print axioms executed_shared_compression_decreases
end CGB.JointLearningDynamics


namespace CGB.JointLearningDynamics

/-- F is the existing shared state/action transition. Keep the same relative
intention under real and expected responses. This does not execute an action. -/
def responseInnovation {V : Type*} [AddCommGroup V] (F : V → V → V)
    (source action expected observed : V) : V :=
  F source action + (F observed (observed+action-source) -
                    F expected (expected+action-source))

theorem response_innovation_zero {V : Type*} [AddCommGroup V]
    (F : V → V → V) (s a expected : V) :
    responseInnovation F s a expected expected = F s a := by
  simp [responseInnovation]

theorem response_innovation_distinguishes {V : Type*} [AddCommGroup V]
    (F : V → V → V) (s a expected m n : V) :
    responseInnovation F s a expected n - responseInnovation F s a expected m =
      F n (n+a-s)-F m (m+a-s) := by
  unfold responseInnovation
  abel

/-- Joint learning changes F and its expected-response anchor together. Keep
both effects; holding the learned anchor fixed would omit this last term. -/
theorem response_innovation_joint_change {V : Type*} [AddCommGroup V]
    (F G : V → V → V) (s a oldExpected newExpected observed : V) :
    responseInnovation G s a newExpected observed -
      responseInnovation F s a oldExpected observed =
      (G s a-F s a) +
      (G observed (observed+a-s)-F observed (observed+a-s)) -
      (G oldExpected (oldExpected+a-s)-F oldExpected (oldExpected+a-s)) -
      (G newExpected (newExpected+a-s)-G oldExpected (oldExpected+a-s)) := by
  unfold responseInnovation
  abel

/-- Changing a shared base requires re-centring ALL support residuals. The
fixed quadratic weights assumption isolates this base change; changes of
encoder/kernel are the other terms in the existing whole-body expansion. -/
theorem revised_base_changes_query {ι : Type*} [Fintype ι]
    (weight target oldBase newBase : ι → ℝ) (oldQuery newQuery : ℝ) :
    (newQuery + ∑ i, weight i*(target i-newBase i)) -
      (oldQuery + ∑ i, weight i*(target i-oldBase i)) =
      (newQuery-oldQuery) - ∑ i, weight i*(newBase i-oldBase i) := by
  have h : (∑ i, weight i*(target i-newBase i)) +
      (∑ i, weight i*(newBase i-oldBase i)) =
      ∑ i, weight i*(target i-oldBase i) := by
    rw [← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro i hi
    ring
  linarith

#print axioms response_innovation_zero
#print axioms response_innovation_distinguishes
#print axioms response_innovation_joint_change
#print axioms revised_base_changes_query
end CGB.JointLearningDynamics
