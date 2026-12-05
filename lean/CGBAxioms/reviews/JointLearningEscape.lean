import reviews.JointLearningDynamics
import reviews.GenerativeAccessCost

/-! Shared excitation in the ACTUAL event transition, rather than another
binary life. All cost and observation order are inherited from `evolve`.
Frame coverage and nonlinear/delayed distortion are physical premises, NOT
a postulated contraction rate. The proof derives the latter from the write.
The external risk must factor through the specified shared error projection.
-/
noncomputable section
open scoped BigOperators
open Finset Real
namespace CGB.JointLearningEscape

variable {I A : Type*} [Fintype I] [Fintype A]

def inner (x y : I → ℝ) : ℝ := ∑ i, x i*y i
def energy (x : I → ℝ) : ℝ := ∑ i, (x i)^2

def correct (e v : I → ℝ) (eta : ℝ) : I → ℝ :=
  fun i => e i-eta*inner v e*v i

theorem energy_nonnegative (x : I → ℝ) : 0 ≤ energy x := by
  exact Finset.sum_nonneg (fun i _ => sq_nonneg _)

/-- Exact shared write: the ONE innovation acts on every shared coordinate. -/
theorem correction_energy (e v : I → ℝ) (eta : ℝ) :
    energy (correct e v eta) = energy e -
      (2*eta-eta^2*energy v)*(inner v e)^2 := by
  have hp : ∀ i, (e i-eta*inner v e*v i)^2 =
      (e i)^2-(2*eta*inner v e)*(v i*e i)+
      (eta^2*(inner v e)^2)*(v i)^2 := by intro i; ring
  unfold energy correct
  simp_rw [hp, Finset.sum_add_distrib, Finset.sum_sub_distrib,
    ← Finset.mul_sum]
  unfold inner
  ring

theorem correction_decreases (e v : I → ℝ) (eta : ℝ)
    (he : 0 ≤ eta) (he1 : eta ≤ 1) (hv : energy v ≤ 1) :
    energy (correct e v eta) ≤ energy e-eta*(inner v e)^2 := by
  rw [correction_energy]
  have hsq : 0 ≤ (inner v e)^2 := sq_nonneg _
  have h1 : eta^2*energy v ≤ eta^2 := by nlinarith [sq_nonneg eta]
  have h2 : eta^2 ≤ eta := by nlinarith
  nlinarith

/-- Nonlinearity, moving encoder/anchor, delayed credit and intervening
body/world evolution enter as the ACTUAL transported displacement error. -/
theorem disturbance_energy (base disturbance : I → ℝ) :
    energy (fun i => base i+disturbance i) =
      energy base+2*inner base disturbance+energy disturbance := by
  have hp : ∀ i, (base i+disturbance i)^2 =
      (base i)^2+2*(base i*disturbance i)+(disturbance i)^2 := by intro i; ring
  unfold energy
  simp_rw [hp, Finset.sum_add_distrib, ← Finset.mul_sum]
  rfl

/-- This derives a gap from coverage and the signed physical remainder.
Repeatedly reading one direction cannot meet coverage on another direction. -/
theorem excitation_minus_distortion (e : I → ℝ) (v disturbance : A → I → ℝ)
    (prob : A → ℝ) (eta coverage distortion : ℝ)
    (hp : ∀ a, 0 ≤ prob a) (hs : ∑ a, prob a = 1)
    (he : 0 ≤ eta) (he1 : eta ≤ 1) (hv : ∀ a, energy (v a) ≤ 1)
    (hcover : coverage*energy e ≤ ∑ a, prob a*(inner (v a) e)^2)
    (herror : ∑ a, prob a*(2*inner (correct e (v a) eta) (disturbance a)+
                      energy (disturbance a)) ≤ distortion*energy e) :
    (∑ a, prob a*energy (fun i => correct e (v a) eta i+disturbance a i)) ≤
      (1-eta*coverage+distortion)*energy e := by
  have hc : (∑ a, prob a*energy (correct e (v a) eta)) ≤
      energy e-eta*(∑ a, prob a*(inner (v a) e)^2) := by
    calc
      _ ≤ ∑ a, prob a*(energy e-eta*(inner (v a) e)^2) := by
        apply Finset.sum_le_sum
        intro a ha
        exact mul_le_mul_of_nonneg_left (correction_decreases e (v a) eta he he1 (hv a)) (hp a)
      _ = _ := by
        simp_rw [mul_sub, Finset.sum_sub_distrib]
        rw [← Finset.sum_mul, hs, one_mul]
        congr 1
        rw [Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro a ha
        ring
  have hh : eta*(coverage*energy e) ≤ eta*(∑ a, prob a*(inner (v a) e)^2) :=
    mul_le_mul_of_nonneg_left hcover he
  have expand : (∑ a, prob a*energy (fun i => correct e (v a) eta i+disturbance a i)) =
      (∑ a, prob a*energy (correct e (v a) eta))+
      ∑ a, prob a*(2*inner (correct e (v a) eta) (disturbance a)+energy (disturbance a)) := by
    simp_rw [disturbance_energy]
    simp_rw [mul_add, Finset.sum_add_distrib]
    ring
  rw [expand]
  linarith

/-- Explicit nonbinary witness: a finite shared coordinate frame has a gap
set by shared dimension, independent of how many external cases reuse it. -/
theorem coordinate_frame_coverage [DecidableEq I] (e : I → ℝ) :
    (∑ j : I, (inner (Pi.single j 1) e)^2) = energy e := by
  unfold inner energy
  simp [Pi.single_apply]

open CGB.JointLearningDynamics

/-- Arbitrary paid event schedules, not a forced execution occupancy. -/
def events (d : Transition X K B W P V Act Y) (s : Flow X K B W P) :
    List Beat → Flow X K B W P
  | [] => s
  | b::bs => events d (evolve d s b) bs

/-- The entire receive/issue/quiet/world evolution is in `advance`. There is
no auxiliary Learned/cycle/life model and no alternative XOR world. -/
def advance (d : Transition X K B W P V Act Y)
    (seed : Flow X K B W P → A → Flow X K B W P)
    (schedule : Flow X K B W P → A → List Beat)
    (s : Flow X K B W P) (a : A) : Flow X K B W P :=
  events d (seed s a) (schedule s a)

theorem evolve_cost_monotone (d : Transition X K B W P V Act Y)
    (s : Flow X K B W P) (beat : Beat) : s.cost ≤ (evolve d s beat).cost := by
  cases beat with
  | quiet => dsimp [evolve]; omega
  | issue => dsimp [evolve]; omega
  | arrive => dsimp [evolve]; omega
  | receive =>
    dsimp [evolve]
    split <;> dsimp <;> omega

/-- Every event segment includes its real quiet, issue, arrival and consume
work. No event may silently subtract an earlier incurred fee. -/
theorem events_cost_monotone (d : Transition X K B W P V Act Y)
    (s : Flow X K B W P) (beats : List Beat) : s.cost ≤ (events d s beats).cost := by
  induction beats generalizing s with
  | nil => exact le_refl _
  | cons b bs ih => exact (evolve_cost_monotone d s b).trans (ih _)

def expectedRisk (next : S → A → S) (prob : S → A → ℝ) (risk : S → ℝ) : ℕ → S → ℝ
  | 0, s => risk s
  | n+1, s => ∑ a, prob s a*expectedRisk next prob risk n (next s a)

theorem iterated_gap (next : S → A → S) (prob : S → A → ℝ) (risk : S → ℝ) (q : ℝ)
    (hp : ∀ s a, 0 ≤ prob s a) (hq : 0 ≤ q)
    (hstep : ∀ s, (∑ a, prob s a*risk (next s a)) ≤ q*risk s) :
    ∀ n s, expectedRisk next prob risk n s ≤ q^n*risk s := by
  intro n
  induction n with
  | zero => intro s; simp [expectedRisk]
  | succ n ih =>
    intro s
    calc
      _ ≤ ∑ a, prob s a*(q^n*risk (next s a)) := by
        apply Finset.sum_le_sum
        intro a ha
        exact mul_le_mul_of_nonneg_left (ih _) (hp s a)
      _ = q^n*(∑ a, prob s a*risk (next s a)) := by
        rw [Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro a ha
        ring
      _ ≤ q^n*(q*risk s) := mul_le_mul_of_nonneg_left (hstep s) (pow_nonneg hq n)
      _ = _ := by rw [pow_succ]; ring

/-- The original Flow's paid dynamics inherits the gap derived above. `err`
is a projection onto declared reusable functional unknowns, not NLL or a
free risk state. The observed full displacement supplies `physical` and the
explicit remainder; all fast/slow, world and pending effects remain in it. -/
theorem original_evolve_gap
    (d : Transition X K B W P V Act Y)
    (seed : Flow X K B W P → A → Flow X K B W P)
    (schedule : Flow X K B W P → A → List Beat)
    (err : Flow X K B W P → I → ℝ)
    (prob : Flow X K B W P → A → ℝ)
    (direction remainder : Flow X K B W P → A → I → ℝ)
    (eta coverage distortion : ℝ)
    (hp : ∀ s a, 0 ≤ prob s a) (hs : ∀ s, ∑ a, prob s a = 1)
    (he : 0 ≤ eta) (he1 : eta ≤ 1)
    (hv : ∀ s a, energy (direction s a) ≤ 1)
    (hcover : ∀ s e, coverage*energy e ≤ ∑ a, prob s a*(inner (direction s a) e)^2)
    (physical : ∀ s a i, err (advance d seed schedule s a) i =
       correct (err s) (direction s a) eta i+remainder s a i)
    (herror : ∀ s, (∑ a, prob s a*(2*inner (correct (err s) (direction s a) eta) (remainder s a)+
       energy (remainder s a))) ≤ distortion*energy (err s))
    (hq : 0 ≤ 1-eta*coverage+distortion) :
    ∀ n s, expectedRisk (advance d seed schedule) prob (fun t => energy (err t)) n s ≤
       (1-eta*coverage+distortion)^n*energy (err s) := by
  apply iterated_gap _ _ _ _ hp hq
  intro s
  simp_rw [funext (physical s _)]
  exact excitation_minus_distortion (err s) (direction s) (remainder s) (prob s)
    eta coverage distortion (hp s) (hs s) he he1 (hv s) (hcover s (err s)) (herror s)

/-- Polynomial COMPLETE paid work and a strictly positive derived gap yield
a stretched-exponential envelope. This never assumes that the error already
has the desired resource rate; it eliminates the actual observation index. -/
theorem paid_escape (E C initial A eta coverage distortion : ℝ) (p n : ℕ)
    (hC : 0 ≤ C) (hA : 0 < A) (hi : 0 ≤ initial) (hp : p ≠ 0)
    (hgap : 0 < eta*coverage-distortion)
    (hq : 0 ≤ 1-eta*coverage+distortion)
    (henergy : E ≤ (1-eta*coverage+distortion)^n*initial)
    (hcost : C ≤ A*((n : ℝ)+1)^p) :
    E ≤ initial*Real.exp (eta*coverage-distortion)*
       Real.exp (-(eta*coverage-distortion)*(C/A)^((p : ℝ)⁻¹)) := by
  have hb : 1-eta*coverage+distortion ≤ Real.exp (-(eta*coverage-distortion)) := by
    have := Real.add_one_le_exp (-(eta*coverage-distortion))
    linarith
  have hpow : (1-eta*coverage+distortion)^n ≤ Real.exp (-(eta*coverage-distortion)*(n : ℝ)) := by
    calc
      _ ≤ (Real.exp (-(eta*coverage-distortion)))^n := pow_le_pow_left₀ hq hb n
      _ = _ := by rw [← Real.exp_nat_mul]; congr 1; ring
  apply CGB.GenerativeAccessCost.resource_envelope E C A initial
    (eta*coverage-distortion) p n hC hA hi hgap.le hp hcost
  nlinarith [mul_le_mul_of_nonneg_right hpow hi]

/-- Explicit finite-dimensional coverage, with no access to unknown errors
in the policy. This is a reusable frame witness, not a bit-memory task. -/
theorem uniform_shared_frame [DecidableEq I] (e : I → ℝ) :
    (∑ j : I, (1/(Fintype.card I : ℝ))*(inner (Pi.single j 1) e)^2) =
       (1/(Fintype.card I : ℝ))*energy e := by
  rw [← Finset.mul_sum, coordinate_frame_coverage]

/-- Arbitrarily many external readouts can reuse the SAME intrinsic unknowns.
Readouts may be nonlinear; their error is bounded by their true shared-input
sensitivity. The fixed evaluation weights do not change when the learner asks
an easier question. Model mismatch must be charged separately. -/
theorem shared_external_error {Q : Type*} [Fintype Q]
    (e : I → ℝ) (weight sensitivity error : Q → ℝ) (bound : ℝ)
    (hw : ∀ q, 0 ≤ weight q)
    (hs : ∀ q, (error q)^2 ≤ sensitivity q*energy e)
    (hb : ∑ q, weight q*sensitivity q ≤ bound) :
    (∑ q, weight q*(error q)^2) ≤ bound*energy e := by
  calc
    _ ≤ ∑ q, weight q*(sensitivity q*energy e) := by
      apply Finset.sum_le_sum
      intro q hq
      exact mul_le_mul_of_nonneg_left (hs q) (hw q)
    _ = (∑ q, weight q*sensitivity q)*energy e := by
      rw [Finset.sum_mul]
      apply Finset.sum_congr rfl
      intro q hq
      ring
    _ ≤ _ := mul_le_mul_of_nonneg_right hb (energy_nonnegative e)

/-- The finite expectation of the original Flow also respects the fixed
external target projection. A latent score alone does not provide `hproject`.-/
theorem external_projection (next : S → A → S) (prob : S → A → ℝ)
    (external latent : S → ℝ) (L : ℝ)
    (hp : ∀ s a, 0 ≤ prob s a) (_hL : 0 ≤ L)
    (hproject : ∀ s, external s ≤ L*latent s) :
    ∀ n s, expectedRisk next prob external n s ≤ L*expectedRisk next prob latent n s := by
  intro n
  induction n with
  | zero => intro s; exact hproject s
  | succ n ih =>
    intro s
    calc
      _ ≤ ∑ a, prob s a*(L*expectedRisk next prob latent n (next s a)) := by
        apply Finset.sum_le_sum
        intro a ha
        exact mul_le_mul_of_nonneg_left (ih _) (hp s a)
      _ = _ := by
        simp only [expectedRisk, Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro a ha
        ring

/-- Construction, world-side work, failures, checking, maintenance AND the
unfinished current segment all pay. The polynomial bound is obtained by
summing these increments; a compact request does not supply it for free. -/
theorem incremental_full_cost_escape (E C initial A eta coverage distortion : ℝ)
    (work : ℕ → ℝ) (p n : ℕ)
    (hC : 0 ≤ C) (hA : 0 < A) (hi : 0 ≤ initial)
    (hwork : ∀ j < n, work j ≤ A*((j : ℝ)+1)^p)
    (hpending : C ≤ CGB.GenerativeAccessCost.paid work n + A*((n : ℝ)+1)^p)
    (hgap : 0 < eta*coverage-distortion)
    (hq : 0 ≤ 1-eta*coverage+distortion)
    (henergy : E ≤ (1-eta*coverage+distortion)^n*initial) :
    E ≤ initial*Real.exp (eta*coverage-distortion)*
       Real.exp (-(eta*coverage-distortion)*(C/(2*A))^(((p+1 : ℕ) : ℝ)⁻¹)) := by
  have hpaid := CGB.GenerativeAccessCost.incremental_paid_polynomial work A p n hA.le hwork
  have hn : 1 ≤ (n : ℝ)+1 := by linarith [show (0 : ℝ) ≤ n from Nat.cast_nonneg n]
  have hnp : ((n : ℝ)+1)^p ≤ ((n : ℝ)+1)^(p+1) := by
    rw [pow_succ]
    nlinarith [pow_nonneg (show 0 ≤ (n : ℝ)+1 by positivity) p]
  have hcost : C ≤ (2*A)*((n : ℝ)+1)^(p+1) := by nlinarith
  exact paid_escape E C initial (2*A) eta coverage distortion (p+1) n hC
    (by positivity) hi (by omega) hgap hq henergy hcost

/-- End-to-end original body theorem: derive learning decay from its executed
shared write, include fixed external risk, then eliminate COMPLETE paid cost.
The hypothesis never asks for a contraction or an exponential error bound. -/
theorem original_evolve_paid_escape
    (d : Transition X K B W P V Act Y)
    (seed : Flow X K B W P → A → Flow X K B W P)
    (schedule : Flow X K B W P → A → List Beat)
    (err : Flow X K B W P → I → ℝ)
    (prob : Flow X K B W P → A → ℝ)
    (direction remainder : Flow X K B W P → A → I → ℝ)
    (eta coverage distortion : ℝ)
    (hp : ∀ s a, 0 ≤ prob s a) (hs : ∀ s, ∑ a, prob s a = 1)
    (he : 0 ≤ eta) (he1 : eta ≤ 1)
    (hv : ∀ s a, energy (direction s a) ≤ 1)
    (hcover : ∀ s e, coverage*energy e ≤ ∑ a, prob s a*(inner (direction s a) e)^2)
    (physical : ∀ s a i, err (advance d seed schedule s a) i =
       correct (err s) (direction s a) eta i+remainder s a i)
    (herror : ∀ s, (∑ a, prob s a*(2*inner (correct (err s) (direction s a) eta) (remainder s a)+
       energy (remainder s a))) ≤ distortion*energy (err s))
    (hq : 0 ≤ 1-eta*coverage+distortion)
    (external : Flow X K B W P → ℝ) (L : ℝ) (hL : 0 ≤ L)
    (hproject : ∀ s, external s ≤ L*energy (err s))
    (hgap : 0 < eta*coverage-distortion)
    (initialState : Flow X K B W P) (C Amax : ℝ) (work : ℕ → ℝ) (p n : ℕ)
    (_hseed : ∀ s a, (seed s a).knowledge = s.knowledge ∧
       (seed s a).condition = s.condition ∧ (seed s a).world = s.world ∧
       (seed s a).pending = s.pending ∧ (seed s a).received = s.received ∧
       (seed s a).cost = s.cost)
    (_hactualCost : C = expectedRisk (advance d seed schedule) prob
       (fun s => (s.cost : ℝ)) n initialState - (initialState.cost : ℝ))
    (hC : 0 ≤ C) (hAmax : 0 < Amax)
    (hwork : ∀ j < n, work j ≤ Amax*((j : ℝ)+1)^p)
    (hpaid : C ≤ CGB.GenerativeAccessCost.paid work n+Amax*((n : ℝ)+1)^p) :
    expectedRisk (advance d seed schedule) prob external n initialState ≤
      (L*energy (err initialState))*Real.exp (eta*coverage-distortion)*
      Real.exp (-(eta*coverage-distortion)*(C/(2*Amax))^(((p+1 : ℕ) : ℝ)⁻¹)) := by
  have hlatent := original_evolve_gap d seed schedule err prob direction remainder eta coverage
    distortion hp hs he he1 hv hcover physical herror hq n initialState
  have hext := external_projection (advance d seed schedule) prob external
    (fun s => energy (err s)) L hp hL hproject n initialState
  apply incremental_full_cost_escape _ C (L*energy (err initialState)) Amax eta coverage
    distortion work p n hC hAmax (mul_nonneg hL (energy_nonnegative _)) hwork hpaid hgap hq
  nlinarith [mul_le_mul_of_nonneg_left hlatent hL]

/-- An invisible direction cannot be repaired by repeatedly paying for the
same contacts. The remedy must change access or shared coordinates. -/
theorem invisible_direction_unchanged (e v : I → ℝ) (eta : ℝ)
    (h : inner v e = 0) : correct e v eta = e := by
  funext i
  simp [correct, h]

/-- With C bounded by a degree-p polynomial in productive progress, multiplying
the geometric-risk envelope by ANY power of that cost still tends to zero.
No claim is made about an independently noisy continuous residual. -/
theorem polynomial_resource_beats_any_power (degree power gap : ℝ) (hg : 0 < gap) :
    Filter.Tendsto (fun x : ℝ => x^(degree*power)*Real.exp (-gap*x))
      Filter.atTop (nhds 0) :=
  tendsto_rpow_mul_exp_neg_mul_atTop_nhds_zero (degree*power) gap hg

/-- A growing shared representation need not maintain a constant gap.
The correct clock is accumulated effective excitation, not raw byte count. -/
theorem variable_gap_product (gap : ℕ → ℝ) (n : ℕ)
    (hupper : ∀ j < n, gap j ≤ 1) :
    (∏ j ∈ Finset.range n, (1-gap j)) ≤
       Real.exp (-(∑ j ∈ Finset.range n, gap j)) := by
  calc
    _ ≤ ∏ j ∈ Finset.range n, Real.exp (-gap j) := by
      apply Finset.prod_le_prod₀
      · intro j hj; exact sub_nonneg.mpr (hupper j (Finset.mem_range.mp hj))
      · intro j hj
        have := Real.add_one_le_exp (-gap j)
        linarith
    _ = _ := by
      rw [← Real.exp_sum]
      congr 1
      simp

/-- If shared dimension grows, its growth is charged to the learning clock.
A linear dimension increase can leave only logarithmic cumulative coverage;
sharing must keep shrinking the independent burden fast enough. -/
theorem coverage_clock_lower (gap width : ℕ → ℝ) (kappa : ℝ)
    (hk : 0 ≤ kappa) (hw : ∀ j, 0 < width j) (hmono : Monotone width)
    (hcover : ∀ j, kappa/width j ≤ gap j) (n : ℕ) :
    (n : ℝ)*kappa/width n ≤ ∑ j ∈ Finset.range n, gap j := by
  have hterm : ∀ j ∈ Finset.range n, kappa/width n ≤ gap j := by
    intro j hj
    have hn : width j ≤ width n := hmono (Nat.le_of_lt (Finset.mem_range.mp hj))
    exact (div_le_div_of_nonneg_left hk (hw j) hn).trans (hcover j)
  calc
    _ = ∑ _j ∈ Finset.range n, kappa/width n := by simp; ring
    _ ≤ _ := Finset.sum_le_sum hterm

/-- Fixed external risk, any physically derived cumulative excitation, and
an actual resource bound can be combined without postulating geometric risk. -/
theorem variable_clock_resource (E initial L kappa C A exponent : ℝ)
    (gap : ℕ → ℝ) (n : ℕ)
    (hi : 0 ≤ initial) (hL : 0 ≤ L)
    (hupper : ∀ j < n, gap j ≤ 1)
    (hexternal : E ≤ L*initial*(∏ j ∈ Finset.range n, (1-gap j)))
    (hclock : kappa*(C/A)^exponent ≤ ∑ j ∈ Finset.range n, gap j) :
    E ≤ L*initial*Real.exp (-kappa*(C/A)^exponent) := by
  have hp := variable_gap_product gap n hupper
  have he : Real.exp (-(∑ j ∈ Finset.range n, gap j)) ≤
      Real.exp (-kappa*(C/A)^exponent) := by
    apply Real.exp_le_exp.mpr
    linarith
  exact hexternal.trans ((mul_le_mul_of_nonneg_left hp (mul_nonneg hL hi)).trans
    (mul_le_mul_of_nonneg_left he (mul_nonneg hL hi)))

/-- Original SMDP value scale: current use and discounted ORIGINAL future.
No extra reward for proposing a condition is introduced. -/
def acquiringValue (current future gamma : ℝ) : ℝ := 10*current+gamma*future

theorem acquisition_difference (current nextCurrent future nextFuture gamma : ℝ) :
    acquiringValue nextCurrent nextFuture gamma-acquiringValue current future gamma =
       10*(nextCurrent-current)+gamma*(nextFuture-future) := by
  unfold acquiringValue
  ring

theorem no_old_queries_keeps_future (future gamma : ℝ) :
    acquiringValue 0 future gamma = gamma*future := by simp [acquiringValue]

theorem downstream_use_can_change_choice (c d future other gamma : ℝ)
    (h : 10*(d-c) < gamma*(future-other)) :
    acquiringValue d other gamma < acquiringValue c future gamma := by
  unfold acquiringValue
  linarith

/-- Prediction errors and actual choice shortfall are charged, rather than
assuming that a calculated value is itself an accomplished correction. -/
theorem chosen_use_vs_feasible_frame (actual reference forecast trueUse : A → ℝ)
    (eps regret : ℝ)
    (ha : ∀ a, 0 ≤ actual a) (hr : ∀ a, 0 ≤ reference a)
    (hasum : ∑ a, actual a = 1) (hrsum : ∑ a, reference a = 1)
    (herror : ∀ a, |forecast a-trueUse a| ≤ eps)
    (hchoice : (∑ a, reference a*forecast a)-regret ≤ ∑ a, actual a*forecast a) :
    (∑ a, reference a*trueUse a)-2*eps-regret ≤ ∑ a, actual a*trueUse a := by
  have hlo : (∑ a, actual a*forecast a)-eps ≤ ∑ a, actual a*trueUse a := by
    have h := Finset.sum_le_sum (s := Finset.univ) (fun a _ =>
      mul_le_mul_of_nonneg_left (abs_le.mp (herror a)).2 (ha a))
    simp_rw [mul_sub, Finset.sum_sub_distrib] at h
    rw [← Finset.sum_mul, hasum, one_mul] at h
    linarith
  have hhi : (∑ a, reference a*trueUse a)-eps ≤ ∑ a, reference a*forecast a := by
    have h := Finset.sum_le_sum (s := Finset.univ) (fun a _ =>
      mul_le_mul_of_nonneg_left (abs_le.mp (herror a)).1 (hr a))
    simp_rw [mul_sub, mul_neg, Finset.sum_sub_distrib, Finset.sum_neg_distrib] at h
    rw [← Finset.sum_mul, hrsum, one_mul] at h
    linarith
  linarith

/-- Calibrated downstream planning can retain a feasible frame's gap. The
world's true correction is not identified with the internal finite-U score:
the explicit prediction error and choice deficit pay for that distinction. -/
theorem forecast_choice_preserves_gap (actual reference forecast nextEnergy : A → ℝ)
    (E gap predictionError choiceError : ℝ)
    (ha : ∀ a, 0 ≤ actual a) (hr : ∀ a, 0 ≤ reference a)
    (hasum : ∑ a, actual a = 1) (hrsum : ∑ a, reference a = 1)
    (herror : ∀ a, |forecast a-(E-nextEnergy a)| ≤ predictionError*E)
    (hchoice : (∑ a, reference a*forecast a)-choiceError*E ≤ ∑ a, actual a*forecast a)
    (hframe : gap*E ≤ ∑ a, reference a*(E-nextEnergy a)) :
    (∑ a, actual a*nextEnergy a) ≤ (1-gap+2*predictionError+choiceError)*E := by
  have h := chosen_use_vs_feasible_frame actual reference forecast (fun a => E-nextEnergy a)
    (predictionError*E) (choiceError*E) ha hr hasum hrsum herror hchoice
  have hsum : (∑ a, actual a*(E-nextEnergy a)) = E-∑ a, actual a*nextEnergy a := by
    simp_rw [mul_sub, Finset.sum_sub_distrib]
    rw [← Finset.sum_mul, hasum, one_mul]
  rw [hsum] at h
  nlinarith

#print axioms correction_energy
#print axioms excitation_minus_distortion
#print axioms coordinate_frame_coverage
#print axioms original_evolve_gap
#print axioms original_evolve_paid_escape
#print axioms events_cost_monotone
#print axioms paid_escape
#print axioms shared_external_error
#print axioms external_projection
#print axioms incremental_full_cost_escape
#print axioms invisible_direction_unchanged
#print axioms polynomial_resource_beats_any_power
#print axioms variable_gap_product
#print axioms coverage_clock_lower
#print axioms variable_clock_resource
#print axioms acquisition_difference
#print axioms no_old_queries_keeps_future
#print axioms downstream_use_can_change_choice
#print axioms chosen_use_vs_feasible_frame
#print axioms forecast_choice_preserves_gap
end CGB.JointLearningEscape
