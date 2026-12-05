import reviews.JointLearningEscape
import Mathlib.Topology.Algebra.InfiniteSum.Real

/-! Growing, nonlinear shared laws and a fixed countably infinite task risk.
The learned laws are selected from actual evidence, not inserted into the
predictor as known XORs. The theorem charges local candidate search, precision,
all failed branches, revalidation, world work, maintenance and unfinished work.
It is a construction contract for the original Flow, not another simulated life.
-/
noncomputable section
open scoped BigOperators
open Finset Real
namespace CGB.JointLearningGenerativeClosure
attribute [local instance] Classical.propDecidable

/-- Arbitrary finite arity, arbitrary depth, reused rule identities. A rule is
a function, so the semantics need not be linear or even continuous. -/
inductive Term (V : Type*) where
  | literal : V → Term V
  | apply : ℕ → (arity : ℕ) → (Fin arity → Term V) → Term V

def eval (law : ℕ → (n : ℕ) → (Fin n → V) → V) : Term V → V
  | .literal x => x
  | .apply j n args => law j n (fun i => eval law (args i))

def usesBefore (n : ℕ) : Term V → Prop
  | .literal _ => True
  | .apply j _ args => j < n ∧ ∀ i, usesBefore n (args i)

/-- One correctly identified law acts in every expression that reuses it.
The size/number of expressions is absent from the identification burden;
their actual evaluation cost is still charged separately below. -/
theorem shared_semantics (truth learned : ℕ → (n : ℕ) → (Fin n → V) → V)
    (n : ℕ) (h : ∀ j < n, learned j = truth j) (t : Term V)
    (ht : usesBefore n t) : eval learned t = eval truth t := by
  induction t with
  | literal x => rfl
  | apply j arity args ih =>
    simp only [usesBefore] at ht
    simp only [eval, h j ht.1]
    congr 1
    funext i
    exact ih i (ht.2 i)

/-- The truth is not given to the selector: real evidence scores must
separate it from every wrong local candidate, and prediction error is paid. -/
theorem evidence_selects_law {A : Type*} [DecidableEq A]
    (candidates : Finset A) (truth selected : A) (score estimate : A → ℝ)
    (gap error : ℝ) (ht : truth ∈ candidates) (hs : selected ∈ candidates)
    (hmargin : ∀ a ∈ candidates, a ≠ truth → score a + gap ≤ score truth)
    (herror : ∀ a ∈ candidates, |estimate a - score a| ≤ error)
    (hchoose : estimate truth ≤ estimate selected) (hgap : 2*error < gap) :
    selected = truth := by
  by_contra hn
  have hm := hmargin selected hs hn
  have h1 := (abs_le.mp (herror truth ht)).1
  have h2 := (abs_le.mp (herror selected hs)).2
  linarith

/-- Identification is semantic: distinct encodings of the SAME law do not
need to be separated. The real channel need only separate wrong functions. -/
theorem evidence_selects_semantics {A : Type*}
    (candidates : Finset A) (truth selected : A) (same : A → A → Prop)
    (score estimate : A → ℝ) (gap error : ℝ)
    (ht : truth ∈ candidates) (hs : selected ∈ candidates)
    (hmargin : ∀ a ∈ candidates, ¬same a truth → score a + gap ≤ score truth)
    (herror : ∀ a ∈ candidates, |estimate a - score a| ≤ error)
    (hchoose : estimate truth ≤ estimate selected) (hgap : 2*error < gap) :
    same selected truth := by
  by_contra hn
  have hm := hmargin selected hs hn
  have h1 := (abs_le.mp (herror truth ht)).1
  have h2 := (abs_le.mp (herror selected hs)).2
  linarith

/-- Connect discrete structural mistakes to continuous score calibration.
A wrong ranking consumes genuine score error relative to the real margin;
one cannot substitute an arbitrary latent embedding distance for this error. -/
theorem wrong_choice_requires_calibration (trueBest trueWrong estimatedBest estimatedWrong gap : ℝ)
    (hg : 0 ≤ gap) (hm : trueWrong + gap ≤ trueBest)
    (hc : estimatedBest ≤ estimatedWrong) :
    gap^2 ≤ 2*((estimatedBest-trueBest)^2+(estimatedWrong-trueWrong)^2) := by
  have hdiff : gap ≤ (estimatedWrong-trueWrong)-(estimatedBest-trueBest) := by linarith
  have hsq : gap^2 ≤ ((estimatedWrong-trueWrong)-(estimatedBest-trueBest))^2 := by
    nlinarith
  nlinarith [sq_nonneg ((estimatedWrong-trueWrong)+(estimatedBest-trueBest))]

/-- A new local application binds finitely many open ports to already
constructed nodes. All bindings are counted, including unsuccessful ones.
`arity` is a parameter of the claimed environment, never a mandated 2 or 4. -/
theorem local_rebindings_count (available arity : ℕ) :
    Fintype.card (Fin arity → Fin available) = available^arity := by simp

structure Node (previous : ℕ) where
  rule : ℕ
  arity : ℕ
  parent : Fin arity → Fin previous

/-- Pure evaluation of ONE new application over retained results. If using
the result in the world costs more, that extra cost belongs in `unit` below.
This is a semantic operation on K, not a second evolve/life state machine. -/
def appendNode (law : ℕ → (n : ℕ) → (Fin n → V) → V)
    {n : ℕ} (values : Fin n → V) (node : Node n) : Fin (n+1) → V :=
  Fin.lastCases (law node.rule node.arity (fun i => values (node.parent i))) values

theorem append_preserves_old (law : ℕ → (n : ℕ) → (Fin n → V) → V)
    {n : ℕ} (values : Fin n → V) (node : Node n) (i : Fin n) :
    appendNode law values node i.castSucc = values i := by simp [appendNode]

theorem append_uses_retained (law : ℕ → (n : ℕ) → (Fin n → V) → V)
    {n : ℕ} (values : Fin n → V) (node : Node n) :
    appendNode law values node (Fin.last n) =
      law node.rule node.arity (fun i => values (node.parent i)) := by simp [appendNode]

/-- This equality is the local sharing mechanism: once the parents and
selected function are correct, their newly bound composition is correct. -/
theorem append_correct (truth learned : ℕ → (n : ℕ) → (Fin n → V) → V)
    {n : ℕ} (truthValues learnedValues : Fin n → V) (node : Node n)
    (hv : learnedValues = truthValues) (hl : learned node.rule = truth node.rule) :
    appendNode learned learnedValues node = appendNode truth truthValues node := by
  subst learnedValues
  unfold appendNode
  rw [hl]

/-- A first-error event only uses a correct earlier prefix. Thus a candidate
set is required to be complete under the true prefix, not under a false one. -/
def firstFailure (good : ℕ → Prop) [DecidablePred good] (j : ℕ) : ℝ :=
  if (∀ i < j, good i) ∧ ¬good j then 1 else 0

theorem firstFailure_nonnegative (good : ℕ → Prop) [DecidablePred good] (j : ℕ) :
    0 ≤ firstFailure good j := by unfold firstFailure; split <;> norm_num

theorem failure_has_first (good : ℕ → Prop) [DecidablePred good] (n : ℕ)
    (hb : ¬ ∀ j < n, good j) :
    1 ≤ ∑ j ∈ Finset.range n, firstFailure good j := by
  classical
  have hex : ∃ j, j < n ∧ ¬good j := by simpa using hb
  let j := Nat.find hex
  have hj : j < n ∧ ¬good j := Nat.find_spec hex
  have hi : ∀ i < j, good i := by
    intro i hij
    by_contra hbad
    exact Nat.find_min hex hij ⟨lt_trans hij hj.1, hbad⟩
  have hv : firstFailure good j = 1 := by
    unfold firstFailure
    split
    · rfl
    · next h => exact (h ⟨hi, hj.2⟩).elim
  have hn : j ∈ Finset.range n := Finset.mem_range.mpr hj.1
  have hh := Finset.single_le_sum (fun i _ => firstFailure_nonnegative good i) hn
  simpa only [hv] using hh

/-- Under a correct prefix, valid candidate completion and scoring imply a
correct law unless the real evidence deviates. This is the first-error link
from an external concentration bound, not a postulated learning contraction. -/
theorem first_failure_requires_bad_evidence (good : ℕ → Prop)
    [DecidablePred good] (j : ℕ) (badEvidence : Prop) [Decidable badEvidence]
    (hselect : (∀ i < j, good i) → ¬badEvidence → good j) :
    firstFailure good j ≤ (if badEvidence then 1 else 0) := by
  unfold firstFailure
  split
  · next h =>
      have hb : badEvidence := by
        by_contra hn
        exact h.2 (hselect h.1 hn)
      simp [hb]
  · split <;> norm_num

/-- Fixed, countably infinite task distribution. The actual readout's loss
must be bounded by uncovered tasks plus genuine structure/decoder failure.
This includes the decoder error; latent distance is not substituted for it. -/
theorem infinite_task_risk (weight loss uncovered : ℕ → ℝ) (bad : ℝ)
    (hw : ∀ q, 0 ≤ weight q) (hs : Summable weight)
    (hm : ∑' q, weight q ≤ 1) (hb : 0 ≤ bad)
    (hl : ∀ q, 0 ≤ loss q) (hu : ∀ q, 0 ≤ uncovered q)
    (hub : ∀ q, uncovered q ≤ 1)
    (hcover : ∀ q, loss q ≤ uncovered q + bad) :
    (∑' q, weight q * loss q) ≤ (∑' q, weight q * uncovered q) + bad := by
  have hsU : Summable (fun q => weight q * uncovered q) :=
    Summable.of_nonneg_of_le (fun q => mul_nonneg (hw q) (hu q))
      (fun q => by simpa using mul_le_mul_of_nonneg_left (hub q) (hw q)) hs
  have hsB : Summable (fun q => weight q * bad) := hs.mul_right bad
  have hsR := hsU.add hsB
  have hR : ∀ q, weight q * loss q ≤ weight q * uncovered q + weight q * bad := by
    intro q
    simpa only [mul_add] using mul_le_mul_of_nonneg_left (hcover q) (hw q)
  have hsL : Summable (fun q => weight q * loss q) :=
    Summable.of_nonneg_of_le (fun q => mul_nonneg (hw q) (hl q)) hR hsR
  calc
    _ ≤ ∑' q, (weight q * uncovered q + weight q * bad) := hsL.tsum_le_tsum hR hsR
    _ = (∑' q, weight q * uncovered q) + (∑' q, weight q) * bad := by
      rw [hsU.tsum_add hsB, hs.tsum_mul_right]
    _ ≤ _ := by nlinarith [mul_le_mul_of_nonneg_right hm hb]

/-- No permanent first-stage error floor: every inherited law is rechecked
at the CURRENT refinement precision. This is an explicit confidence invoice. -/
theorem growing_scope_error {Ω : Type*} [Fintype Ω]
    (prob risk : Ω → ℝ) (good : Ω → ℕ → Prop)
    [∀ w, DecidablePred (good w)] (n : ℕ) (tail confidence : ℝ)
    (hp : ∀ w, 0 ≤ prob w) (hs : ∑ w, prob w = 1)
    (hc : 0 ≤ confidence)
    (hr : ∀ w, risk w ≤ tail + ∑ j ∈ Finset.range n, firstFailure (good w) j)
    (hf : ∀ j < n, (∑ w, prob w * firstFailure (good w) j) ≤ confidence / (n+1)) :
    (∑ w, prob w * risk w) ≤ tail + confidence := by
  have hsum : (∑ j ∈ Finset.range n, ∑ w, prob w * firstFailure (good w) j) ≤ confidence := by
    calc
      _ ≤ ∑ _j ∈ Finset.range n, confidence / (n+1) := by
        apply Finset.sum_le_sum
        intro j hj
        exact hf j (Finset.mem_range.mp hj)
      _ = (n : ℝ) * (confidence / (n+1)) := by simp
      _ ≤ confidence := by
        have hden : (0 : ℝ) < n+1 := by positivity
        have hfrac : (n : ℝ)/(n+1) ≤ 1 := (div_le_one hden).mpr (by linarith)
        calc
          _ = ((n : ℝ)/(n+1))*confidence := by ring
          _ ≤ 1*confidence := mul_le_mul_of_nonneg_right hfrac hc
          _ = _ := one_mul confidence
  calc
    _ ≤ ∑ w, prob w * (tail + ∑ j ∈ Finset.range n, firstFailure (good w) j) := by
      apply Finset.sum_le_sum
      intro w hw
      exact mul_le_mul_of_nonneg_left (hr w) (hp w)
    _ = tail + ∑ j ∈ Finset.range n, ∑ w, prob w * firstFailure (good w) j := by
      simp_rw [mul_add, Finset.mul_sum, Finset.sum_add_distrib]
      rw [← Finset.sum_mul, hs, one_mul, Finset.sum_comm]
    _ ≤ _ := by linarith

/-- Actual births of independent laws, not the number of tasks, contexts or
parameters. Recombining an old law is not another independent birth. -/
theorem independent_growth_bound (births : ℕ → ℝ) (initial rate : ℝ) (n : ℕ)
    (h : ∀ j < n, births j ≤ rate) :
    initial + (∑ j ∈ Finset.range n, births j) ≤ initial + n*rate := by
  have hh : (∑ j ∈ Finset.range n, births j) ≤ ∑ _j ∈ Finset.range n, rate :=
    Finset.sum_le_sum (fun j hj => h j (Finset.mem_range.mp hj))
  simpa using add_le_add_left hh initial

/-- Every tried candidate pair, precision sample and world execution is
charged. The bounds cover failed branches too. No cheap discovery premise
or uniform spectral gap appears in this multiplication. -/
theorem stage_work_polynomial (work active candidates samples unit D M R L : ℝ)
    (n d w s p : ℕ)
    (hD : 0 ≤ D) (_hM : 0 ≤ M) (hR : 0 ≤ R) (_hL : 0 ≤ L)
    (_ha0 : 0 ≤ active) (hc0 : 0 ≤ candidates) (hs0 : 0 ≤ samples) (hu0 : 0 ≤ unit)
    (ha : active ≤ D*((n : ℝ)+1)^d)
    (hcan : candidates ≤ M*((n : ℝ)+1)^w)
    (hsa : samples ≤ R*((n : ℝ)+1)^(s+1))
    (hu : unit ≤ L*((n : ℝ)+1)^p)
    (hinvoice : work ≤ active*candidates^2*samples*unit) :
    work ≤ D*M^2*R*L*((n : ℝ)+1)^(d+2*w+s+p+1) := by
  calc
    _ ≤ (D*((n : ℝ)+1)^d)*(M*((n : ℝ)+1)^w)^2*
          (R*((n : ℝ)+1)^(s+1))*(L*((n : ℝ)+1)^p) := by
      apply hinvoice.trans
      gcongr
    _ = _ := by ring

/-- All successive confidence refinements are paid, including repeated
checks of old laws and maintenance. Nothing requires a fixed finite rank. -/
theorem full_work_polynomial (work : ℕ → ℝ) (D M R L : ℝ)
    (n d w s p : ℕ) (hD : 0 ≤ D) (_hM : 0 ≤ M) (hR : 0 ≤ R) (hL : 0 ≤ L)
    (hstage : ∀ j < n, work j ≤ D*M^2*R*L*((j : ℝ)+1)^(d+2*w+s+p+1)) :
    CGB.GenerativeAccessCost.paid work n ≤
      D*M^2*R*L*((n : ℝ)+1)^(d+2*w+s+p+2) := by
  have hh := CGB.GenerativeAccessCost.incremental_paid_polynomial work (D*M^2*R*L)
    (d+2*w+s+p+1) n (by positivity) hstage
  convert hh using 1

/-- At arbitrary paid resource times, an unfinished refinement is charged
through the NEXT full invoice. The previous readout must remain usable;
any interference/decoder errors belong in the stated external risk. -/
theorem growing_world_paid_escape (risk cost A D kappa : ℝ) (n P : ℕ)
    (hC : 0 ≤ cost) (hA : 0 < A) (hD : 0 ≤ D) (hk : 0 ≤ kappa) (hP : P ≠ 0)
    (hcost : cost ≤ A*((n : ℝ)+2)^P)
    (hrisk : risk ≤ D*Real.exp (-kappa*n)) :
    risk ≤ D*Real.exp (2*kappa)*
      Real.exp (-kappa*(cost/A)^((P : ℝ)⁻¹)) := by
  have hexp : Real.exp kappa * Real.exp (-kappa*(n+1 : ℕ)) = Real.exp (-kappa*n) := by
    rw [← Real.exp_add]
    congr 1
    push_cast
    ring
  have hr : risk ≤ (D*Real.exp kappa)*Real.exp (-kappa*(n+1 : ℕ)) := by
    simpa only [mul_assoc, hexp] using hrisk
  have hh := CGB.GenerativeAccessCost.resource_envelope risk cost A (D*Real.exp kappa)
    kappa P (n+1) hC hA (by positivity) hk hP
      (by simpa only [Nat.cast_add, Nat.cast_one, add_assoc, one_add_one_eq_two] using hcost) hr
  calc
    _ ≤ (D*Real.exp kappa)*Real.exp kappa *
        Real.exp (-kappa*(cost/A)^((P : ℝ)⁻¹)) := hh
    _ = _ := by
      congr 1
      rw [mul_assoc, ← Real.exp_add]
      congr 2
      ring

/-- A paid real distinguishability rate yields the per-law confidence
invoice. `rate` is external evidence information per trial, not latent TV.
Its concentration premise can be conditional on the actually correct prefix. -/
theorem paid_discrimination (failure prefactor samples rate kappa B : ℝ) (n : ℕ)
    (hB : 0 < B) (hp : 0 < prefactor)
    (hf : failure ≤ prefactor * Real.exp (-samples*rate))
    (hprecision : kappa*n + Real.log (prefactor*((n : ℝ)+1)/B) ≤ samples*rate) :
    failure ≤ B*Real.exp (-kappa*n)/((n : ℝ)+1) := by
  have ht : (0 : ℝ) < n+1 := by positivity
  have hlog : 0 < prefactor*((n : ℝ)+1)/B := by positivity
  calc
    _ ≤ prefactor * Real.exp (-samples*rate) := hf
    _ ≤ prefactor * Real.exp (-kappa*n - Real.log (prefactor*((n : ℝ)+1)/B)) := by
      apply mul_le_mul_of_nonneg_left _ hp.le
      apply Real.exp_le_exp.mpr
      linarith
    _ = _ := by
      rw [Real.exp_sub, Real.exp_log hlog]
      field_simp

/-- A polynomial information floor is enough: linear confidence escalation
times its inverse remains polynomial, rather than presuming a constant gap. -/
theorem precision_from_polynomial_contact (rate samples info confidence : ℝ)
    (n s : ℕ) (hi : 0 < info) (hc : 0 ≤ confidence)
    (hr : info/((n : ℝ)+1)^s ≤ rate)
    (hs : (confidence/info)*((n : ℝ)+1)^(s+1) ≤ samples) :
    confidence*((n : ℝ)+1) ≤ samples*rate := by
  have ht : (0 : ℝ) < (n : ℝ)+1 := by positivity
  have hpow : (0 : ℝ) < ((n : ℝ)+1)^s := by positivity
  have hr0 : 0 ≤ rate := (div_pos hi hpow).le.trans hr
  calc
    _ = ((confidence/info)*((n : ℝ)+1)^(s+1)) *
        (info/((n : ℝ)+1)^s) := by rw [pow_succ]; field_simp
    _ ≤ samples*rate := by
      have hx : 0 ≤ (confidence/info)*((n : ℝ)+1)^(s+1) := by positivity
      exact mul_le_mul hs hr (div_nonneg hi.le hpow.le) (hx.trans hs)

def externalRisk [DecidableEq V] (weight : ℕ → ℝ)
    (truth : ℕ → (n : ℕ) → (Fin n → V) → V) (task : ℕ → Term V)
    (readout : ℕ → V) : ℝ :=
  ∑' q, weight q * (if readout q = eval truth (task q) then 0 else 1)

/-- Polynomial local candidate counts only add logarithmic confidence work.
The exponent n controls reliability; it is not a number of latent dimensions. -/
theorem log_confidence_budget (M B kappa : ℝ) (n w : ℕ)
    (hM : 0 < M) (hB : 0 < B) (hk : 0 ≤ kappa) :
    kappa*n + Real.log (M*((n : ℝ)+1)^w*((n : ℝ)+1)/B) ≤
      (kappa+(w+1 : ℕ)+|Real.log (M/B)|)*((n : ℝ)+1) := by
  have ht : (0 : ℝ) < (n : ℝ)+1 := by positivity
  have heq : M*((n : ℝ)+1)^w*((n : ℝ)+1)/B =
      (M/B)*((n : ℝ)+1)^(w+1) := by rw [pow_succ]; ring
  rw [heq, Real.log_mul (ne_of_gt (div_pos hM hB)) (by positivity), Real.log_pow]
  have hl := Real.log_le_sub_one_of_pos ht
  have habs := le_abs_self (Real.log (M/B))
  have habs0 := abs_nonneg (Real.log (M/B))
  have hmul := mul_le_mul_of_nonneg_left hl (show (0 : ℝ) ≤ (w+1 : ℕ) by positivity)
  push_cast at *
  nlinarith

/-- Combining the real evidence tail with affordable contact precision
derives exponential identification confidence; it is not a learning-rate
assumption. Failure-prefactor includes all wrong local candidate pairs. -/
theorem polynomial_contact_identifies (failure M B kappa rate samples info : ℝ)
    (n w s : ℕ) (hM : 0 < M) (hB : 0 < B) (hk : 0 ≤ kappa) (hi : 0 < info)
    (hr : info/((n : ℝ)+1)^s ≤ rate)
    (hsa : ((kappa+(w+1 : ℕ)+|Real.log (M/B)|)/info)*((n : ℝ)+1)^(s+1) ≤ samples)
    (hfail : failure ≤ (M*((n : ℝ)+1)^w)*Real.exp (-samples*rate)) :
    failure ≤ B*Real.exp (-kappa*n)/((n : ℝ)+1) := by
  have hc : 0 ≤ kappa+(w+1 : ℕ)+|Real.log (M/B)| := by positivity
  have hprec := precision_from_polynomial_contact rate samples info
    (kappa+(w+1 : ℕ)+|Real.log (M/B)|) n s hi hc hr hsa
  exact paid_discrimination failure (M*((n : ℝ)+1)^w) samples rate kappa B n
    hB (by positivity) hfail ((log_confidence_budget M B kappa n w hM hB hk).trans hprec)

/-- Fixed infinite task risk derived from actual rule correctness and actual
decoder fidelity. Exact symbolic sharing never excuses a drifting decoder. -/
theorem decoded_growing_risk [DecidableEq V]
    (weight : ℕ → ℝ) (truth learned : ℕ → (n : ℕ) → (Fin n → V) → V)
    (task : ℕ → Term V) (readout : ℕ → V) (n : ℕ) (decodes : Prop) [Decidable decodes]
    (hw : ∀ q, 0 ≤ weight q) (hs : Summable weight) (hm : ∑' q, weight q ≤ 1)
    (hread : decodes → ∀ q, readout q = eval learned (task q)) :
    externalRisk weight truth task readout ≤
      (∑' q, weight q * (if usesBefore n (task q) then 0 else 1)) +
      (∑ j ∈ Finset.range n, firstFailure (fun i => learned i = truth i) j) +
      (if decodes then 0 else 1) := by
  classical
  let bad := (∑ j ∈ Finset.range n, firstFailure (fun i => learned i = truth i) j) +
      (if decodes then 0 else 1 : ℝ)
  have hnon : 0 ≤ ∑ j ∈ Finset.range n, firstFailure (fun i => learned i = truth i) j :=
    Finset.sum_nonneg (fun j _ => firstFailure_nonnegative _ j)
  have hb : 0 ≤ bad := by dsimp [bad]; split <;> linarith
  have hh := infinite_task_risk weight
    (fun q => if readout q = eval truth (task q) then 0 else 1)
    (fun q => if usesBefore n (task q) then 0 else 1) bad hw hs hm hb
    (fun q => by split <;> norm_num) (fun q => by split <;> norm_num)
    (fun q => by split <;> norm_num) ?_
  · simpa only [externalRisk, bad, add_assoc] using hh
  intro q
  by_cases ht : usesBefore n (task q)
  · by_cases hd : decodes
    · by_cases hl : ∀ j < n, learned j = truth j
      · have he := (hread hd q).trans (shared_semantics truth learned n hl (task q) ht)
        simp only [he, ite_true, ht]
        simpa using hb
      · have hf := failure_has_first (fun j => learned j = truth j) n hl
        simp only [bad, ht, hd, ite_true, add_zero, zero_add]
        split <;> linarith
    · simp only [bad, ht, hd, ite_true, ite_false, zero_add]
      split <;> linarith
  · simp only [ht, ite_false]
    split <;> linarith

open CGB.JointLearningDynamics CGB.JointLearningEscape

abbrev BodyView (X K B P : Type) := X × K × B × P

/-- All learner coordinates participate. Unconsumed hidden world state is
not an input to learned laws or the body readout. It acts via actual evolve. -/
def learnerPart (state : Flow X K B W P0) : BodyView X K B P0 :=
  (state.fast, state.knowledge, state.condition, state.pending)

theorem hidden_world_not_a_law_input (state : Flow X K B W P0) (world : W) :
    learnerPart {state with world := world} = learnerPart state := rfl

/-- The actual original event trace, including unfinished work, is bounded
by the explicitly calculated full invoices, rather than assigning a new
synthetic time variable to the learner. -/
theorem actual_event_invoice
    (dynamics : Transition X K B W P0 View Act Y)
    (initial : Flow X K B W P0) (steps : List Beat) (work : ℕ → ℝ)
    (D M R L : ℝ) (n d w s p : ℕ)
    (hD : 0 ≤ D) (hM : 0 ≤ M) (hR : 0 ≤ R) (hL : 0 ≤ L)
    (hstage : ∀ j < n+1, work j ≤ D*M^2*R*L*((j : ℝ)+1)^(d+2*w+s+p+1))
    (hinvoice : ((events dynamics initial steps).cost : ℝ) - initial.cost ≤
       CGB.GenerativeAccessCost.paid work (n+1)) :
    ((events dynamics initial steps).cost : ℝ) - initial.cost ≤
       D*M^2*R*L*((n : ℝ)+2)^(d+2*w+s+p+2) := by
  have hh := full_work_polynomial work D M R L (n+1) d w s p hD hM hR hL hstage
  exact hinvoice.trans (by
    simpa only [Nat.cast_add, Nat.cast_one, add_assoc, one_add_one_eq_two] using hh)

/-- End-to-end construction on the ORIGINAL body/world event transition.
The number of laws grows with n; tasks remain a FIXED infinite distribution.
Candidate identification, decoder fidelity and actual paid event invoices
are exposed separately. No target risk contraction or fixed spectral gap is
assumed. This is conditional on executable generative semantics and real
distinguishing contacts; it does not assert their existence in the source body. -/
theorem original_evolve_generative_escape
    {Ω V : Type*} [Fintype Ω] [DecidableEq V]
    (dynamics : Transition X K B W P0 View Act Y)
    (initial : Flow X K B W P0) (steps : Ω → List Beat)
    (law : BodyView X K B P0 → ℕ → (n : ℕ) → (Fin n → V) → V)
    (truth : ℕ → (n : ℕ) → (Fin n → V) → V)
    (task : ℕ → Term V) (weight : ℕ → ℝ)
    (readout : BodyView X K B P0 → ℕ → V)
    (prob : Ω → ℝ) (decodes : Ω → Prop) [DecidablePred decodes]
    (n degree : ℕ) (A tail confidence decoder kappa : ℝ)
    (hp : ∀ w, 0 ≤ prob w) (hprob : ∑ w, prob w = 1)
    (hw : ∀ q, 0 ≤ weight q) (hsum : Summable weight) (hm : ∑' q, weight q ≤ 1)
    (hA : 0 < A) (htail : 0 ≤ tail) (hconf : 0 ≤ confidence)
    (hdecoder : 0 ≤ decoder) (hk : 0 < kappa) (hdegree : degree ≠ 0)
    (hread : ∀ w, decodes w → ∀ q,
      readout (learnerPart (events dynamics initial (steps w))) q =
        eval (law (learnerPart (events dynamics initial (steps w)))) (task q))
    (ht : (∑' q, weight q * (if usesBefore n (task q) then 0 else 1)) ≤
       tail*Real.exp (-kappa*n))
    (hf : ∀ j < n, (∑ w, prob w * firstFailure
       (fun i => law (learnerPart (events dynamics initial (steps w))) i = truth i) j) ≤
       confidence*Real.exp (-kappa*n)/((n : ℝ)+1))
    (hd : (∑ w, prob w * (if decodes w then 0 else 1)) ≤ decoder*Real.exp (-kappa*n))
    (hwork : ∀ w, ((events dynamics initial (steps w)).cost : ℝ) - initial.cost ≤
       A*((n : ℝ)+2)^degree) :
    let cost := ∑ w, prob w * (((events dynamics initial (steps w)).cost : ℝ) - initial.cost)
    (∑ w, prob w * externalRisk weight truth task
       (readout (learnerPart (events dynamics initial (steps w))))) ≤
      (tail+confidence+decoder)*Real.exp (2*kappa)*
        Real.exp (-kappa*(cost/A)^((degree : ℝ)⁻¹)) := by
  classical
  let state := fun w => events dynamics initial (steps w)
  let risk := fun w => externalRisk weight truth task (readout (learnerPart (state w)))
  let flag := fun w => (if decodes w then 0 else 1 : ℝ)
  let good := fun w i => law (learnerPart (state w)) i = truth i
  have hr : ∀ w, risk w - flag w ≤ tail*Real.exp (-kappa*n) +
      ∑ j ∈ Finset.range n, firstFailure (good w) j := by
    intro w
    have hh := decoded_growing_risk weight truth (law (learnerPart (state w))) task
      (readout (learnerPart (state w))) n (decodes w) hw hsum hm (hread w)
    dsimp [risk, flag, good]
    linarith
  have hh := growing_scope_error prob (fun w => risk w - flag w) good n
    (tail*Real.exp (-kappa*n)) (confidence*Real.exp (-kappa*n)) hp hprob
    (by positivity) hr hf
  have he : (∑ w, prob w * risk w) ≤ (tail+confidence+decoder)*Real.exp (-kappa*n) := by
    have hex : (∑ w, prob w * (risk w-flag w)) =
        (∑ w, prob w * risk w) - ∑ w, prob w * flag w := by
      simp_rw [mul_sub, Finset.sum_sub_distrib]
    rw [hex] at hh
    change (∑ w, prob w * flag w) ≤ _ at hd
    nlinarith
  have hC : 0 ≤ ∑ w, prob w * (((state w).cost : ℝ) - initial.cost) := by
    apply Finset.sum_nonneg
    intro w hw
    apply mul_nonneg (hp w)
    have hh := events_cost_monotone dynamics initial (steps w)
    exact sub_nonneg.mpr (by exact_mod_cast hh)
  have hCbound : (∑ w, prob w * (((state w).cost : ℝ) - initial.cost)) ≤
      A*((n : ℝ)+2)^degree := by
    calc
      _ ≤ ∑ w, prob w * (A*((n : ℝ)+2)^degree) := by
        exact Finset.sum_le_sum (fun w _ => mul_le_mul_of_nonneg_left (hwork w) (hp w))
      _ = _ := by rw [← Finset.sum_mul, hprob, one_mul]
  exact growing_world_paid_escape _ _ A (tail+confidence+decoder) kappa n degree
    hC hA (by positivity) hk.le hdegree hCbound he

#print axioms shared_semantics
#print axioms evidence_selects_law
#print axioms failure_has_first
#print axioms infinite_task_risk
#print axioms growing_scope_error
#print axioms independent_growth_bound
#print axioms stage_work_polynomial
#print axioms full_work_polynomial
#print axioms growing_world_paid_escape
#print axioms paid_discrimination
#print axioms precision_from_polynomial_contact
#print axioms decoded_growing_risk
#print axioms original_evolve_generative_escape
#print axioms evidence_selects_semantics
#print axioms local_rebindings_count
#print axioms append_preserves_old
#print axioms append_uses_retained
#print axioms append_correct
#print axioms log_confidence_budget
#print axioms polynomial_contact_identifies
#print axioms first_failure_requires_bad_evidence
#print axioms actual_event_invoice
#print axioms wrong_choice_requires_calibration
#print axioms firstFailure_nonnegative
#print axioms hidden_world_not_a_law_input

end CGB.JointLearningGenerativeClosure
