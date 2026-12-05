import reviews.JointLearningDynamics
import Mathlib.Data.Finset.Max

noncomputable section
open scoped BigOperators

namespace CGB.SelectiveInheritance

/-- Unnormalised posterior values of two legal follow-on actions. -/
def valueOfProbe {Y : Type*} [Fintype Y] (a b : Y → ℝ) : ℝ :=
  (∑ y, max (a y) (b y)) - max (∑ y, a y) (∑ y, b y)

theorem probe_nonnegative {Y : Type*} [Fintype Y] (a b : Y → ℝ) :
    0 ≤ valueOfProbe a b := by
  have ha := Finset.sum_le_sum (s := Finset.univ) (fun y _ => le_max_left (a y) (b y))
  have hb := Finset.sum_le_sum (s := Finset.univ) (fun y _ => le_max_right (a y) (b y))
  exact sub_nonneg.mpr (max_le ha hb)

theorem same_best_no_probe {Y : Type*} [Fintype Y] (a b : Y → ℝ)
    (h : ∀ y, b y ≤ a y) : valueOfProbe a b = 0 := by
  unfold valueOfProbe
  rw [max_eq_left (Finset.sum_le_sum (fun y _ => h y))]
  simp_rw [max_eq_left (h _), sub_self]

theorem identical_response_no_probe {Y : Type*} [Fintype Y] (p : Y → ℝ) (a b : ℝ)
    (hp : ∀ y, 0 ≤ p y) :
    valueOfProbe (fun y => p y*a) (fun y => p y*b) = 0 := by
  rcases le_total b a with h | h
  · exact same_best_no_probe _ _ (fun y => mul_le_mul_of_nonneg_left h (hp y))
  · have e := same_best_no_probe (fun y => p y*b) (fun y => p y*a)
        (fun y => mul_le_mul_of_nonneg_left h (hp y))
    simpa [valueOfProbe, max_comm] using e

/-- Under opposite strict decision gaps the probe trades the two crossing
conditional losses for one posterior-dependent decision. -/
theorem binary_probe_crosses (a₀ a₁ b₀ b₁ : ℝ) (h₀ : b₀ < a₀) (h₁ : a₁ < b₁) :
    a₀ + b₁ - max (a₀+a₁) (b₀+b₁) = min (b₁-a₁) (a₀-b₀) ∧
    0 < min (b₁-a₁) (a₀-b₀) := by
  constructor
  · by_cases h : a₀+a₁ ≤ b₀+b₁
    · rw [max_eq_right h, min_eq_right (by linarith)]
      ring
    · rw [max_eq_left (by linarith), min_eq_left (by linarith)]
      ring
  · exact lt_min (sub_pos.mpr h₁) (sub_pos.mpr h₀)

/-- Likelihood comparison uses only the selected real receipt, once. Missing
receipts do not grant support to either explanation. -/
def settle (odds : ℝ) (receipt : Option (ℝ × ℝ)) : ℝ :=
  match receipt with
  | none => odds
  | some (shared, localScore) => odds + (shared - localScore)

theorem contrary_receipt_reopens (odds s l : ℝ) (h : odds < l-s) :
    settle odds (some (s,l)) < 0 := by
  unfold settle
  linarith

/-- Adaptive choices on the same visible history cannot separate identical
contact laws. This includes repeated contacts and a policy that stops early. -/
def pathMass {A Y : Type*} (policy : List Y → Option A) (law : List Y → A → Y → ℝ)
    (history : List Y) : List Y → ℝ
  | [] => 1
  | y :: rest =>
    match policy history with
    | none => 0
    | some a => law history a y * pathMass policy law (history ++ [y]) rest

theorem identical_adaptive_transcripts {A Y : Type*} (policy : List Y → Option A)
    (p q : List Y → A → Y → ℝ) (h : ∀ history a y, p history a y = q history a y)
    (history trace : List Y) : pathMass policy p history trace = pathMass policy q history trace := by
  induction trace generalizing history with
  | nil => rfl
  | cons y rest ih => simp [pathMass, h, ih]

/-- Costed finite-horizon decision problem. `stop` includes the declared
failure loss when the chosen external function has not been attained. -/
structure Decision (S A Y : Type*) where
  stop : S → ℝ
  prob : S → A → Y → ℝ
  prob_nonneg : ∀ s a y, 0 ≤ prob s a y
  receive : S → A → Y → S
  price : S → A → Y → ℝ

variable {S A Y : Type*} [Fintype A] [Fintype Y]

private def offer (d : Decision S A Y) (v : S → ℝ) (s : S) : Option A → ℝ
  | none => d.stop s
  | some a => ∑ y, d.prob s a y * (d.price s a y + v (d.receive s a y))

private def menu (f : Option A → ℝ) : Finset ℝ := Finset.univ.image f

private theorem menu_nonempty (f : Option A → ℝ) : (menu f).Nonempty :=
  ⟨f none, Finset.mem_image.mpr ⟨none, Finset.mem_univ _, rfl⟩⟩

private def minimum (f : Option A → ℝ) : ℝ := (menu f).min' (menu_nonempty f)

private theorem minimum_le (f : Option A → ℝ) (a : Option A) : minimum f ≤ f a :=
  Finset.min'_le _ _ (Finset.mem_image.mpr ⟨a, Finset.mem_univ _, rfl⟩)

private theorem minimum_attained (f : Option A → ℝ) : ∃ a, f a = minimum f := by
  have h := Finset.min'_mem (menu f) (menu_nonempty f)
  obtain ⟨a, _, ha⟩ := Finset.mem_image.mp h
  exact ⟨a, ha⟩

def optimalCost (d : Decision S A Y) : ℕ → S → ℝ
  | 0 => d.stop
  | n+1 => fun s => minimum (offer d (optimalCost d n) s)

def policyCost (d : Decision S A Y) (policy : ℕ → S → Option A) : ℕ → S → ℝ
  | 0 => d.stop
  | n+1 => fun s => offer d (policyCost d policy n) s (policy n s)

omit [Fintype A] in
private theorem offer_mono (d : Decision S A Y) (v w : S → ℝ) (h : ∀ s, v s ≤ w s)
    (s : S) (a : Option A) : offer d v s a ≤ offer d w s a := by
  cases a with
  | none => exact le_rfl
  | some a =>
    exact Finset.sum_le_sum fun y _ => mul_le_mul_of_nonneg_left
      (add_le_add_right (h _) _) (d.prob_nonneg s a y)

theorem optimal_lower_bound (d : Decision S A Y) (policy : ℕ → S → Option A) (n : ℕ) (s : S) :
    optimalCost d n s ≤ policyCost d policy n s := by
  induction n generalizing s with
  | zero => exact le_rfl
  | succ n ih => exact (minimum_le _ (policy n s)).trans (offer_mono d _ _ ih _ _)

private def optimalPolicy (d : Decision S A Y) (n : ℕ) (s : S) : Option A :=
  Classical.choose (minimum_attained (offer d (optimalCost d n) s))

theorem optimal_attained (d : Decision S A Y) :
    ∃ policy, ∀ n s, policyCost d policy n s = optimalCost d n s := by
  refine ⟨optimalPolicy d, ?_⟩
  intro n
  induction n with
  | zero => intro s; rfl
  | succ n ih =>
    intro s
    simp only [optimalCost, policyCost]
    rw [show policyCost d (optimalPolicy d) n = optimalCost d n from funext ih]
    exact Classical.choose_spec (minimum_attained (offer d (optimalCost d n) s))

open JointLearningDynamics in
/-- An outcome-indexed endpoint can only use the body/world transitions. The
price records their actual increment, including a receive without a reply. -/
def contactEndpoint {Act Obs : Type} (d : Transition X K B W P V Act Obs) (s : Flow X K B W P) : Flow X K B W P :=
  evolve d (evolve d (evolve d s .issue) .arrive) .receive

open JointLearningDynamics in
theorem no_read_before_contact_endpoint {Act Obs : Type} (d : Transition X K B W P V Act Obs) (s : Flow X K B W P) :
    (evolve d (evolve d s .issue) .arrive).received = s.received :=
  issue_arrival_no_observation d s

/-- Compare on the same m bindings: cancelling read/execute costs leaves the
actual condition for shared checking to pay for its extra work. -/
theorem shared_check_pays (m access execute maintenance exceptions : ℕ)
    (h : access + maintenance + exceptions ≤ m*access) :
    m*execute + access + maintenance + exceptions ≤ m*execute + m*access := by omega

/-- A received value belongs to a version of its source, not to every
application of the same parent relationship. -/
def scopedCall {Scope Param Query Value : Type*} [DecidableEq Scope]
    (read : Scope × Param) (scope : Scope) (q : Query) (apply : Param → Query → Value) : Option Value :=
  if read.1 = scope then some (apply read.2 q) else none

theorem one_receipt_many_calls {Scope Param Query Value : Type*} [DecidableEq Scope]
    (scope : Scope) (truth learned : Param) (apply : Param → Query → Value)
    (observed : learned = truth) (queries : List Query) :
    queries.map (fun q => scopedCall (scope, learned) scope q apply) =
      queries.map (fun q => some (apply truth q)) := by
  simp [scopedCall, observed]

theorem scope_change_reopens {Scope Param Query Value : Type*} [DecidableEq Scope]
    (old new : Scope) (learned : Param) (q : Query) (apply : Param → Query → Value)
    (changed : old ≠ new) : scopedCall (old, learned) new q apply = none := by
  simp [scopedCall, changed]

def continueAddress (old shift : ℤ) (localAddress : Option ℤ) : ℤ :=
  localAddress.getD (old + shift)

/-- An actual anchor provides the shift for every member obeying the same law. -/
theorem use_received_shift (oldAnchor newAnchor shift oldTarget newTarget : ℤ)
    (ha : newAnchor = oldAnchor + shift) (ht : newTarget = oldTarget + shift) :
    continueAddress oldTarget (newAnchor-oldAnchor) none = newTarget := by
  simp [continueAddress]
  omega

/-- Repairing one binding keeps the shared condition for other bindings. -/
theorem local_address_exception {Q : Type*} [DecidableEq Q] (old : Q → ℤ)
    (shift : ℤ) (bad next : Q) (correct : ℤ) (other : next ≠ bad) :
    continueAddress (old next) shift (if next = bad then some correct else none) = old next + shift := by
  simp [continueAddress, other]

/-- The common anchor and successful repair appear on both bills. Each
exception still adds one failed translated access to the shared policy. -/
theorem translated_access_saves_iff (common directRead translatedRead : ℝ) (hits exceptions : ℕ) :
    common + (hits+exceptions : ℕ)*translatedRead < common + hits*directRead ↔
      (hits+exceptions : ℕ)*translatedRead < hits*directRead := by
  constructor <;> intro h <;> linarith

/-- A versioned common response is an optional correction to the original
support. A local veto applies only to the exact correction the child tested. -/
def correctedRead {V E K P : Type*} [DecidableEq V] [DecidableEq E] [DecidableEq K]
    (base : P) (version : V) (shared : V × E × P) (child : K)
    (veto : K → Option (V × E)) : P :=
  if version = shared.1 ∧ veto child ≠ some (shared.1, shared.2.1)
    then shared.2.2 else base

theorem correction_veto_is_local {V E K P : Type*} [DecidableEq V] [DecidableEq E]
    [DecidableEq K] (base value : P) (v : V) (e : E) (child sibling : K)
    (different : sibling ≠ child) (veto : K → Option (V × E)) :
    correctedRead base v (v, e, value) child (Function.update veto child (some (v, e))) = base ∧
    correctedRead base v (v, e, value) sibling (Function.update veto child (some (v, e))) =
      correctedRead base v (v, e, value) sibling veto := by
  simp [correctedRead, different]

theorem correction_expires_after_revision {V E K P : Type*} [DecidableEq V] [DecidableEq E]
    [DecidableEq K] (base value : P) (old current : V) (e : E) (child : K)
    (changed : current ≠ old) (veto : K → Option (V × E)) :
    correctedRead base current (old, e, value) child veto = base := by
  simp [correctedRead, changed]

/-- Compare the same completed external tasks. `direct` includes the original
direct option. `remaining` includes each task's residual work and local fixes.
No receipt gets credit for reducing a cost unless it changes that bill. -/
theorem corrected_family_saves_iff {K : Type*} (tasks : Finset K)
    (direct remaining : K → ℝ) (contact validation maintenance : ℝ) :
    contact + validation + maintenance + ∑ k ∈ tasks, remaining k < ∑ k ∈ tasks, direct k ↔
      contact + validation + maintenance < ∑ k ∈ tasks, (direct k - remaining k) := by
  rw [Finset.sum_sub_distrib]
  constructor <;> intro h <;> linarith

/-- One reply can change several separately executable later decisions.
The `a k y` and `b k y` are joint outcome-weighted values for the same reply
law. An unread reply here is uninformative, with common receipt rate `r`.
`cost` accounts for issue and consumption on both success and failure.
Use the same units for action value and cost. -/
theorem shared_probe_pays_iff {K R : Type*} [Fintype R] (tasks : Finset K)
    (a b : K → R → ℝ) (r cost : ℝ) :
    (∑ k ∈ tasks, max (∑ y, a k y) (∑ y, b k y)) <
      ((1-r) * (∑ k ∈ tasks, max (∑ y, a k y) (∑ y, b k y)) +
        r * (∑ k ∈ tasks, ∑ y, max (a k y) (b k y))) - cost ↔
    cost < r * ∑ k ∈ tasks, valueOfProbe (a k) (b k) := by
  simp only [valueOfProbe, Finset.sum_sub_distrib]
  constructor <;> intro h <;> linarith

theorem shared_probe_ignores_same_decisions {K R : Type*} [Fintype R]
    (tasks relevant : Finset K) (a b : K → R → ℝ) (hs : relevant ⊆ tasks)
    (same : ∀ k ∈ tasks, k ∉ relevant → ∀ y, b k y ≤ a k y) :
    (∑ k ∈ tasks, valueOfProbe (a k) (b k)) = ∑ k ∈ relevant, valueOfProbe (a k) (b k) := by
  symm
  apply Finset.sum_subset hs
  intro k hk hnot
  exact same_best_no_probe _ _ (same k hk hnot)

/-- Choose the shared probe with a lower bound after deducting the per-task
forecast error; a read-rate estimated on a different kind of contact cannot
supply `hread`. This is in the same units as the external work being saved. -/
theorem shared_probe_pays_with_forecast_error {K R : Type*} [Fintype R]
    (tasks : Finset K) (a b : K → R → ℝ) (forecast error : K → ℝ)
    (readFloor readRate cost : ℝ) (hnonneg : 0 ≤ readFloor) (hread : readFloor ≤ readRate)
    (hcal : ∀ k ∈ tasks, forecast k - error k ≤ valueOfProbe (a k) (b k))
    (hpay : cost < readFloor * ∑ k ∈ tasks, (forecast k - error k)) :
    cost < readRate * ∑ k ∈ tasks, valueOfProbe (a k) (b k) := by
  have hv : 0 ≤ ∑ k ∈ tasks, valueOfProbe (a k) (b k) :=
    Finset.sum_nonneg fun k _ => probe_nonnegative (a k) (b k)
  have h := mul_le_mul_of_nonneg_left (Finset.sum_le_sum hcal) hnonneg
  exact hpay.trans_le (h.trans (mul_le_mul_of_nonneg_right hread hv))

/-- Settlement can narrow the issued family. Positive evidence gathered for
another context cannot silently add that context to the usable correction. -/
theorem validated_read_uses_issued_scope {K P : Type*} [DecidableEq K]
    (issued : Finset K) (validated : K → Prop) [DecidablePred validated]
    (base correction : P) (k : K) (hne : base ≠ correction) :
    (if k ∈ issued.filter validated then correction else base) = correction ↔
      k ∈ issued ∧ validated k := by
  rw [← Finset.mem_filter]
  by_cases hk : k ∈ issued.filter validated <;> simp [hk, hne]

#print axioms correction_veto_is_local
#print axioms correction_expires_after_revision
#print axioms corrected_family_saves_iff
#print axioms shared_probe_pays_iff
#print axioms shared_probe_ignores_same_decisions
#print axioms shared_probe_pays_with_forecast_error
#print axioms validated_read_uses_issued_scope

end CGB.SelectiveInheritance
