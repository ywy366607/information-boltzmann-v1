import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-! Each index names an accepted contact branch from the current body/world
state. The four factors are conditional on the actual preceding legs. The
state successor includes listening, learning and intervening episode activity.
Acceptance can require a relevant reply and a next action using its evidence. -/

namespace CGB.MengLiDialogueReachability

structure Flow (S I : Type*) where
  accepted : ℕ → S → Finset I
  next : ℕ → S → I → S
  words : ℕ → S → I → ℝ
  route : ℕ → S → I → ℝ
  world : ℕ → S → I → ℝ
  listen : ℕ → S → I → ℝ

variable {S I : Type*}

def weight (f : Flow S I) (t : ℕ) (s : S) (i : I) : ℝ :=
  f.words t s i * f.route t s i * f.world t s i * f.listen t s i

def success (f : Flow S I) (t : ℕ) (s : S) : ℕ → ℝ
  | 0 => 1
  | n+1 => ∑ i ∈ f.accepted t s, weight f t s i * success f (t+1) (f.next t s i) n

def product (lower : ℕ → ℝ) (t : ℕ) : ℕ → ℝ
  | 0 => 1
  | n+1 => lower t * product lower (t+1) n

def ValidWeights (f : Flow S I) : Prop :=
  ∀ t s, (∀ i ∈ f.accepted t s, 0 ≤ weight f t s i) ∧
    (∑ i ∈ f.accepted t s, weight f t s i) ≤ 1

inductive Reaches (f : Flow S I) : ℕ → S → ℕ → Prop
  | zero (t s) : Reaches f t s 0
  | turn {t s i n} :
      i ∈ f.accepted t s → 0 < weight f t s i →
      Reaches f (t+1) (f.next t s i) n → Reaches f t s (n+1)

theorem success_bounds (f : Flow S I) (valid : ValidWeights f) (n t : ℕ) (s : S) :
    0 ≤ success f t s n ∧ success f t s n ≤ 1 := by
  induction n generalizing t s with
  | zero => simp [success]
  | succ n ih =>
    constructor
    · exact Finset.sum_nonneg (fun i hi =>
        mul_nonneg ((valid t s).1 i hi) (ih (t+1) (f.next t s i)).1)
    · calc
        success f t s (n+1) ≤ ∑ i ∈ f.accepted t s, weight f t s i :=
          Finset.sum_le_sum (fun i hi => by
            simpa only [mul_one] using
              mul_le_mul_of_nonneg_left (ih (t+1) (f.next t s i)).2 ((valid t s).1 i hi))
        _ ≤ 1 := (valid t s).2

/-- From every reachable live condition, obtain accepted probability mass
that returns to a live condition. All other mass can be ignored for the lower
bound. This does not need independence or a stationary partner. -/
theorem live_mass_lower (f : Flow S I) (valid : ValidWeights f) (live : ℕ → S → Prop)
    (lower : ℕ → ℝ) (hn : ∀ t, 0 ≤ lower t)
    (keep : ℕ → S → Finset I)
    (hkeep : ∀ t s, live t s → keep t s ⊆ f.accepted t s)
    (hcarry : ∀ t s, live t s → ∀ i ∈ keep t s, live (t+1) (f.next t s i))
    (hfloor : ∀ t s, live t s → lower t ≤ ∑ i ∈ keep t s, weight f t s i)
    (n t : ℕ) (s : S) (hs : live t s) :
    product lower t n ≤ success f t s n := by
  have nonnegative (k u : ℕ) : 0 ≤ product lower u k := by
    induction k generalizing u with
    | zero => simp [product]
    | succ k ih => exact mul_nonneg (hn u) (ih (u+1))
  induction n generalizing t s with
  | zero => rfl
  | succ n ih =>
    let k := product lower (t+1) n
    calc
      product lower t (n+1) = lower t * k := rfl
      _ ≤ (∑ i ∈ keep t s, weight f t s i) * k :=
        mul_le_mul_of_nonneg_right (hfloor t s hs) (nonnegative n (t+1))
      _ = ∑ i ∈ keep t s, weight f t s i * k := Finset.sum_mul ..
      _ ≤ ∑ i ∈ keep t s, weight f t s i * success f (t+1) (f.next t s i) n :=
        Finset.sum_le_sum (fun i hi => mul_le_mul_of_nonneg_left
          (ih (t+1) (f.next t s i) (hcarry t s hs i hi))
          ((valid t s).1 i (hkeep t s hs hi)))
      _ ≤ success f t s (n+1) :=
        Finset.sum_le_sum_of_subset_of_nonneg (hkeep t s hs) (fun i hi _ =>
          mul_nonneg ((valid t s).1 i hi) (success_bounds f valid n (t+1) (f.next t s i)).1)

/-- Positive probability means there is a concrete chain of accepted,
positive-weight exchanges, rather than just an accepted isolated utterance. -/
theorem reach_of_positive (f : Flow S I) (n t : ℕ) (s : S) (h : 0 < success f t s n)
    (valid : ValidWeights f) : Reaches f t s n := by
  classical
  induction n generalizing t s with
  | zero => exact .zero _ _
  | succ n ih =>
    change 0 < ∑ i ∈ f.accepted t s, weight f t s i * success f (t+1) (f.next t s i) n at h
    by_contra noPath
    have hle : ∑ i ∈ f.accepted t s, weight f t s i * success f (t+1) (f.next t s i) n ≤ 0 := by
      apply Finset.sum_nonpos
      intro i hi
      apply le_of_not_gt
      intro hpos
      have hw : 0 < weight f t s i :=
        pos_of_mul_pos_left hpos (success_bounds f valid n _ _).1
      have hy : 0 < success f (t+1) (f.next t s i) n :=
        pos_of_mul_pos_right hpos ((valid t s).1 i hi)
      exact noPath (.turn hi hw (ih _ _ hy))
    exact (not_lt_of_ge hle) h

/-- Teacher-forced next-byte NLL controls the probability of the complete
reference under that same prefix law. It excludes draft choice and handover. -/
noncomputable def nll (probabilities : List ℝ) : ℝ := -(probabilities.map Real.log).sum

theorem word_probability (ps : List ℝ) (h : ∀ p ∈ ps, 0 < p) :
    Real.exp (-nll ps) = ps.prod := by
  induction ps with
  | nil => simp [nll]
  | cons p tail ih =>
    simp only [nll, List.map_cons, List.sum_cons, neg_neg, Real.exp_add, List.prod_cons] at *
    rw [Real.exp_log (h p (by simp)), ih (fun a ha => h a (List.mem_cons_of_mem p ha))]

/-- The SFT syllables or bytes are one factor. The live address/selection,
the actual partner and usable listening have separate lower bounds. -/
theorem contact_floor (f : Flow S I) (t : ℕ) (s : S) (i : I)
    (ps : List ℝ) (epsilon a w h : ℝ) (hp : ∀ p ∈ ps, 0 < p)
    (text : f.words t s i = ps.prod) (loss : nll ps ≤ epsilon)
    (ha : 0 ≤ a) (hw : 0 ≤ w) (hh : 0 ≤ h)
    (route : a ≤ f.route t s i) (world : w ≤ f.world t s i)
    (listen : h ≤ f.listen t s i) :
    Real.exp (-epsilon) * a * w * h ≤ weight f t s i := by
  have hb : Real.exp (-epsilon) ≤ f.words t s i := by
    rw [text, ← word_probability ps hp]
    exact Real.exp_le_exp.mpr (neg_le_neg loss)
  unfold weight
  exact mul_le_mul (mul_le_mul (mul_le_mul hb route ha (le_trans (Real.exp_pos _).le hb))
      world hw (mul_nonneg (le_trans (Real.exp_pos _).le hb) (le_trans ha route)))
    listen hh
    (mul_nonneg (mul_nonneg (le_trans (Real.exp_pos _).le hb) (le_trans ha route)) (le_trans hw world))

/-- A low average SFT loss controls a live prefix only with mass coverage.
Outside the supervised support the denominator in this bound disappears. -/
theorem prefix_loss_bound [DecidableEq I] (panel : Finset I) (mass loss : I → ℝ)
    (i : I) (hi : i ∈ panel) (rho total : ℝ) (hrho : 0 < rho)
    (cover : rho ≤ mass i) (nonneg : ∀ j ∈ panel, 0 ≤ mass j * loss j)
    (loss_nonneg : 0 ≤ loss i) (budget : ∑ j ∈ panel, mass j * loss j ≤ total) :
    loss i ≤ total / rho := by
  apply (le_div_iff₀ hrho).mpr
  calc
    loss i * rho ≤ loss i * mass i := mul_le_mul_of_nonneg_left cover loss_nonneg
    _ = mass i * loss i := mul_comm ..
    _ ≤ ∑ j ∈ panel, mass j * loss j := Finset.single_le_sum nonneg hi
    _ ≤ total := budget

/-- Even a perfect language policy cannot close a blocked partner edge. -/
theorem partner_block (f : Flow S I) (t : ℕ) (s : S)
    (blocked : ∀ i ∈ f.accepted t s, f.world t s i = 0) :
    success f t s 1 = 0 := by
  simp only [success]
  apply Finset.sum_eq_zero
  intro i hi
  simp [weight, blocked i hi]

/-- If two histories alias at action time and surviving responses are
disjoint, assigning more than one half to both is impossible. -/
theorem alias_limit [DecidableEq I] (p : I → ℝ) (a b : Finset I)
    (disjoint : Disjoint a b) (budget : ∑ i ∈ a ∪ b, p i ≤ 1) :
    (∑ i ∈ a, p i) ≤ 1/2 ∨ (∑ i ∈ b, p i) ≤ 1/2 := by
  rw [Finset.sum_union disjoint] at budget
  by_contra h
  push Not at h
  linarith

/-- A trainable decrease condition, on the actual revised policy and the
relevant live-prefix loss, suffices to enter a target loss level. -/
theorem enters_loss_budget (loss : ℕ → ℝ) (target gain : ℝ) (n : ℕ)
    (decrease : ∀ t < n, target < loss t → loss (t+1) ≤ loss t - gain)
    (enough : loss 0 - (n : ℝ)*gain ≤ target) :
    ∃ t ≤ n, loss t ≤ target := by
  by_contra missing
  push Not at missing
  have bound (k : ℕ) (hk : k ≤ n) : loss k ≤ loss 0 - (k : ℝ)*gain := by
    induction k with
    | zero => simp
    | succ k ih =>
      have lt : k < n := Nat.lt_of_succ_le hk
      have hstep := decrease k lt (missing k lt.le)
      have hprev := ih lt.le
      push_cast
      linarith
  exact (not_lt_of_ge ((bound n le_rfl).trans enough)) (missing n le_rfl)



/-- For a requested per-turn floor tau and a certified joint lower bound beta
on the other legs, this is a sufficient total byte-NLL budget. -/
theorem sufficient_text_budget (tau beta eps : ℝ) (ht : 0 < tau) (hb : 0 < beta)
    (h : eps ≤ Real.log beta - Real.log tau) :
    tau ≤ Real.exp (-eps) * beta := by
  have logbound : Real.log (tau / beta) ≤ -eps := by
    rw [Real.log_div ht.ne' hb.ne']
    linarith
  have bound := Real.exp_le_exp.mpr logbound
  rw [Real.exp_log (div_pos ht hb)] at bound
  exact (div_le_iff₀ hb).mp bound

/-- A complete SFT-to-action certificate. Prefix loss and each external leg
are checked on the reachable states of the actual policy, after updating, so
this statement also works with online learning and world adaptation. -/
theorem reaches_by_sft (f : Flow S I) (live : ℕ → S → Prop)
    (eps a w h : ℕ → ℝ)
    (ha : ∀ t, 0 < a t) (hw : ∀ t, 0 < w t) (hh : ∀ t, 0 < h t)
    (witness : ∀ t s, live t s → ∃ i ∈ f.accepted t s, ∃ ps : List ℝ,
      (∀ p ∈ ps, 0 < p) ∧ f.words t s i = ps.prod ∧ nll ps ≤ eps t ∧
      a t ≤ f.route t s i ∧ w t ≤ f.world t s i ∧ h t ≤ f.listen t s i ∧
      live (t+1) (f.next t s i))
    (n t : ℕ) (s : S) (hs : live t s) : Reaches f t s n := by
  induction n generalizing t s with
  | zero => exact .zero _ _
  | succ n ih =>
    obtain ⟨i, hi, ps, hp, htext, hloss, hr, hworld, hlisten, hnext⟩ := witness t s hs
    have floor := contact_floor f t s i ps (eps t) (a t) (w t) (h t)
      hp htext hloss (ha t).le (hw t).le (hh t).le hr hworld hlisten
    have hpos : 0 < Real.exp (-eps t) * a t * w t * h t :=
      mul_pos (mul_pos (mul_pos (Real.exp_pos _) (ha t)) (hw t)) (hh t)
    exact .turn hi (hpos.trans_le floor) (ih _ _ hnext)

/-- Finite factual replay witness. Validated references carry the exact heard
event and origin action. No likelihood or language semantics are assigned
to these archived records. -/
structure ObservedContact where
  sentAction : ℕ
  sentBytes : ℕ
  response : ℕ
  replyTo : ℕ
  responseBytes : ℕ
  heardBytes : ℕ
  heardAt : ℕ
  fullQuotes : List (ℕ × ℕ × ℕ)

def heard (c : ObservedContact) : Prop :=
  0 < c.sentBytes ∧ c.sentBytes ≤ 128 ∧ c.sentAction = c.replyTo ∧
    0 < c.responseBytes ∧ c.responseBytes = c.heardBytes

def cites (a b : ObservedContact) : Prop :=
  a.sentAction < b.sentAction ∧ a.heardAt < b.heardAt ∧
    (a.sentAction, a.response, a.heardBytes) ∈ b.fullQuotes

inductive RecordedChain : List ObservedContact → Prop
  | last {a} : heard a → RecordedChain [a]
  | more {a b rest} : heard a → cites a b → RecordedChain (b :: rest) →
      RecordedChain (a :: b :: rest)

/- From the mother event ledger carried by cycle 15723, source version SHA
a94cf5a3f2c0b5fc0314464e94fa984724f5e9cf67162d750483fc8e8807d6b8.
The first is an unsolicited maternal reply after public speaking. The next
two are directed at Mother and quote the previous first-exposure reply. -/
def archivedMotherChain : List ObservedContact :=
  [⟨1004, 15, 2167, 1004, 270, 270, 3825, []⟩,
   ⟨1026, 38, 2183, 1026, 319, 319, 3846, [(950, 2117, 331), (1004, 2167, 270)]⟩,
   ⟨1097, 15, 2374, 1097, 751, 751, 4295, [(649, 1079, 1025), (1026, 2183, 319)]⟩]

theorem archived_mother_chain : RecordedChain archivedMotherChain := by
  exact .more (by unfold heard; decide) (by unfold cites; decide)
    (.more (by unfold heard; decide) (by unfold cites; decide) (.last (by unfold heard; decide)))

#print axioms sufficient_text_budget
#print axioms reaches_by_sft
#print axioms archived_mother_chain

#print axioms success_bounds
#print axioms live_mass_lower
#print axioms reach_of_positive
#print axioms word_probability
#print axioms contact_floor
#print axioms prefix_loss_bound
#print axioms partner_block
#print axioms alias_limit
#print axioms enters_loss_budget

end CGB.MengLiDialogueReachability
