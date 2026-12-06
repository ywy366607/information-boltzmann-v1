import CGBAxioms.GenerativeCausalDomain.V6_FiniteClosureEdit

/-! Finite discovery from factual evidence in a specified structural model.
A candidate generator supplies possible edits, not the selected address.
The selector is exact on the finite list; this is not unrestricted discovery. -/
namespace CGB.GenerativeCausalDomain.V9.EvidenceEdit
open V6

abbrev Action := Option Edit

inductive Decision where
  | defer
  | choose (action : Action)
  deriving Repr, DecidableEq

def best {α : Type} (score : α → Nat) : α → List α → α
  | a, [] => a
  | a, b :: bs => best score (if score a < score b then b else a) bs

theorem best_dominates {α : Type} (score : α → Nat) (a : α) (xs : List α) :
    score a ≤ score (best score a xs) ∧
    ∀ b ∈ xs, score b ≤ score (best score a xs) := by
  induction xs generalizing a with
  | nil => simp [best]
  | cons b bs ih =>
    let c := if score a < score b then b else a
    have ac : score a ≤ score c := by
      dsimp [c]
      split <;> omega
    have bc : score b ≤ score c := by
      dsimp [c]
      split <;> omega
    have h := ih c
    change score a ≤ score (best score c bs) ∧
      ∀ d ∈ b :: bs, score d ≤ score (best score c bs)
    refine ⟨Nat.le_trans ac h.1, ?_⟩
    intro d hd
    rcases List.mem_cons.mp hd with hd | hd
    · exact hd ▸ Nat.le_trans bc h.1
    · exact h.2 d hd

theorem best_mem {α : Type} (score : α → Nat) (a : α) (xs : List α) :
    best score a xs ∈ a :: xs := by
  induction xs generalizing a with
  | nil => simp [best]
  | cons b bs ih =>
    simp only [best]
    split
    · exact List.mem_cons_of_mem _ (ih b)
    · rcases List.mem_cons.mp (ih a) with h | h
      · exact List.mem_cons.mpr (Or.inl h)
      · exact List.mem_cons_of_mem _ (List.mem_cons_of_mem _ h)

/-- Reuse exactly the factual seed after conditioning; filter only by factual
observations, never by an edited outcome. List repetitions can encode weights. -/
def posterior {Ω O : Type} [DecidableEq O] (prior : List Ω)
    (factual : Ω → O) (seen : O) : List Ω :=
  prior.filter (fun s => factual s == seen)

def numerator {Ω : Type} (support : List Ω) (payoff : Action → Ω → Nat)
    (a : Action) : Nat :=
  (support.map (payoff a)).sum

def select {Ω : Type} (support : List Ω) (payoff : Action → Ω → Nat)
    (edits : List Edit) : Decision :=
  if support.isEmpty then .defer
  else .choose (best (numerator support payoff) none (edits.map some))

@[simp] theorem zero_mass_defers {Ω : Type} (payoff : Action → Ω → Nat)
    (edits : List Edit) : select [] payoff edits = .defer := rfl

/-- The positive conditional denominator is identical for each action.
This theorem certifies exhaustive numerator maximization, including keep. -/
theorem select_spec {Ω : Type} (support : List Ω) (payoff : Action → Ω → Nat)
    (edits : List Edit) (h : support ≠ []) :
    ∃ a, select support payoff edits = .choose a ∧
      a ∈ none :: edits.map some ∧
      ∀ b ∈ none :: edits.map some, numerator support payoff b ≤ numerator support payoff a := by
  cases support with
  | nil => contradiction
  | cons s ss =>
    let score := numerator (s :: ss) payoff
    let a := best score none (edits.map some)
    have max := best_dominates score none (edits.map some)
    refine ⟨a, rfl, best_mem score none (edits.map some), ?_⟩
    intro b hb
    rcases List.mem_cons.mp hb with hb | hb
    · exact hb ▸ max.1
    · exact max.2 b hb

/-- Scores measured in payoff units, with no arbitrary convention on
null evidence: the executable policy defers on that input instead. -/
def conditionalMean {Ω : Type} (support : List Ω) (payoff : Action → Ω → Nat)
    (a : Action) : Option ℚ :=
  if support.isEmpty then none
  else some ((numerator support payoff a : ℚ) / (support.length : ℚ))

theorem select_conditional_optimal {Ω : Type} (support : List Ω) (payoff : Action → Ω → Nat)
    (edits : List Edit) (h : support ≠ []) :
    ∃ a q, select support payoff edits = .choose a ∧
      conditionalMean support payoff a = some q ∧
      ∀ b ∈ none :: edits.map some, ∃ p, conditionalMean support payoff b = some p ∧ p ≤ q := by
  cases support with
  | nil => contradiction
  | cons s ss =>
    obtain ⟨a, ha, _, hmax⟩ := select_spec (s :: ss) payoff edits (by simp)
    refine ⟨a, (numerator (s :: ss) payoff a : ℚ) / ((s :: ss).length : ℚ), ha,
      rfl, ?_⟩
    intro b hb
    refine ⟨(numerator (s :: ss) payoff b : ℚ) / ((s :: ss).length : ℚ), rfl, ?_⟩
    exact div_le_div_of_nonneg_right (by exact_mod_cast hmax b hb) (by positivity)

def execute (c : Cache) : Action → Option Cache × Cost
  | none => (some c, {})
  | some (p,v) => rewritePaid v c p

theorem execute_correct (t : Tree) (a : Action) :
    (execute (compilePaid t).1 a).1.map closeCached =
      match a with
      | none => some (closeFresh t)
      | some (p,v) => (t.rewriteLeaf v p).map closeFresh := by
  cases a with
  | none => simp [execute, closeCached, closeFresh]
  | some edit =>
    rcases edit with ⟨p,v⟩
    exact rewritePaid_closure t p v

/-- Enumerate all leaf addresses without asking a caller to choose one. -/
def leafPaths : Tree → List Path
  | .leaf _ => [[]]
  | .fork l r => (leafPaths l).map (Dir.left :: ·) ++ (leafPaths r).map (Dir.right :: ·)

theorem leafPaths_complete (t : Tree) (p : Path) (v : Nat) :
    p ∈ leafPaths t ↔ (t.rewriteLeaf v p).isSome = true := by
  induction t generalizing p with
  | leaf =>
    cases p <;> simp [leafPaths, Tree.rewriteLeaf]
  | fork l r ihl ihr =>
    cases p with
    | nil => simp [leafPaths, Tree.rewriteLeaf]
    | cons d p =>
      cases d
      · simp [leafPaths, Tree.rewriteLeaf, ihl]
      · simp [leafPaths, Tree.rewriteLeaf, ihr]

def book : Tree := .fork (.leaf 0) (.leaf 0)
def patchLeft : Edit := ([.left], 1)
def patchRight : Edit := ([.right], 2)
def generate (t : Tree) (values : List Nat) : List Edit :=
  (leafPaths t).flatMap (fun p => values.map (fun v => (p, v)))

theorem generate_exact (t : Tree) (values : List Nat) (p : Path) (v : Nat) :
    (p,v) ∈ generate t values ↔ v ∈ values ∧ (t.rewriteLeaf v p).isSome = true := by
  simpa [generate, and_comm] using
    (and_congr_right (fun _ : v ∈ values => leafPaths_complete t p v))

def candidates : List Edit := generate book [1, 2]
def prior : List Bool := [false, true]

/-- Each counterfactual payoff is based on applying the action to the same
program and is evaluated with the same Boolean disturbance as factual data.
Payoffs are in quarter-units. -/
def payoff (a : Action) (u : Bool) : Nat :=
  match (execute (compilePaid book).1 a).1 with
  | none => 0
  | some c =>
    if c.cached = 0 then 3
    else
      match c with
      | .leaf _ => 0
      | .fork l r _ =>
        if (l.cached, r.cached) = (if u then (1, 0) else (0, 2)) then 4 else 0

def factual (u : Bool) : Nat := if u then 1 else 0

def discover (seen : Nat) : Decision := select (posterior prior factual seen) payoff candidates

theorem discovery_true : discover 1 = .choose (some patchLeft) := by decide
theorem discovery_false : discover 0 = .choose (some patchRight) := by decide
theorem discovery_impossible : discover 2 = .defer := by decide
theorem redraw_wrong_keep : select prior payoff candidates = .choose none := by decide

theorem conditional_payoffs_true :
    conditionalMean (posterior prior factual 1) payoff (some patchLeft) = some 4 ∧
    conditionalMean (posterior prior factual 1) payoff (some patchRight) = some 0 ∧
    conditionalMean (posterior prior factual 1) payoff none = some 3 := by
  change some ((4 : ℚ) / 1) = some 4 ∧ some ((0 : ℚ) / 1) = some 0 ∧
    some ((3 : ℚ) / 1) = some 3
  norm_num

theorem redraw_payoffs :
    conditionalMean prior payoff (some patchLeft) = some 2 ∧
    conditionalMean prior payoff (some patchRight) = some 2 ∧
    conditionalMean prior payoff none = some 3 := by
  change some ((4 : ℚ) / 2) = some 2 ∧ some ((4 : ℚ) / 2) = some 2 ∧
    some ((6 : ℚ) / 2) = some 3
  norm_num

/-- A held-out V6 query checks a changed higher-order closure, not just
a score or address. The same query and V6 seed give distinct results. -/
def heldOut (d : Decision) : Option Outcome :=
  match d with
  | .defer => none
  | .choose a => ((execute (compilePaid book).1 a).1).bind
      (fun c => closeCached c ⟨2, 7⟩ 2)

theorem held_out_left : heldOut (discover 1) = none := by decide
theorem held_out_right : heldOut (discover 0) = some ⟨9, 3⟩ := by decide
theorem held_out_kept : heldOut (.choose none) = none := by decide

def auditValue (d : Decision) : Option Nat :=
  match d with
  | .defer => none
  | .choose a => ((execute (compilePaid book).1 a).1).bind
      (fun c => (closeCached c ⟨3, 7⟩ 0).map Outcome.value)

theorem different_held_out_values :
    auditValue (discover 1) = some 8 ∧
    auditValue (discover 0) = some 9 ∧
    auditValue (.choose none) = some 7 := by decide

/-- This second model is epistemic: two worlds induce the same available
observation, yet their strictly correct structural repairs differ. -/
def worldObservation (_world : Bool) : Nat := 0
def ideal : Bool → Decision
  | true => .choose (some patchLeft)
  | false => .choose (some patchRight)

theorem ideal_distinct : ideal true ≠ ideal false := by decide

theorem payoff_oracle_distinguishes (world : Bool) :
    select [world] payoff candidates = ideal world := by
  cases world <;> decide

def strictBest (world : Bool) : Prop :=
  ∃ a, ideal world = .choose a ∧
    payoff a world = 4 ∧
    (none :: candidates.map some).all (fun b => b == a || payoff b world < 4) = true

theorem strictly_optimal_each_world (world : Bool) : strictBest world := by
  cases world
  · exact ⟨some patchRight, by decide, by decide, by decide⟩
  · exact ⟨some patchLeft, by decide, by decide, by decide⟩

/-- A selector cannot always recover the ideal edit from this observational
interface. Randomizing does not repair an almost-sure guarantee on fixed
seeds: for every deterministic realization of a selector, some world fails. -/
theorem indistinguishable_no_universal_discovery (f : Nat → Decision) :
    ∃ world, f (worldObservation world) ≠ ideal world := by
  by_cases h : f 0 = ideal true
  · refine ⟨false, ?_⟩
    intro h'
    exact ideal_distinct (h.symm.trans h')
  · exact ⟨true, h⟩

/-- Uniform hidden worlds: even a randomized selector, averaged over any
independent distribution of its random seeds, succeeds in at most one world
per seed. The statement is pointwise and needs no probability axioms. -/
theorem per_seed_two_world_bound {R : Type} (f : Nat → R → Decision) (r : R) :
    (if f (worldObservation true) r = ideal true then 1 else 0) +
    (if f (worldObservation false) r = ideal false then 1 else 0) ≤ 1 := by
  change (if f 0 r = ideal true then 1 else 0) +
    (if f 0 r = ideal false then 1 else 0) ≤ 1
  split
  · rename_i h
    have h' : f 0 r ≠ ideal false := fun q => ideal_distinct (h.symm.trans q)
    simp [h']
  · split <;> decide

end CGB.GenerativeCausalDomain.V9.EvidenceEdit

