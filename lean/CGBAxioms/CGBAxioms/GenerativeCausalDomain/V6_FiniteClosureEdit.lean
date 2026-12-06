import CGBAxioms.GenerativeCausalDomain.V5_ConcreteRecursiveChange

/-! Finite executable fragment: persistent tree edits, a captured environment
summary, guarded calls, explicit common seeds, and a small primitive-cost
ledger. Correctness is not a bound on the whole classical domain. -/
namespace CGB.GenerativeCausalDomain.V6

inductive Tree where
  | leaf (n : Nat)
  | fork (left right : Tree)
  deriving Repr, DecidableEq

inductive Dir where
  | left | right
  deriving Repr, DecidableEq

abbrev Path := List Dir

def Tree.sum : Tree → Nat
  | .leaf n => n
  | .fork l r => l.sum + r.sum

def Tree.nodes : Tree → Nat
  | .leaf _ => 1
  | .fork l r => 1 + l.nodes + r.nodes

def Tree.rewriteLeaf (v : Nat) : Tree → Path → Option Tree
  | .leaf _, [] => some (.leaf v)
  | .fork l r, .left :: p => (l.rewriteLeaf v p).map (fun l' => .fork l' r)
  | .fork l r, .right :: p => (r.rewriteLeaf v p).map (fun r' => .fork l r')
  | _, _ => none

/-- Intermediate closures are certified against the whole tree. At runtime a
persistent tree node holds only pointers to its children and its cached sum. -/
inductive Cache where
  | leaf (n : Nat)
  | fork (left right : Cache) (total : Nat)
  deriving Repr, DecidableEq

def Cache.cached : Cache → Nat
  | .leaf n => n
  | .fork _ _ total => total

def Cache.join (l r : Cache) : Cache := .fork l r (l.cached + r.cached)

def compile : Tree → Cache
  | .leaf n => .leaf n
  | .fork l r => (compile l).join (compile r)

@[simp] theorem compile_cached (t : Tree) : (compile t).cached = t.sum := by
  induction t with
  | leaf => rfl
  | fork l r hl hr =>
    change (compile l).cached + (compile r).cached = l.sum + r.sum
    rw [hl, hr]

def Cache.rewriteLeaf (v : Nat) : Cache → Path → Option Cache
  | .leaf _, [] => some (.leaf v)
  | .fork l r _, .left :: p => (l.rewriteLeaf v p).map (fun l' => l'.join r)
  | .fork l r _, .right :: p => (r.rewriteLeaf v p).map (fun r' => l.join r')
  | _, _ => none

/-- The updated cache is exactly the fresh compiled cache for the edited tree.
Malformed addresses are rejected on both sides. -/
theorem cache_rewrite_exact (t : Tree) (p : Path) (v : Nat) :
    (compile t).rewriteLeaf v p = (t.rewriteLeaf v p).map compile := by
  induction p generalizing t with
  | nil => cases t <;> rfl
  | cons d p ih =>
    cases t with
    | leaf => rfl
    | fork l r =>
      cases d with
      | left =>
        change ((compile l).rewriteLeaf v p).map (fun l' => l'.join (compile r)) =
          ((l.rewriteLeaf v p).map (fun l' => Tree.fork l' r)).map compile
        rw [ih]
        cases l.rewriteLeaf v p <;> rfl
      | right =>
        change ((compile r).rewriteLeaf v p).map (fun r' => (compile l).join r') =
          ((r.rewriteLeaf v p).map (fun r' => Tree.fork l r')).map compile
        rw [ih]
        cases r.rewriteLeaf v p <;> rfl

abbrev Edit := Path × Nat

def Tree.applyEdits (t : Tree) : List Edit → Option Tree
  | [] => some t
  | (p,v) :: es => (t.rewriteLeaf v p).bind (fun t' => t'.applyEdits es)

def Cache.applyEdits (c : Cache) : List Edit → Option Cache
  | [] => some c
  | (p,v) :: es => (c.rewriteLeaf v p).bind (fun c' => c'.applyEdits es)

/-- The invariant holds for an uninterrupted succession of edits; it is
not restored by periodically replacing the cache via full recompilation. -/
theorem cache_sequence_exact (t : Tree) (es : List Edit) :
    (compile t).applyEdits es = (t.applyEdits es).map compile := by
  induction es generalizing t with
  | nil => rfl
  | cons e es ih =>
    rcases e with ⟨p,v⟩
    simp only [Tree.applyEdits, Cache.applyEdits, cache_rewrite_exact]
    cases h : t.rewriteLeaf v p with
    | none => rfl
    | some u => exact ih u

/-- Same finite seed can be replayed in both evaluations. Every returned
weight is an exact nonnegative numerator over the fixed denominator 16. -/
structure Outcome where
  value : Nat
  weight16 : Nat
  deriving Repr, DecidableEq

def Outcome.weight (o : Outcome) : ℚ := (o.weight16 : ℚ) / 16

structure Query where
  threshold : Nat
  bump : Nat
  deriving Repr, DecidableEq

abbrev Seed := Fin 4

/-- Query-time branches are re-evaluated: no cached return value or stale
branch decision is reused. Some branches fail and others change weight. -/
def decideCall (captured : Nat) (q : Query) (s : Seed) : Option Outcome :=
  if captured < q.threshold then
    if s.val < 2 then some ⟨captured + q.bump, 1⟩ else none
  else
    if s.val < 3 then some ⟨captured + q.bump, 3⟩ else some ⟨captured, 2⟩

abbrev Closure := Query → Seed → Option Outcome

def closeFresh (t : Tree) : Closure := decideCall t.sum
def closeCached (c : Cache) : Closure := decideCall c.cached

/-- Updating a captured tree changes the closure itself, not a single test
output. Equality is functional, for every query and every *same* seed. -/
theorem closure_rewrite_exact (t : Tree) (p : Path) (v : Nat) :
    ((compile t).rewriteLeaf v p).map closeCached =
      (t.rewriteLeaf v p).map closeFresh := by
  rw [cache_rewrite_exact]
  cases t.rewriteLeaf v p with
  | none => rfl
  | some u => simp [closeCached, closeFresh]

def weightedMass16 (k : Closure) (q : Query) : Nat :=
  (List.finRange 4).foldl (fun n s => n + ((k q s).map Outcome.weight16).getD 0) 0

theorem mass_rewrite_exact (t : Tree) (p : Path) (v : Nat) (q : Query) :
    ((compile t).rewriteLeaf v p).map (fun c => weightedMass16 (closeCached c) q) =
      (t.rewriteLeaf v p).map (fun u => weightedMass16 (closeFresh u) q) := by
  have h := congrArg (fun o : Option Closure => o.map (fun k => weightedMass16 k q))
    (closure_rewrite_exact t p v)
  simpa only [Option.map_map, Function.comp_def] using h

/-- Abstract charged operations, not a timing or allocation oracle. Checks
include failed path matches, loads include each child pointer and summary,
and every rebuilt persistent node is charged. -/
structure Cost where
  checks : Nat := 0
  loads : Nat := 0
  adds : Nat := 0
  writes : Nat := 0
  invalidations : Nat := 0
  deriving Repr, DecidableEq

def Cost.plus (a b : Cost) : Cost :=
  ⟨a.checks+b.checks, a.loads+b.loads, a.adds+b.adds,
    a.writes+b.writes, a.invalidations+b.invalidations⟩

def Cost.total (c : Cost) : Nat :=
  c.checks+c.loads+c.adds+c.writes+c.invalidations

theorem Cost.total_plus (a b : Cost) :
    (a.plus b).total = a.total + b.total := by
  simp only [Cost.plus, Cost.total]
  omega

def visitLeaf : Cost := ⟨1,1,0,1,0⟩
def visitFork : Cost := ⟨1,2,1,1,0⟩
def routeEdit : Cost := ⟨2,1,0,0,0⟩
def rebuild : Cost := ⟨0,3,1,1,1⟩
def replaceLeaf : Cost := ⟨2,1,0,1,1⟩
def rejectEdit : Cost := ⟨2,0,0,0,0⟩

/-- The full strategy evaluates the same capture by constructing its cache,
paying for initialization and every tree edge. -/
def compilePaid : Tree → Cache × Cost
  | .leaf n => (.leaf n,visitLeaf)
  | .fork l r =>
    let a := compilePaid l
    let b := compilePaid r
    (a.1.join b.1,(a.2.plus b.2).plus visitFork)

@[simp] theorem compilePaid_value (t : Tree) : (compilePaid t).1 = compile t := by
  induction t with
  | leaf => rfl
  | fork l r hl hr => simp [compilePaid, compile, hl, hr]

/-- On failure no ancestors are rebuilt. On success each ancestor repairs
only its own summary and retains the other child's existing cache. -/
def rewritePaid (v : Nat) : Cache → Path → Option Cache × Cost
  | .leaf _, [] => (some (.leaf v),replaceLeaf)
  | .fork l r _, .left :: p =>
    let a := rewritePaid v l p
    match a.1 with
    | none => (none,routeEdit.plus a.2)
    | some l' => (some (l'.join r),(routeEdit.plus a.2).plus rebuild)
  | .fork l r _, .right :: p =>
    let a := rewritePaid v r p
    match a.1 with
    | none => (none,routeEdit.plus a.2)
    | some r' => (some (l.join r'),(routeEdit.plus a.2).plus rebuild)
  | _,_ => (none,rejectEdit)

@[simp] theorem rewritePaid_value (c : Cache) (p : Path) (v : Nat) :
    (rewritePaid v c p).1 = c.rewriteLeaf v p := by
  induction p generalizing c with
  | nil => cases c <;> rfl
  | cons d p ih =>
    cases c with
    | leaf => rfl
    | fork l r total =>
      cases d with
      | left =>
        simp only [rewritePaid, Cache.rewriteLeaf]
        rw [← ih l]
        cases (rewritePaid v l p).1 <;> rfl
      | right =>
        simp only [rewritePaid, Cache.rewriteLeaf]
        rw [← ih r]
        cases (rewritePaid v r p).1 <;> rfl

theorem rewritePaid_closure (t : Tree) (p : Path) (v : Nat) :
    (rewritePaid v (compilePaid t).1 p).1.map closeCached =
      (t.rewriteLeaf v p).map closeFresh := by
  rw [compilePaid_value, rewritePaid_value, closure_rewrite_exact]

/-- Every full cache build loads at least as many primitive cells as there
are nodes. The startup cost is not silently amortized away. -/
theorem compilePaid_cost_lower (t : Tree) : t.nodes ≤ (compilePaid t).2.total := by
  induction t with
  | leaf => change 1 ≤ 3; decide
  | fork l r hl hr =>
    simp only [compilePaid, Tree.nodes, Cost.total_plus]
    have h : visitFork.total = 5 := rfl
    rw [h]
    omega

/-- Exact path-update cost for valid addresses, including persistent writes,
dependency checks, and invalidating every changed ancestor. -/
theorem rewritePaid_cost_exact (c : Cache) (p : Path) (v : Nat)
    (ok : (rewritePaid v c p).1.isSome = true) :
    (rewritePaid v c p).2.total = 5 + 9 * p.length := by
  induction p generalizing c with
  | nil =>
    cases c with
    | leaf => rfl
    | fork => contradiction
  | cons d p ih =>
    cases c with
    | leaf => contradiction
    | fork l r old =>
      cases d with
      | left =>
        simp only [rewritePaid] at ok ⊢
        cases h : (rewritePaid v l p).1 with
        | none => simp only [h, Option.isSome] at ok; contradiction
        | some l' =>
          have hp := ih l (by exact congrArg Option.isSome h)
          simp only [h, Cost.total_plus, List.length_cons]
          have h₁ : routeEdit.total = 3 := rfl
          have h₂ : rebuild.total = 6 := rfl
          rw [h₁, h₂, hp]
          omega
      | right =>
        simp only [rewritePaid] at ok ⊢
        cases h : (rewritePaid v r p).1 with
        | none => simp only [h, Option.isSome] at ok; contradiction
        | some r' =>
          have hp := ih r (by exact congrArg Option.isSome h)
          simp only [h, Cost.total_plus, List.length_cons]
          have h₁ : routeEdit.total = 3 := rfl
          have h₂ : rebuild.total = 6 := rfl
          rw [h₁, h₂, hp]
          omega

theorem local_cost_win (c : Cache) (p : Path) (v : Nat) (fresh : Tree)
    (ok : (rewritePaid v c p).1.isSome = true)
    (large : 5 + 9 * p.length < fresh.nodes) :
    (rewritePaid v c p).2.total < (compilePaid fresh).2.total :=
  (rewritePaid_cost_exact c p v ok).symm ▸ large.trans_le (compilePaid_cost_lower fresh)

/-- A global replacement explicitly recompiles; it has no local-cost claim. -/
def replaceGlobal (_old : Cache) (next : Tree) : Cache × Cost := compilePaid next
theorem global_recomputes (old : Cache) (next : Tree) :
    replaceGlobal old next = compilePaid next := rfl

/-- No-cache baseline: a complete fold loads both children and adds, but
does not pay for storing a cache that it does not need. -/
def foldPaid : Tree → Nat × Cost
  | .leaf v => (v,⟨1,1,0,0,0⟩)
  | .fork l r =>
    let a := foldPaid l
    let b := foldPaid r
    (a.1+b.1,(a.2.plus b.2).plus ⟨1,2,1,0,0⟩)

@[simp] theorem foldPaid_value (t : Tree) : (foldPaid t).1 = t.sum := by
  induction t with
  | leaf => rfl
  | fork l r hl hr => simp [foldPaid, Tree.sum, hl, hr]

theorem foldPaid_cost (t : Tree) : (foldPaid t).2.total = 3*t.nodes-1 := by
  have h (u : Tree) : 0 < u.nodes := by cases u <;> simp [Tree.nodes]
  induction t with
  | leaf => rfl
  | fork l r hl hr =>
    simp only [foldPaid, Tree.nodes, Cost.total_plus, hl, hr]
    change 3*l.nodes-1 + (3*r.nodes-1) + 4 = 3*(1+l.nodes+r.nodes)-1
    have ha := h l
    have hb := h r
    omega

def rewriteTreePaid (v : Nat) : Tree → Path → Option Tree × Cost
  | .leaf _, [] => (some (.leaf v),⟨2,1,0,1,0⟩)
  | .fork l r, .left :: p =>
    let a := rewriteTreePaid v l p
    match a.1 with
    | none => (none,routeEdit.plus a.2)
    | some l' => (some (.fork l' r),(routeEdit.plus a.2).plus ⟨0,1,0,1,0⟩)
  | .fork l r, .right :: p =>
    let a := rewriteTreePaid v r p
    match a.1 with
    | none => (none,routeEdit.plus a.2)
    | some r' => (some (.fork l r'),(routeEdit.plus a.2).plus ⟨0,1,0,1,0⟩)
  | _, _ => (none,rejectEdit)

@[simp] theorem rewriteTreePaid_value (t : Tree) (p : Path) (v : Nat) :
    (rewriteTreePaid v t p).1 = t.rewriteLeaf v p := by
  induction p generalizing t with
  | nil => cases t <;> rfl
  | cons d p ih =>
    cases t with
    | leaf => rfl
    | fork l r =>
      cases d with
      | left =>
        simp only [rewriteTreePaid, Tree.rewriteLeaf]
        rw [← ih l]
        cases (rewriteTreePaid v l p).1 <;> rfl
      | right =>
        simp only [rewriteTreePaid, Tree.rewriteLeaf]
        rw [← ih r]
        cases (rewriteTreePaid v r p).1 <;> rfl

/-- Both evaluators pay for the common call, and always recheck the query
guard. Here a failed read does not pay for constructing an output. -/
def decidePaid (captured : Nat) (q : Query) (s : Seed) :
    Option Outcome × Cost :=
  if captured < q.threshold then
    if s.val < 2 then (some ⟨captured+q.bump,1⟩,⟨2,3,1,1,0⟩)
    else (none,⟨2,2,0,0,0⟩)
  else
    if s.val < 3 then (some ⟨captured+q.bump,3⟩,⟨2,3,1,1,0⟩)
    else (some ⟨captured,2⟩,⟨2,2,0,1,0⟩)

@[simp] theorem decidePaid_value (a : Nat) (q : Query) (s : Seed) :
    (decidePaid a q s).1 = decideCall a q s := by
  unfold decidePaid decideCall
  split <;> split <;> rfl

def noCacheRun (t : Tree) (p : Path) (v : Nat) (q : Query) (s : Seed) : Option Outcome × Cost :=
  let (edited, ce) := rewriteTreePaid v t p
  match edited with
  | none => (none,ce)
  | some u =>
    let (summary, cf) := foldPaid u
    let (out, cq) := decidePaid summary q s
    (out,(ce.plus cf).plus cq)

def incrementalRun (c : Cache) (p : Path) (v : Nat) (q : Query) (s : Seed) : Option Outcome × Cost :=
  let (edited, ce) := rewritePaid v c p
  match edited with
  | none => (none,ce)
  | some u =>
    let (out, cq) := decidePaid u.cached q s
    (out,ce.plus cq)

theorem paid_outcome_exact (t : Tree) (p : Path) (v : Nat) (q : Query) (s : Seed) :
    (incrementalRun (compile t) p v q s).1 = (noCacheRun t p v q s).1 := by
  simp only [incrementalRun, noCacheRun]
  rw [rewritePaid_value, cache_rewrite_exact, rewriteTreePaid_value]
  cases t.rewriteLeaf v p <;> simp [compile_cached, foldPaid_value]

/-- Amortized local-update comparison against the *uncached* baseline.
The local branch pays for its maintenance and both sides pay the same
query, not a special cheaper observation in the incremental arm. -/
theorem paid_local_cost_win (t fresh : Tree) (p : Path) (v : Nat) (q : Query) (s : Seed)
    (he : t.rewriteLeaf v p = some fresh)
    (sizeGap : 5 + 9 * p.length < 3 * fresh.nodes - 1) :
    (incrementalRun (compile t) p v q s).2.total <
      (noCacheRun t p v q s).2.total := by
  have hc : (rewritePaid v (compile t) p).1 = some (compile fresh) := by
    rw [rewritePaid_value, cache_rewrite_exact, he]
    rfl
  have ht : (rewriteTreePaid v t p).1 = some fresh := by rw [rewriteTreePaid_value, he]
  have hp := rewritePaid_cost_exact (compile t) p v (by exact congrArg Option.isSome hc)
  simp only [incrementalRun, noCacheRun, hc, ht, Cost.total_plus, compile_cached, foldPaid_value,
    hp, foldPaid_cost]
  omega

/-- Counts structural cache cells; retained memory is linear even though a
local edit allocates only its replacement path. -/
def Cache.cells : Cache → Nat
  | .leaf _ => 1
  | .fork l r _ => 1+l.cells+r.cells

theorem compile_cells (t : Tree) : (compile t).cells = t.nodes := by
  induction t with
  | leaf => rfl
  | fork l r hl hr => simp [compile, Cache.join, Cache.cells, Tree.nodes, hl, hr]

end CGB.GenerativeCausalDomain.V6
