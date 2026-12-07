import CGBAxioms.GenerativeCausalDomain.V9_StructuralEdit

/-! Finite open body semantics. An interaction's recipient and payload are
captured in the call. A receipt can resume exactly that still-open call.
Structural changes share the state transition and preserve its open boundary.

The effect indices denote authority, not confidence. Membrane observations
are hypotheses of the model's trusted input boundary. -/
namespace CGB.GenerativeCausalDomain.OpenBody

abbrev Id := Nat

structure Call where
  recipient : Nat
  payload : List UInt8
  deriving DecidableEq

inductive Effect where
  | observed (event : Id)
  | dispatched (call : Id) (proposal : Call)
  | fragment (event call source index total : Id)
  | resumed (call : Id)
  | closed (call : Id)
  | derived
  deriving DecidableEq

structure Entry where
  effect : Effect
  parents : List Id
  deriving DecidableEq

structure Body (D : Type) where
  term : D
  history : List Entry
  calls : Id → Option Call
  nextCall : Nat
  observedIds : List Id

def initial (term : D) : Body D := ⟨term, [], fun _ => none, 0, []⟩

def insertEdge (s : Body D) (entry : Entry) (term : D) : Body D :=
  {s with term := term, history := s.history ++ [entry]}

def updateCall (calls : Id → Option Call) (k : Id) (v : Option Call) :
    Id → Option Call :=
  fun j => if j = k then v else calls j

def observe (s : Body D) (event : Id) (term : D) : Body D :=
  {insertEdge s ⟨.observed event, []⟩ term with
    observedIds := event :: s.observedIds}

def issue (s : Body D) (proposal : Call) (parents : List Id) (term : D) : Body D :=
  {insertEdge s ⟨.dispatched s.nextCall proposal, parents⟩ term with
    nextCall := s.nextCall + 1
    calls := updateCall s.calls s.nextCall (some proposal)}

def settle (s : Body D) (call : Id) (edge : Entry) (term : D) : Body D :=
  {insertEdge s edge term with calls := updateCall s.calls call none}

def ParentsIn (n : Nat) (parents : List Id) : Prop := ∀ p ∈ parents, p < n

def observePart (s : Body D) (event call source index total dispatchRef : Id) : Body D :=
  {insertEdge s ⟨.fragment event call source index total, [dispatchRef]⟩ s.term with
    observedIds := event :: s.observedIds}

/-- A completed receipt has each of its positions supplied by an actual
fragment edge of the same call, source and total. The finite index prevents
a missing or relabelled position from standing in for a receipt. -/
def ReceiptIn (s : Body D) (call source total : Id) (parts : Fin total → Id) : Prop :=
  ∀ j, ∃ entry event, s.history[parts j]? = some entry ∧
    entry.effect = .fragment event call source j.val total

def resumeFromParts (s : Body D) (call dispatchRef : Id) {total : Nat}
    (parts : Fin total → Id) (term : D) : Body D :=
  settle s call ⟨.resumed call, dispatchRef :: (List.finRange total).map parts⟩ term


/-- Local operations are closed under sequential composition. Both a compiled
neural update and a rewire of the generator give successors through this type.
The input membrane and actuator are external effect authorities. -/
inductive Step (D : Type) : Body D → Body D → Type
  | observe {s} (event : Id) (fresh : event ∉ s.observedIds) (term : D) :
      Step D s (observe s event term)
  | issue {s} (proposal : Call) (parents : List Id) (valid : ParentsIn s.history.length parents)
      (term : D) : Step D s (issue s proposal parents term)
  | fragment {s} (event call source index total : Id) (proposal : Call)
      (pending : s.calls call = some proposal) (same : source = proposal.recipient)
      (fresh : event ∉ s.observedIds) (within : index < total)
      (free : ∀ e ∈ s.history, ∀ other,
        e.effect ≠ .fragment other call source index total)
      (i : Id) (dispatched : Entry) (origin : s.history[i]? = some dispatched)
      (agrees : dispatched.effect = .dispatched call proposal) :
      Step D s (observePart s event call source index total i)
  | lateFragment {s} (event call source index total : Id) (proposal : Call)
      (retired : call < s.nextCall) (closed : s.calls call = none)
      (same : source = proposal.recipient)
      (fresh : event ∉ s.observedIds) (within : index < total)
      (free : ∀ e ∈ s.history, ∀ other,
        e.effect ≠ .fragment other call source index total)
      (i : Id) (dispatched : Entry) (origin : s.history[i]? = some dispatched)
      (agrees : dispatched.effect = .dispatched call proposal) :
      Step D s (observePart s event call source index total i)
  | assemble {s} (call : Id) (proposal : Call) (pending : s.calls call = some proposal)
      (total : Nat) (positive : 0 < total) (parts : Fin total → Id)
      (valid : ReceiptIn s call proposal.recipient total parts)
      (i : Id) (dispatched : Entry) (origin : s.history[i]? = some dispatched)
      (agrees : dispatched.effect = .dispatched call proposal) (term : D) :
      Step D s (resumeFromParts s call i parts term)
  | close {s} (call : Id) (proposal : Call) (pending : s.calls call = some proposal)
      (parents : List Id) (valid : ParentsIn s.history.length parents) (term : D) :
      Step D s (settle s call ⟨.closed call, parents⟩ term)
  | derive {s} (parents : List Id) (valid : ParentsIn s.history.length parents)
      (grounded : parents ≠ []) (term : D) :
      Step D s (insertEdge s ⟨.derived, parents⟩ term)

inductive Reach (D : Type) (s : Body D) : Body D → Prop
  | refl : Reach D s s
  | tail {a b} : Reach D s a → Step D a b → Reach D s b

def causalOrder (history : List Entry) : Prop :=
  ∀ (i : Nat) (e : Entry), history[i]? = some e → ParentsIn i e.parents

theorem append_order {history : List Entry} (h : causalOrder history) (e : Entry)
    (valid : ParentsIn history.length e.parents) : causalOrder (history ++ [e]) := by
  intro i item hi
  by_cases hn : i < history.length
  · rw [List.getElem?_append_left hn] at hi
    exact h i item hi
  · rw [List.getElem?_append_right (by omega)] at hi
    by_cases eq : i = history.length
    · subst i
      simp at hi
      simpa [← hi] using valid
    · have hm : 0 < i - history.length := by omega
      cases hx : i - history.length with
      | zero => omega
      | succ n => simp [hx] at hi

theorem index_of_present {xs : List α} {i : Nat} {a : α}
    (h : xs[i]? = some a) : i < xs.length := by
  by_contra! outside
  have absent : xs[i]? = none := List.getElem?_eq_none outside
  rw [absent] at h
  contradiction

theorem step_order {s t : Body D} (step : Step D s t) (h : causalOrder s.history) :
    causalOrder t.history := by
  cases step with
  | observe => exact append_order h _ (by simp [ParentsIn])
  | issue _ _ valid => exact append_order h _ valid
  | fragment _ _ _ _ _ _ _ _ _ _ _ i _ origin =>
      exact append_order h _ (by simpa [ParentsIn] using index_of_present origin)
  | lateFragment _ _ _ _ _ _ _ _ _ _ _ _ i _ origin =>
      exact append_order h _ (by simpa [ParentsIn] using index_of_present origin)
  | assemble _ _ _ _ _ _ valid i _ origin =>
      apply append_order h
      intro p hp
      rcases List.mem_cons.mp hp with rfl | hp
      · exact index_of_present origin
      · obtain ⟨j, _, rfl⟩ := List.mem_map.mp hp
        obtain ⟨_, _, present, _⟩ := valid j
        exact index_of_present present
  | close _ _ _ _ valid => exact append_order h _ valid
  | derive _ valid => exact append_order h _ valid

theorem reachable_order {a b : Body D} (run : Reach D a b) (h : causalOrder a.history) :
    causalOrder b.history := by
  induction run with
  | refl => exact h
  | tail _ step ih => exact step_order step ih

theorem observed_unique {s t : Body D} (step : Step D s t)
    (h : s.observedIds.Nodup) : t.observedIds.Nodup := by
  cases step with
  | observe _ fresh => exact List.nodup_cons.mpr ⟨fresh, h⟩
  | fragment _ _ _ _ _ _ _ _ fresh => exact List.nodup_cons.mpr ⟨fresh, h⟩
  | lateFragment _ _ _ _ _ _ _ _ _ fresh => exact List.nodup_cons.mpr ⟨fresh, h⟩
  | assemble => exact h
  | issue => exact h
  | close => exact h
  | derive => exact h

theorem closed_call_stays_closed {s t : Body D} (step : Step D s t) {call : Id}
    (old : call < s.nextCall) (closed : s.calls call = none) :
    call < t.nextCall ∧ t.calls call = none := by
  have ne : call ≠ s.nextCall := Nat.ne_of_lt old
  cases step with
  | observe => exact ⟨old, closed⟩
  | issue =>
      exact ⟨Nat.lt_trans old (Nat.lt_succ_self _), by simpa [issue, updateCall, ne] using closed⟩
  | fragment => exact ⟨old, closed⟩
  | lateFragment => exact ⟨old, closed⟩
  | assemble =>
      exact ⟨old, by simp [resumeFromParts, settle, updateCall, closed]⟩
  | close =>
      exact ⟨old, by simp [settle, updateCall, closed]⟩
  | derive => exact ⟨old, closed⟩

theorem settled_never_reopens {a b : Body D} (run : Reach D a b) (call : Id)
    (old : call < a.nextCall) (closed : a.calls call = none) :
    call < b.nextCall ∧ b.calls call = none := by
  induction run with
  | refl => exact ⟨old, closed⟩
  | tail _ step ih => exact closed_call_stays_closed step ih.1 ih.2

theorem derive_keeps_membrane {s : Body D} (parents : List Id) (term : D) :
    (insertEdge s ⟨.derived, parents⟩ term).calls = s.calls ∧
    (insertEdge s ⟨.derived, parents⟩ term).observedIds = s.observedIds := ⟨rfl, rfl⟩

theorem frame {A B : Type} {s : Body (A × B)} (parents : List Id) (target : A) :
    (insertEdge s ⟨.derived, parents⟩ (target, s.term.2)).term.2 = s.term.2 := rfl

open V8Change V9StructuralEdit in
/-- The changed region can itself be a generator. This instantiates V9 at the
body's writable region, leaving its membrane and adjacent region untouched. -/
theorem install_typed_edit {Γ : List V8Change.Ty} {a : V8Change.Ty}
    {t : V8Change.Term Γ a} (d : Edit t) (ρ : Env Γ) (δρ : DEnv Γ) (σ : Env Γ)
    (valid : EnvValid ρ δρ σ) (s : Body (Val a × B))
    (old : s.term.1 = eval t ρ) (parents : List Id) :
    (insertEdge s ⟨.derived, parents⟩
      (patch a s.term.1 (propagate d ρ δρ), s.term.2)).term =
      (eval (target d) σ, s.term.2) := by
  simp only [insertEdge]
  rw [old, propagate_correct d ρ δρ σ valid]


theorem reachable_observed_unique {a b : Body D} (run : Reach D a b)
    (unique : a.observedIds.Nodup) : b.observedIds.Nodup := by
  induction run with
  | refl => exact unique
  | tail _ step ih => exact observed_unique step ih

theorem unfinished_survives_edit {s : Body D} (call : Id) (proposal : Call)
    (pending : s.calls call = some proposal) (parents : List Id) (term : D) :
    (insertEdge s ⟨.derived, parents⟩ term).calls call = some proposal := pending

theorem fragments_preserve_open_call {s : Body D} (event call source index total edge : Id) :
    (observePart s event call source index total edge).calls = s.calls := rfl

theorem assembly_is_not_another_observation {s : Body D} (call edge : Id)
    {total : Nat} (parts : Fin total → Id) (term : D) :
    (resumeFromParts s call edge parts term).observedIds = s.observedIds := rfl

/-- Exact removal for an independent product region. The fully connected
implementation enters through F. Non-interference is a premise of
the region's construction, and is propagated over an arbitrary event history. -/
def iterate {X Event : Type} (F : X → Event → X) (x : X) : List Event → X
  | [] => x
  | e :: es => iterate F (F x e) es

theorem independent_region_transport {X Y E : Type} (F : X → E → X)
    (G : Y → E → Y) (state : X × Y) (events : List E) :
    (iterate (fun (s : X × Y) e => (F s.1 e, G s.2 e)) state events).1 =
      iterate F state.1 events := by
  induction events generalizing state with
  | nil => rfl
  | cons _ _ ih => exact ih _

#print axioms reachable_order
#print axioms observed_unique
#print axioms settled_never_reopens
#print axioms derive_keeps_membrane
#print axioms install_typed_edit
#print axioms reachable_observed_unique
#print axioms unfinished_survives_edit
#print axioms fragments_preserve_open_call
#print axioms assembly_is_not_another_observation
#print axioms independent_region_transport

end CGB.GenerativeCausalDomain.OpenBody
