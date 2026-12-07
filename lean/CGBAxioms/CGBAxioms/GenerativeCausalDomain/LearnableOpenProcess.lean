import CGBAxioms.GenerativeCausalDomain.V9_StructuralEdit

/-! The quotiented state of an open term includes its next revision law.
Actions yield indexed continuations. A genuine reception can introduce or
narrow an editor. Compilation preserves both effects and the resulting law
over arbitrary finite continuations of the body. The neural carrier consumes
the condition/target split; this file reasons about the exact boundary and
editor semantics, not floating-point optimization. -/
namespace CGB.GenerativeCausalDomain.LearnableOpenProcess

abbrev Address := Nat
abbrev EvidenceId := Nat
abbrev Bytes := List UInt8

structure Editor where
  literal : Bytes
  support : EvidenceId × EvidenceId
  counterexample : Option EvidenceId := none
  parent : Bytes := []
  deriving DecidableEq

structure Scope where
  examples : List (Bytes × EvidenceId) := []
  editors : List (Bytes × Editor) := []
  deriving DecidableEq

def read {K V : Type} [DecidableEq K] (rows : List (K × V)) (key : K) : Option V :=
  match rows with
  | [] => none
  | (k, v) :: tail => if key = k then some v else read tail key

def bindKey {K V : Type} [DecidableEq K] (table : K → Option V) (key : K) (value : V) :
    K → Option V :=
  fun other => if other = key then some value else table other

def compile {K V : Type} [DecidableEq K] : List (K × V) → K → Option V
  | [] => fun _ => none
  | (key, value) :: tail => bindKey (compile tail) key value

theorem compile_lookup {K V : Type} [DecidableEq K] (rows : List (K × V)) (key : K) :
    compile rows key = read rows key := by
  induction rows with
  | nil => rfl
  | cons head tail ih =>
    rcases head with ⟨k,v⟩
    simp [compile, bindKey, read, ih]

inductive Carrier
  | closure (entries : List (Address × Scope))
  | indexed (index : Address → Option Scope)

def scopeAt (carrier : Carrier) (actor : Address) : Scope :=
  (match carrier with
    | .closure rows => read rows actor
    | .indexed index => index actor).getD {}

def install (carrier : Carrier) (actor : Address) (scope : Scope) : Carrier :=
  match carrier with
  | .closure rows => .closure ((actor, scope) :: rows)
  | .indexed index => .indexed (bindKey index actor scope)

def lower : Carrier → Carrier
  | .closure rows => .indexed (compile rows)
  | .indexed index => .indexed index

@[simp] theorem lower_scope (p : Carrier) (actor : Address) :
    scopeAt (lower p) actor = scopeAt p actor := by
  cases p <;> simp [lower, scopeAt, compile_lookup]

theorem install_frame (p : Carrier) (actor other : Address) (scope : Scope)
    (independent : other ≠ actor) :
    scopeAt (install p actor scope) other = scopeAt p other := by
  cases p <;> simp [install, scopeAt, read, bindKey, independent]

@[simp] theorem lower_install (p : Carrier) (actor : Address) (scope : Scope) :
    lower (install p actor scope) = install (lower p) actor scope := by
  cases p <;> rfl

structure Request (destination : Address) where
  act : Nat
  utterance : Bytes
  issued : Scope
  deriving DecidableEq

structure Receipt (source : Address) where
  act : Nat
  event : EvidenceId
  atoms : List Bytes
  remainder : Bytes
  deriving DecidableEq

def openCall (p : Carrier) (actor : Address) (act : Nat) (utterance : Bytes) :
    Request actor := ⟨act, utterance, scopeAt p actor⟩

def selectEditor (p : Carrier) (s : Scope) (word : Bytes) : Option Editor :=
  match p with
  | .closure _ => read s.editors word
  | .indexed _ => compile s.editors word

theorem lower_editor (p : Carrier) (s : Scope) (word : Bytes) :
    selectEditor (lower p) s word = selectEditor p s word := by
  cases p
  · exact compile_lookup s.editors word
  · rfl

structure Cursor where
  consumed : Bytes
  unread : List Bytes
  editor : Option Editor
  deriving DecidableEq

def walk (lookup : Bytes → Option Editor) (taken : Bytes) (chosen : Option Editor) :
    List Bytes → Cursor
  | [] => ⟨taken, [], chosen⟩
  | atom :: rest =>
    match lookup (taken ++ atom) with
    | none => ⟨taken, atom :: rest, chosen⟩
    | some editor =>
      if editor.counterexample.isSome then walk lookup (taken ++ atom) (some editor) rest
      else ⟨taken, atom :: rest, chosen⟩

theorem lower_walk (p : Carrier) (issued : Scope) (atoms : List Bytes) :
    walk (selectEditor (lower p) issued) [] none atoms =
      walk (selectEditor p issued) [] none atoms := by
  rw [show selectEditor (lower p) issued = selectEditor p issued from
    funext (lower_editor p issued)]

theorem walk_partition (lookup : Bytes → Option Editor) (atoms : List Bytes)
    (taken : Bytes) (chosen : Option Editor) :
    let result := walk lookup taken chosen atoms
    result.consumed ++ result.unread.flatten = taken ++ atoms.flatten := by
  induction atoms generalizing taken chosen with
  | nil => rfl
  | cons atom rest ih =>
    simp only [walk, List.flatten_cons]
    split
    · simp [List.flatten_cons]
    · split
      · simpa [List.append_assoc] using ih (taken ++ atom) (some ‹Editor›)
      · simp [List.flatten_cons]

def nextAfter (known : Bytes) (taken : Bytes) : List Bytes → Option Bytes
  | [] => none
  | atom :: rest =>
    if taken = known then some (taken ++ atom) else nextAfter known (taken ++ atom) rest

def seed (s : Scope) (key : Bytes) (witness : EvidenceId) (atoms : List Bytes) : Scope :=
  match nextAfter key [] atoms with
  | none => s
  | some k =>
    if (read s.examples k).isSome then s else {s with examples := (k, witness) :: s.examples}

def evolve (now issued : Scope) (cursor : Cursor) (atoms : List Bytes) (whole : Bytes)
    (event : EvidenceId) (past : EvidenceId → List Bytes) : Scope :=
  let reviseEntry (entry : Bytes × Editor) :=
    let (key, editor) := entry
    if editor.counterexample.isNone && decide (read issued.editors key = some editor) &&
        editor.parent.isPrefixOf whole && !key.isPrefixOf whole then
      (key, {editor with counterexample := some event})
    else entry
  let base := {now with editors := now.editors.map reviseEntry}
  match cursor.unread with
  | [] => base
  | atom :: _ =>
    let key := cursor.consumed ++ atom
    if key = [] then base
    else
      match read base.editors key with
      | some _ => base
      | none =>
        match read base.examples key with
        | none => {base with examples := (key, event) :: base.examples}
        | some first =>
          if first = event then base
          else
            let next := {base with
              editors := (key, ⟨key, (first, event), none, cursor.consumed⟩) :: base.editors}
            seed (seed next key first (past first)) key event atoms

structure Revision where
  act : Nat
  attributedSource : Address
  evidence : EvidenceId
  condition : Bytes
  target : Bytes
  editor : Option Editor
  following : Scope
  deriving DecidableEq

def resume (p : Carrier) {actor : Address} (suspended : Request actor)
    (real : Receipt actor) (_bound : real.act = suspended.act)
    (past : EvidenceId → List Bytes) : Revision × Carrier :=
  let cursor := walk (selectEditor p suspended.issued) [] none real.atoms
  let next := evolve (scopeAt p actor) suspended.issued cursor real.atoms
    (real.atoms.flatten ++ real.remainder) real.event past
  let change : Revision := {
    act := suspended.act
    attributedSource := actor
    evidence := real.event
    condition := cursor.consumed
    target := cursor.unread.flatten ++ real.remainder
    editor := cursor.editor
    following := next }
  (change, install p actor next)

theorem lower_open (p : Carrier) (actor : Address) (act : Nat) (utterance : Bytes) :
    openCall (lower p) actor act utterance = openCall p actor act utterance := by
  simp [openCall]

/-- One theorem preserves remit, attribution, learning condition and target,
and lowers the newly generated editor environment too. A proven replacement
may be made while an old request remains open. -/
theorem lower_resume (p : Carrier) {actor : Address} (suspended : Request actor)
    (real : Receipt actor) (bound : real.act = suspended.act) (past : EvidenceId → List Bytes) :
    resume (lower p) suspended real bound past =
      let (effect, successor) := resume p suspended real bound past
      (effect, lower successor) := by
  simp [resume, lower_walk]

theorem preserves_full_evidence (p : Carrier) {actor : Address} (suspended : Request actor)
    (real : Receipt actor) (bound : real.act = suspended.act) (past : EvidenceId → List Bytes) :
    (resume p suspended real bound past).1.condition ++ (resume p suspended real bound past).1.target =
      real.atoms.flatten ++ real.remainder := by
  simpa [resume, List.append_assoc] using
    congrArg (· ++ real.remainder) (walk_partition (selectEditor p suspended.issued) real.atoms [] none)

/-- The input of a received effect includes a proof that it owns the action
it fills. The address index carries the same obligation for its actor. -/
inductive Input
  | ask (actor : Address) (act : Nat) (utterance : Bytes)
  | received {actor : Address} (pending : Request actor) (arrived : Receipt actor)
      (same : arrived.act = pending.act) (past : EvidenceId → List Bytes)

inductive Effect
  | dispatch (actor : Address) (next : Request actor)
  | learned (next : Revision)

def step (p : Carrier) : Input → Effect × Carrier
  | .ask actor act utterance => (.dispatch actor (openCall p actor act utterance),p)
  | .received call real bound past =>
    let (change, successor) := resume p call real bound past
    (.learned change, successor)

theorem lower_step (p : Carrier) (input : Input) :
    step (lower p) input = let (effect, successor) := step p input; (effect, lower successor) := by
  cases input with
  | ask => simp [step, lower_open]
  | received => simp [step, resume, lower_walk]

def run (p : Carrier) : List Input → List Effect × Carrier
  | [] => ([],p)
  | input :: more =>
    let (effect, successor) := step p input
    let (effects, final) := run successor more
    (effect :: effects,final)

theorem lower_run (p : Carrier) (inputs : List Input) :
    run (lower p) inputs = let (trace, final) := run p inputs; (trace, lower final) := by
  induction inputs generalizing p with
  | nil => rfl
  | cons input more ih =>
    simp [run, lower_step, ih]

#print axioms install_frame
#print axioms compile_lookup
#print axioms walk_partition
#print axioms lower_resume
#print axioms preserves_full_evidence
#print axioms lower_run

end CGB.GenerativeCausalDomain.LearnableOpenProcess
