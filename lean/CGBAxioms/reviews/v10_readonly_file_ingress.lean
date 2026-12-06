import CGBAxioms

/-! Read-only V10 ingress test using real, unmodified repository files.
Run: lake env lean --run reviews/v10_readonly_file_ingress.lean ../..
The host reads approved local snapshots; no model, network, or file write
is used. The migration core and clients are the V10 typed language. -/

namespace CGB.GenerativeCausalDomain.V10.FileIngress
open V8Change

abbrev LegacyTy := Ty.arr .int .int
abbrev CheckTy := Ty.arr .int (.weighted .int)
abbrev ObsCtx := [Ty.int, Ty.int]

def linesOf (s : String) : Array String :=
  let xs := s.splitOn "\n"
  -- A final newline terminates the last line; it does not invent another line.
  (if s.endsWith "\n" then xs.dropLast else xs).toArray

def readAt (xs : Array String) (line : Int) : Option String :=
  if line < 0 then none else xs[line.toNat]?

def lengthAt (xs : Array String) (line : Int) : Int :=
  Int.ofNat ((readAt xs line).getD "").length

def featureEnv (xs : Array String) (line : Int) : Env ObsCtx :=
  consEnv (lengthAt xs line)
    (consEnv (if (readAt xs line).isSome then (1 : Int) else 0) emptyEnv10)

def idInt : Unary .int .int := .var .here
def probeLength : Term ObsCtx .int := .var .here
def rawPresence : Feature ObsCtx :=
  ⟨.int, .var (.there .here), .lit 0, 1⟩
def revealInt : Recipe :=
  ⟨[.int], .int, .var .here, idInt, 1⟩

def labelRow (xs : Array String) (line : Int) : Row ObsCtx :=
  ⟨featureEnv xs line, if (readAt xs line).isSome then 1 else 0⟩

def closureObj (a : Ty) (f : Val a) : ObjectPort a :=
  ⟨[a], a, .var .here, consEnv f emptyEnv10, .var .here⟩

abbrev Files := Capabilities Nat

def addFile (r : Files) (key : Nat) (xs : Array String) : Files :=
  register r key "line-length/v1" LegacyTy (closureObj LegacyTy (lengthAt xs))

def lenClient (line : Int) : Unary LegacyTy .int :=
  .app (.var .here) (.lit line)

def statusClient (line : Int) : Unary CheckTy (.weighted .int) :=
  .app (.var .here) (.lit line)

def legacy (r : Files) (key : Nat) (line : Int) : Option Int :=
  callCapability r key "line-length/v1" LegacyTy (lenClient line)

def status (r : Files) (key : Nat) (line : Int) : Option (Int × Nat) :=
  (callCapability r key "line-status/v2" CheckTy (statusClient line)).map (· 0)

def activeStatus (s : Synthesis ObsCtx .int) (xs : Array String) :
    Val CheckTy := fun line =>
  let input := eval (pack probeLength s.fields) (featureEnv xs line)
  -- No migration is needed where the legacy length already entails presence.
  if run s.legacy input ≠ 0 then fun _ => (1,1) else run s.predict input

def addStatus (r : Files) (key : Nat) (s : Synthesis ObsCtx .int)
    (xs : Array String) : Files :=
  register r key "line-status/v2" CheckTy (closureObj CheckTy (activeStatus s xs))

def firstBlank (xs : Array String) : IO Nat :=
  match (List.range xs.size).find? (fun i => xs[i]?.getD "not found" == "") with
  | none => throw (IO.userError "expected at least one actual blank line")
  | some i => pure i

def verify (ok : Bool) (message : String) : IO Unit :=
  if ok then IO.println s!"PASS {message}" else throw (IO.userError s!"FAIL {message}")

def exercise (root : System.FilePath) : IO Unit := do
  let original := linesOf (← IO.FS.readFile (root / "README.md"))
  let newDoc := linesOf (← IO.FS.readFile (root / "lean/CGBAxioms/README.md"))
  let manifest := linesOf (← IO.FS.readFile (root / "lean/CGBAxioms/lake-manifest.json"))
  let originalBlank ← firstBlank original
  let newBlank ← firstBlank newDoc
  let before := addFile (fun _ _ => none) 1 original
  let after := addFile (addFile before 22 newDoc) 904 manifest
  verify ((legacy before 22 0).isNone && (legacy before 904 0).isNone)
    "new object IDs were absent before registration"
  verify (legacy after 22 0 == some (lengthAt newDoc 0) &&
      legacy after 904 0 == some (lengthAt manifest 0) &&
      (List.range original.size).all (fun j => legacy before 1 j == legacy after 1 j))
    s!"same old client can read novel objects, preserving {original.size} old line queries"
  let missing := Int.ofNat (original.size + 1)
  let heldOutMissing := Int.ofNat (newDoc.size + 7)
  let rows := [labelRow original originalBlank, labelRow original missing]
  verify (legacy after 1 originalBlank == some 0 && legacy after 1 missing == some 0 &&
      (readAt original originalBlank).isSome && (readAt original missing).isNone)
    s!"actual legacy collision: README.md empty line {originalBlank}, absent line {missing}"
  verify (synthesize probeLength idInt rows [revealInt] [rawPresence] 0 |>.isNone)
    "uninformative original observer does not invent a result"
  let some learned := synthesize probeLength idInt rows [revealInt] [rawPresence] 1
    | throw (IO.userError "no compatible refined interface found")
  verify (learned.fields.length == 1 && bill learned.fields == 2)
    "one informative observation generated and selected"
  let refined := addStatus (addStatus (addStatus after 1 learned original) 22 learned newDoc)
    904 learned manifest
  verify (status refined 22 newBlank == some (1,1) &&
      status refined 22 heldOutMissing == some (0,1))
    s!"held-out Lean README: blank {newBlank} is present, out-of-range {heldOutMissing} is absent"
  let count := original.size + newDoc.size + manifest.size + 3
  let validateFile : Nat → Array String → Bool := fun key xs =>
    (List.range (xs.size + 1)).all fun j =>
      legacy refined key j == legacy after key j &&
      status refined key j == some (if j < xs.size then 1 else 0,1)
  verify (validateFile 1 original && validateFile 22 newDoc && validateFile 904 manifest)
    s!"{count} existing and absent line queries agree with ground truth; legacy unchanged"
  verify ((legacy refined 999 0).isNone && (status refined 999 0).isNone)
    "unknown object is distinct from a registered object with a missing line"

end CGB.GenerativeCausalDomain.V10.FileIngress

def main (args : List String) : IO Unit :=
  match args with
  | [root] => CGB.GenerativeCausalDomain.V10.FileIngress.exercise (System.FilePath.mk root)
  | _ => throw (IO.userError "usage: lake env lean --run reviews/v10_readonly_file_ingress.lean <repository-root>")
