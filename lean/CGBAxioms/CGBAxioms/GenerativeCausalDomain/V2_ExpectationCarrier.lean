import CGBAxioms.GenerativeCausalDomain.V2_OrderedRecursionBridge

/-! Candidate: the continuation/expectation carrier J of Vákár–Kammar–Staton
(2019), §4, using the already constructed ωQBS exponentials. W is an arbitrary
response object here; statistical T requires W = extended nonnegative reals and
restriction to the ω-closed randomizable expectation subobject. J alone is NOT T,
not necessarily commutative, and not a model of normalized probability. -/
noncomputable section
namespace CGB.GenerativeCausalDomain
open OmegaCompletePartialOrder

namespace ExpectationCarrier

abbrev testSpace {X W : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder W]
    (oX : OmegaQBS X) (oW : OmegaQBS W) := OmegaQBS.exp oX oW

abbrev J {X W : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder W]
    (oX : OmegaQBS X) (oW : OmegaQBS W) := OmegaQBS.exp (testSpace oX oW) oW

/-- Dirac/continuation unit as an actual ωQBS morphism, by currying evaluation
with swapped arguments. -/
def unit {X W : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder W]
    (oX : OmegaQBS X) (oW : OmegaQBS W) : OmegaQBSHom oX (J oX oW) :=
  let f := OmegaQBS.omegaQbsFst oX (testSpace oX oW)
  let g := OmegaQBS.omegaQbsSnd oX (testSpace oX oW)
  (OmegaQBS.omegaQbsCurryEquiv oX (testSpace oX oW) oW)
    ((OmegaQBS.omegaQbsEval oX oW).comp (OmegaQBS.omegaQbsPair g f))

/-- Transpose a Kleisli arrow to its action on test functions. -/
def testPull {X Y W : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    [OmegaCompletePartialOrder W] {oX : OmegaQBS X} {oY : OmegaQBS Y}
    {oW : OmegaQBS W} (k : OmegaQBSHom oX (J oY oW)) :
    OmegaQBSHom (testSpace oY oW) (testSpace oX oW) :=
  let fst := OmegaQBS.omegaQbsFst (testSpace oY oW) oX
  let snd := OmegaQBS.omegaQbsSnd (testSpace oY oW) oX
  (OmegaQBS.omegaQbsCurryEquiv (testSpace oY oW) oX oW)
    ((OmegaQBS.omegaQbsEval (testSpace oY oW) oW).comp
      (OmegaQBS.omegaQbsPair (k.comp snd) fst))

/-- Kleisli extension of an arbitrary continuation arrow, constructed using
precomposition on the internal hom. -/
def extend {X Y W : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    [OmegaCompletePartialOrder W] {oX : OmegaQBS X} {oY : OmegaQBS Y}
    {oW : OmegaQBS W} (k : OmegaQBSHom oX (J oY oW)) :
    OmegaQBSHom (J oX oW) (J oY oW) :=
  OmegaSemanticEP.sandwich (testPull k) (OmegaQBSHom.id oW)

 theorem unit_eval {X W : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder W]
    (oX : OmegaQBS X) (oW : OmegaQBS W) (x : X) (h : OmegaQBSHom oX oW) :
    ((unit oX oW).toHom x).toHom h = h.toHom x := rfl

 theorem testPull_eval {X Y W : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    [OmegaCompletePartialOrder W] {oX : OmegaQBS X} {oY : OmegaQBS Y}
    {oW : OmegaQBS W} (k : OmegaQBSHom oX (J oY oW))
    (h : OmegaQBSHom oY oW) (x : X) :
    ((testPull k).toHom h).toHom x = (k.toHom x).toHom h := rfl

 theorem extend_left {X Y W : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    [OmegaCompletePartialOrder W] {oX : OmegaQBS X} {oY : OmegaQBS Y}
    {oW : OmegaQBS W} (k : OmegaQBSHom oX (J oY oW)) :
    (extend k).comp (unit oX oW) = k := by
  apply OmegaQBSHom.ext
  intro x
  apply OmegaQBSHom.ext
  intro h
  rfl

 theorem extend_right {X W : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder W]
    (oX : OmegaQBS X) (oW : OmegaQBS W) :
    extend (unit oX oW) = OmegaQBSHom.id (J oX oW) := by
  apply OmegaQBSHom.ext
  intro p
  apply OmegaQBSHom.ext
  intro h
  change p.toHom ((testPull (unit oX oW)).toHom h) = p.toHom h
  apply congrArg (fun u => p.toHom u)
  apply OmegaQBSHom.ext
  intro x
  rfl

 theorem extend_assoc {X Y Z W : Type*} [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder Y]
    [OmegaCompletePartialOrder Z] [OmegaCompletePartialOrder W]
    {oX : OmegaQBS X} {oY : OmegaQBS Y} {oZ : OmegaQBS Z} {oW : OmegaQBS W}
    (f : OmegaQBSHom oX (J oY oW)) (g : OmegaQBSHom oY (J oZ oW)) :
    (extend g).comp (extend f) = extend ((extend g).comp f) := by
  apply OmegaQBSHom.ext
  intro p
  apply OmegaQBSHom.ext
  intro h
  change p.toHom ((testPull f).toHom ((testPull g).toHom h)) =
    p.toHom ((testPull ((extend g).comp f)).toHom h)
  apply congrArg (fun u => p.toHom u)
  apply OmegaQBSHom.ext
  intro x
  rfl

/-- An arbitrary continuation computation is not automatically a probability.
Boolean exists and forall give a direct order-of-evaluation counterexample.
This is a carrier-level witness, not an assertion about the statistical submonad. -/
def boolExists (h : Bool → Bool) : Bool := h false || h true

def boolForall (h : Bool → Bool) : Bool := h false && h true

 theorem unrestricted_continuations_noncommute :
    boolExists (fun x => boolForall (fun y => !(xor x y))) ≠
      boolForall (fun y => boolExists (fun x => !(xor x y))) := by decide

end ExpectationCarrier
end CGB.GenerativeCausalDomain
