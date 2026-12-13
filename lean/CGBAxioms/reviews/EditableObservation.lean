import Mathlib.Algebra.Module.Submodule.Ker
import Mathlib.Tactic.Abel
import CGBAxioms.GenerativeCausalDomain.V2_ChangeRecursionBridge

/-! Pullback along an action, a marked transport or a structural edit. The
entrance type can already be restricted to the reachable part. For positive
linear quotients use the *joint*, not just normalised, successor readings. -/

namespace CGB.EditableObservation

variable {X A U S : Type*} {Y : A → Type*}

/-- All promised uses of a state, including proposed changes of its own law.
Use a failure result in a successor type when legality varies with the source. -/
def joint (read : X → U) (use : (a : A) → X → Y a) (x : X) :
    U × ((a : A) → Y a) := (read x, fun a => use a x)

/-- Any other faithful implementation must distinguish this pair too. -/
theorem coarsest (read : X → U) (use : (a : A) → X → Y a) (q : X → S) :
    (∀ x y, q x = q y → joint read use x = joint read use y) ↔
    ((∀ x y, q x = q y → read x = read y) ∧
     (∀ a x y, q x = q y → use a x = use a y)) := by
  constructor
  · intro h
    exact ⟨fun x y e => congrArg Prod.fst (h x y e),
      fun a x y e => congrArg (fun p => p.2 a) (h x y e)⟩
  · rintro ⟨h, k⟩ x y e
    exact Prod.ext (h x y e) (funext fun a => k a x y e)

/-- A particular edit or continuable observation witnesses why a merge fails. -/
theorem no_decoder (q : X → S) (use : (a : A) → X → Y a)
    (a : A) {x y : X} (same : q x = q y) (split : use a x ≠ use a y) :
    ¬ ∃ f : S → Y a, ∀ z, f (q z) = use a z := by
  rintro ⟨f, h⟩
  exact split ((h x).symm.trans ((congrArg f same).trans (h y)))

section Linear
variable {K V W Z : Type*} [Field K]
  [AddCommGroup V] [Module K V] [AddCommGroup W] [Module K W]
  [AddCommGroup Z] [Module K Z]

/-- Exact factorisation on the image of reachable input rows. The reachable
map r need not be invertible. u includes the change of body followed by any
protected readout of the changed body. -/
theorem reachable_transport {H : Type*} [AddCommGroup H] [Module K H]
    (r : H →ₗ[K] V) (q : V →ₗ[K] W) (u : V →ₗ[K] Z) :
    (∀ x y, q (r x) = q (r y) → u (r x) = u (r y)) ↔
      LinearMap.ker (q.comp r) ≤ LinearMap.ker (u.comp r) := by
  constructor
  · intro h x hx
    have eq : q (r x) = 0 := LinearMap.mem_ker.mp hx
    have H := h x 0 (by simpa using eq)
    exact LinearMap.mem_ker.mpr (by simpa using H)
  · intro h x y eq
    have hk : x - y ∈ LinearMap.ker (q.comp r) :=
      LinearMap.mem_ker.mpr (by simp [eq])
    simpa [sub_eq_zero] using LinearMap.mem_ker.mp (h hk)

end Linear
/-- Two exact squares paste across changing source and target types. -/
theorem square_comp {X₀ X₁ X₂ W₀ W₁ W₂ : Type*}
    (q₀ : X₀ → W₀) (q₁ : X₁ → W₁) (q₂ : X₂ → W₂)
    (f₁ : X₀ → X₁) (f₂ : X₁ → X₂) (g₁ : W₀ → W₁) (g₂ : W₁ → W₂)
    (h₁ : ∀ x, q₁ (f₁ x) = g₁ (q₀ x))
    (h₂ : ∀ x, q₂ (f₂ x) = g₂ (q₁ x)) (x : X₀) :
    q₂ (f₂ (f₁ x)) = g₂ (g₁ (q₀ x)) := by
  rw [h₂, h₁]

section Transport
open CGB.GenerativeCausalDomain

variable {I : Type*} {V W : I → Type*} {R : Type*} [AddCommGroup R]

/-- A V2 typed path with a source run and a comparison run. The path
encodes which continuations are available on both sides. -/
abbrev PairedPath (V W : I → Type*) :=
  TypedEditPath (fun i j => (V i → V j) × (W i → W j))

namespace PairedPath

/-- Run the source path from the actual initial state. -/
def source {i j : I} : PairedPath V W i j → V i → V j
  | .nil _, x => x
  | .cons e tail, x => source tail (e.1 x)

/-- Compose the destination path, including non-linear conditional reads. -/
def destination {i j : I} : PairedPath V W i j → W i → W j
  | .nil _, y => y
  | .cons e tail, y => destination tail (e.2 y)

/-- Probe each local defect on the actual source prefix, pulling the terminal
readout back along the corresponding destination suffix. -/
def suffixDefects (q : ∀ i, V i → W i) {i j : I} :
    PairedPath V W i j → (W j → R) → V i → List R
  | .nil _, _, _ => []
  | .cons e tail, read, x =>
      (read (destination tail (q _ (e.1 x))) - read (destination tail (e.2 (q _ x)))) ::
        suffixDefects q tail read (e.1 x)

/-- Use the V2 finite-change convention: subtract after the suffix and
readout, so neither a state space nor its transports need to be linear. -/
theorem read_difference (q : ∀ i, V i → W i) {i j : I} (p : PairedPath V W i j)
    (read : W j → R) (x : V i) :
    read (q j (source p x)) - read (destination p (q i x)) =
      (suffixDefects q p read x).sum := by
  induction p with
  | nil => simp [source, destination, suffixDefects]
  | cons e tail ih =>
    simp only [source, destination, suffixDefects, List.sum_cons]
    rw [← ih read (e.1 x)]
    abel

/-- A terminal observation is preserved precisely when the propagated defects
cancel in that observation. Taking the identity readout tests the whole state. -/
theorem read_preserved_iff (q : ∀ i, V i → W i) {i j : I} (p : PairedPath V W i j)
    (read : W j → R) (x : V i) :
    read (q j (source p x)) = read (destination p (q i x)) ↔
      (suffixDefects q p read x).sum = 0 := by
  rw [← read_difference]
  exact sub_eq_zero.symm

end PairedPath
end Transport

end CGB.EditableObservation
