import Std

/- A finite semantic interface for V8 change, V9 term transport and V10
   migration. The executable residual compiler instantiates a word over
   certified directions. No claim about inferring primitives or prices. -/
namespace MengLi.MethodTransport

variable {A X Y Z : Type}

def run (gen : A → X → X) (word : List A) (arg : X) : X :=
  word.foldl (fun x a => gen a x) arg

theorem splice (g : A → X → X) (p q : List A) :
    run g (p ++ q) = (run g q) ∘ (run g p) := by
  funext x
  simp [run, List.foldl_append]

/-- One generator-level commuting square transports all its products,
    including products used as the input of another generator. -/
theorem transport (g : A → X → X) (h : A → Y → Y) (f : X → Y)
    (localLaw : ∀ a x, f (g a x) = h a (f x)) (p : List A) (x : X) :
    f (run g p x) = run h p (f x) := by
  induction p generalizing x with
  | nil => rfl
  | cons a rest ih =>
    change f (run g rest (g a x)) = run h rest (h a (f x))
    rw [ih, localLaw]

theorem successive (g : A → X → X) (h : A → Y → Y) (k : A → Z → Z)
    (f : X → Y) (u : Y → Z)
    (fg : ∀ a x, f (g a x) = h a (f x))
    (uh : ∀ a y, u (h a y) = k a (u y)) (p : List A) (x : X) :
    (u ∘ f) (run g p x) = run k p ((u ∘ f) x) :=
  transport g k (u ∘ f) (by intro a t; simp [fg, uh]) p x

/-- The generator can be recovered from the subleading coefficient law.
    Leading coefficient 1, one fixed direction, left-normal differential
    composition. The caller must justify this recurrence for its carrier. -/
theorem subleading (c : Int) (s : Nat → Int) (start : s 0 = 0)
    (step : ∀ n, s (n+1) = s n + c) (n : Nat) :
    s n = (n : Int) * c := by
  induction n with
  | zero => simp [start]
  | succ n ih => rw [step, ih]; simp [Int.add_mul]

theorem recover (c : Int) (s : Nat → Int) (start : s 0 = 0)
    (step : ∀ n, s (n+1) = s n + c) (n : Nat) :
    s (n+1) / ((n+1 : Nat) : Int) = c := by
  rw [subleading c s start step, Int.mul_comm]
  exact Int.mul_ediv_cancel _ (by omega)

end MengLi.MethodTransport
