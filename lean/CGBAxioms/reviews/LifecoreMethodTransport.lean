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

/-- Factoring out a rising factorial transports the signed recurrence.
    Here r is the old weight, u and v adjacent normalized coefficients. -/
theorem factorRow (r n k u v : Int) :
    r * (n+k) * (u - (k+1)*v) =
      (n+k)*(r*u) - (k+1)*(r*(n+k)*v) := by
  simp only [Int.mul_sub, Int.mul_assoc, Int.mul_comm, Int.mul_left_comm]

/-- No paid judgment can pay for itself if even the pointwise upper
    envelope on its public support is below formation plus governance. -/
theorem screen (xs : List Nat) (upper rent emit judge : Nat)
    (c : ∀ x ∈ xs, x ≤ upper) (h : upper ≤ rent + emit + judge) :
    xs.sum ≤ xs.length * (rent + emit + judge) := by
  induction xs with
  | nil => simp
  | cons y ys ih =>
    have hh := Nat.le_trans (c y (by simp)) h
    have ht := ih (by intro x hx; exact c x (by simp [hx]))
    simp only [List.sum_cons, List.length_cons, Nat.succ_mul]
    omega

/-- A single prefix may end here or repeat. A strictly positive
    publication fee prevents uniform ex-post dominance on both worlds. -/
theorem ambiguousEnd (pay : Bool) (fee saved : Nat)
    (cost : 0 < fee) (gain : fee < saved) :
    (if pay then fee else 0) > 0 ∨
    (if pay then fee else saved) > fee := by
  cases pay <;> simp [cost, gain]

/-- Costs for two histories and two implementations, in common units
    (probability weights may already be included). Both rows are for the
    same required public result. A carrier that cannot tell the histories
    apart must pick a single column. -/
theorem split_surplus (a b c d fee : Int) (left : a ≤ b) (right : d ≤ c) :
    min (a+c) (b+d) - (min a b + min c d + fee) =
      min (b-a) (c-d) - fee := by
  omega

theorem profitable_split_iff (a b c d fee : Int) (left : a ≤ b) (right : d ≤ c) :
    min a b + min c d + fee < min (a+c) (b+d) ↔
      fee < b-a ∧ fee < c-d := by
  omega

theorem common_winner (a b c d fee : Int) (left : a ≤ b) (right : c ≤ d)
    (cost : 0 ≤ fee) :
    min (a+c) (b+d) ≤ min a b + min c d + fee := by
  omega

/-- Strict positive surplus entails a separation in every deterministic
    representation that realizes it. No vector dimension is assumed. -/
theorem carrier_separates {H R : Type} (encode : H → R) (choose : R → Bool)
    (x y : H) (a b c d fee : Int) (cost : 0 ≤ fee)
    (better : (if choose (encode x) then a else b) +
              (if choose (encode y) then c else d) + fee < min (a+c) (b+d)) :
    encode x ≠ encode y := by
  intro eq
  rw [eq] at better
  cases h : choose (encode y) <;> simp [h] at better <;> omega

/-- If the observed dynamics factor through a projection, no continuation
    in this action family can distinguish its fibres. Wallet and other
    observations must be included if the claimed scope mentions them. -/
theorem invisible_residual (g : A → X → X) (h : A → Y → Y)
    (read : X → Y) (comm : ∀ a x, read (g a x) = h a (read x))
    (p : List A) (x y : X) (same : read x = read y) :
    read (run g p x) = read (run g p y) := by
  rw [transport g h read comm, transport g h read comm, same]

/-- Same prefix, different future demands. Splitting at the first
    different atom retains each full counterfactual, including its suffix. -/
theorem paid_fork (g : A → X → X) (x : X) (pre left right : List A) :
    (run g (pre ++ left) x, run g (pre ++ right) x) =
    (run g left (run g pre x), run g right (run g pre x)) := by
  rw [splice, splice]
  rfl

/-- Each successful comparison replaces a packet costing at least
    one unit. Failed comparisons separate distinct unordered pairs.
    Given that injection and the first-row duplicates, the entire suffix
    needs only a single pair reserve, independent of its length. -/
theorem fork_escrow (pairs misses firstFee duplicates laterHits laterSaved : Nat)
    (separated : misses ≤ pairs) (headers : laterHits ≤ laterSaved)
    (positive : 1 ≤ firstFee) (funded : pairs ≤ duplicates * (firstFee - 1)) :
    duplicates * (firstFee - 1) - pairs + misses + duplicates + laterHits ≤
      duplicates * firstFee + laterSaved := by
  have h : duplicates * firstFee = duplicates * (firstFee - 1) + duplicates := by
    rw [← Nat.mul_succ, Nat.succ_eq_add_one, Nat.sub_add_cancel positive]
  omega

/-- A learned quotient acts on a later conflict relation. A child need
    separate only the unresolved pairs inside its parent's fibres. -/
def unresolved (bad : X → X → Prop) (q : X → A) (x y : X) : Prop :=
  bad x y ∧ q x = q y

theorem refine_residual (bad : X → X → Prop) (q : X → A) (r : A → X → Y) :
    unresolved bad (fun x => (q x, r (q x) x)) =
    unresolved (unresolved bad q) (fun x => r (q x) x) := by
  funext x y
  apply propext
  simp only [unresolved, Prod.mk.injEq, and_assoc]

/-- A decision with a shared public read cannot meet two opposed
    obligations. No claim that past outcomes determine future outcomes. -/
theorem missed_pair (q : X → A) (ok : X → Y → Prop) (x y : X)
    (same : q x = q y) (opposed : ∀ a, ok x a → ¬ ok y a) :
    ¬ ∃ decide : A → Y, ok x (decide (q x)) ∧ ok y (decide (q y)) := by
  rintro ⟨decide, hx, hy⟩
  rw [same] at hx
  exact opposed _ hx hy

end MengLi.MethodTransport
