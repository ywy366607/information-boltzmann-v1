import CGBAxioms.GenerativeCausalDomain.Core
import Mathlib.Data.Nat.Log

/-!
# Block B: Structural Time Compression & Information Capacity Bounds (`T5`, `B11`, `B12`)

Proves:
* Non-commutative finite-ring affine dynamics `T_{a,b}(x) = (a*x + b) % m` form a closed
  finite-parameter representation preserved under composition;
* Binary repeated squaring computes `n`-step evolution `(T.eval)^[n]` in `O(log n)`
  algebraic compositions (`powCost n ≤ 2 * Nat.log 2 n + 2`), generalized to arbitrary
  semiconjugate representation homomorphisms `ρ ∘ Φ = act m ∘ ρ`;
* Syntactic doubling without algebraic compression costs `2^k` (`B11`);
* Independent XOR parity requires reading all `n` input bits (`B12`) and finite state `S`
  with `|S| < 2^n` cannot injectively represent arbitrary `n`-bit worlds (`B12`).
-/

namespace CGB.GenerativeCausalDomain

/-- Modular affine transformation `T_{a,b}(x) = (a * x + b) % m`. -/
structure AffineMod (m : ℕ) where
  /-- Multiplicative slope modulo `m`. -/
  a : ℕ
  /-- Additive shift modulo `m`. -/
  b : ℕ
  deriving DecidableEq

namespace AffineMod

/-- Evaluates modular affine transition on `x : ℕ`. -/
def eval {m : ℕ} (T : AffineMod m) (x : ℕ) : ℕ :=
  (T.a * x + T.b) % m

/-- Views modular affine transition as a deterministic `CausalProcess ℕ ℕ Unit`. -/
def toCausalProcess {m : ℕ} (T : AffineMod m) : CausalProcess ℕ ℕ Unit where
  eval x _ := T.eval x

/-- Identity affine transformation `x ↦ x % m`. -/
def id (m : ℕ) : AffineMod m :=
  ⟨1 % m, 0⟩

/-- Closed composition `(T₂ ∘ T₁)(x) = T₂(T₁(x))` using only two modulo-`m` parameters. -/
def comp {m : ℕ} (T₂ T₁ : AffineMod m) : AffineMod m :=
  ⟨(T₂.a * T₁.a) % m, (T₂.a * T₁.b + T₂.b) % m⟩

/-- Identity affine map evaluates to `x % m`. -/
theorem eval_id (m x : ℕ) : (AffineMod.id m).eval x = x % m := by
  simp [AffineMod.id, AffineMod.eval]

/-- Algebraic composition matches sequential state evaluation on arbitrary `x : ℕ`. -/
theorem eval_comp {m : ℕ} (T₂ T₁ : AffineMod m) (x : ℕ) :
    (T₂.comp T₁).eval x = T₂.eval (T₁.eval x) := by
  unfold AffineMod.comp AffineMod.eval
  change ((T₂.a * T₁.a) % m * x + (T₂.a * T₁.b + T₂.b) % m) % m =
    (T₂.a * ((T₁.a * x + T₁.b) % m) + T₂.b) % m
  have hL : (T₂.a * T₁.a) % m * x + (T₂.a * T₁.b + T₂.b) % m ≡
      T₂.a * T₁.a * x + (T₂.a * T₁.b + T₂.b) [MOD m] :=
    ((Nat.mod_modEq (T₂.a * T₁.a) m).mul_right x).add (Nat.mod_modEq (T₂.a * T₁.b + T₂.b) m)
  have hEq : T₂.a * T₁.a * x + (T₂.a * T₁.b + T₂.b) =
      T₂.a * (T₁.a * x + T₁.b) + T₂.b := by ring
  have hR : T₂.a * (T₁.a * x + T₁.b) + T₂.b ≡
      T₂.a * ((T₁.a * x + T₁.b) % m) + T₂.b [MOD m] :=
    (Nat.ModEq.mul_left T₂.a (Nat.mod_modEq (T₁.a * x + T₁.b) m).symm).add_right T₂.b
  exact (hEq ▸ hL).trans hR

/-- Modular affine composition is genuinely non-commutative (`m = 3` witness). -/
theorem affine_noncomm :
    let T₁ : AffineMod 3 := ⟨2, 0⟩
    let T₂ : AffineMod 3 := ⟨1, 1⟩
    T₁.comp T₂ ≠ T₂.comp T₁ := by
  decide

end AffineMod

/-- Binary repeated squaring in an arbitrary operator type `M`. -/
def monoidPow {M : Type*} (op : M → M → M) (one : M) (m : M) (n : ℕ) : M :=
  if n = 0 then one
  else
    let half := monoidPow op one m (n / 2)
    let sq := op half half
    if n % 2 = 0 then sq else op m sq
termination_by n

/-- Exact count of binary operator compositions performed by `monoidPow`. -/
def powCost (n : ℕ) : ℕ :=
  if n = 0 then 0
  else if n % 2 = 0 then powCost (n / 2) + 1 else powCost (n / 2) + 2
termination_by n

/-- Repeated squaring executes `n`-step power in `≤ 2 * Nat.log 2 n + 2` compositions. -/
theorem powCost_le_log (n : ℕ) : powCost n ≤ 2 * Nat.log 2 n + 2 := by
  by_cases hn : n = 0
  · subst hn
    simp [powCost]
  · have hstep : powCost n ≤ powCost (n / 2) + 2 := by
      conv_lhs => rw [powCost]
      simp [hn]
      split_ifs <;> omega
    rcases Nat.lt_or_ge n 2 with hsmall | hbig
    · have hn1 : n = 1 := by omega
      subst hn1
      have h0 : powCost 0 = 0 := by rw [powCost]; simp
      have h1 : powCost 1 = 2 := by
        conv_lhs => rw [powCost]
        simp [h0]
      omega
    · have hlt : n / 2 < n := Nat.div_lt_self (Nat.pos_of_ne_zero hn) (by decide)
      have ih := powCost_le_log (n / 2)
      have hlog : Nat.log 2 n = Nat.log 2 (n / 2) + 1 :=
        Nat.log_of_one_lt_of_le (by decide) hbig
      rw [hlog]
      omega
termination_by n

/-- Soundness of repeated squaring under any compatible action `act : M → Z → Z`. -/
theorem monoidPow_act {M Z : Type*} (op : M → M → M) (one : M) (act : M → Z → Z)
    (h_one : ∀ z, act one z = z) (h_op : ∀ u v z, act (op u v) z = act u (act v z))
    (m : M) (n : ℕ) (z : Z) : act (monoidPow op one m n) z = (act m)^[n] z := by
  by_cases hn : n = 0
  · subst hn
    rw [monoidPow]
    simp [h_one]
  · have hlt : n / 2 < n := Nat.div_lt_self (Nat.pos_of_ne_zero hn) (by decide)
    have ih := monoidPow_act op one act h_one h_op m (n / 2)
    conv_lhs => rw [monoidPow]
    simp only [hn, ↓reduceIte]
    split_ifs with hev
    · rw [h_op, ih, ih, ← Function.iterate_add_apply]
      have hdiv : n / 2 + n / 2 = n := by omega
      rw [hdiv]
    · rw [h_op, h_op, ih, ih, ← Function.iterate_add_apply,
        ← Function.iterate_succ_apply' (act m)]
      have hdiv : (n / 2 + n / 2).succ = n := by omega
      rw [hdiv]
termination_by n

/-- General structural time-compression theorem via representation homomorphism `ρ ∘ Φ = act m ∘ ρ`:
`n`-step world evolution reduces to `≤ 2 * Nat.log 2 n + 2` algebraic compositions. -/
theorem homomorphism_time_collapse {X Z M : Type*} (Φ : X → X) (ρ : X → Z)
    (op : M → M → M) (one : M) (act : M → Z → Z) (m : M)
    (h_one : ∀ z, act one z = z) (h_op : ∀ u v z, act (op u v) z = act u (act v z))
    (h_conj : ∀ x, ρ (Φ x) = act m (ρ x)) (n : ℕ) (x : X) :
    ρ (Φ^[n] x) = act (monoidPow op one m n) (ρ x) ∧ powCost n ≤ 2 * Nat.log 2 n + 2 := by
  refine ⟨?_, powCost_le_log n⟩
  rw [monoidPow_act op one act h_one h_op]
  induction n generalizing x with
  | zero => rfl
  | succ k ih =>
      rw [Function.iterate_succ_apply', Function.iterate_succ_apply', h_conj, ih]

/-- Repeated-squaring operator for modular affine dynamics. -/
def affinePow (m : ℕ) (T : AffineMod m) (n : ℕ) : AffineMod m :=
  monoidPow AffineMod.comp (AffineMod.id m) T n

/-- Modular affine dynamics evaluates `n`-step trajectories on `Fin m` in `O(log n)` steps. -/
theorem affinePow_sound {m : ℕ} (hm : 0 < m) (T : AffineMod m) (n : ℕ) (x : Fin m) :
    (affinePow m T n).eval x.val = (T.eval)^[n] x.val ∧ powCost n ≤ 2 * Nat.log 2 n + 2 := by
  let step : AffineMod m → Fin m → Fin m := fun U y => ⟨U.eval y.val, Nat.mod_lt _ hm⟩
  have h_one : ∀ y : Fin m, step (AffineMod.id m) y = y := by
    intro y
    ext
    simp [step, AffineMod.eval_id, Nat.mod_eq_of_lt y.isLt]
  have h_op : ∀ U V y, step (U.comp V) y = step U (step V y) := by
    intro U V y
    ext
    simp [step, AffineMod.eval_comp]
  have hact := monoidPow_act AffineMod.comp (AffineMod.id m) step h_one h_op T n x
  have hval : ∀ k : ℕ, ((step T)^[k] x).val = (T.eval)^[k] x.val := by
    intro k
    induction k with
    | zero => rfl
    | succ k ih =>
        rw [Function.iterate_succ_apply', Function.iterate_succ_apply', ← ih]
  refine ⟨?_, powCost_le_log n⟩
  rw [← hval n, ← congrArg Fin.val hact]
  rfl

/-- Cost of naive unclosed syntactic doubling `C(k + 1) = 2 * C(k)`. -/
def naiveDoublingCost : ℕ → ℕ
  | 0 => 1
  | k + 1 => 2 * naiveDoublingCost k

/-- `B11`: syntactic closure without representation closure gives exponential cost `2^k`. -/
theorem naive_doubling_cost_exponential (k : ℕ) : naiveDoublingCost k = 2 ^ k := by
  induction k with
  | zero => rfl
  | succ k ih => simp [naiveDoublingCost, ih, Nat.pow_succ, Nat.mul_comm]

/-- Parity of `n` independent Booleans via modular sum over `Fin n`. -/
def parityBool {n : ℕ} (b : Fin n → Bool) : Bool :=
  decide ((∑ i : Fin n, if b i then (1 : ℕ) else 0) % 2 = 1)

/-- Single-bit flip helper at coordinate `i₀`. -/
def flipBit {n : ℕ} (i₀ : Fin n) (b : Fin n → Bool) : Fin n → Bool :=
  fun i => if i = i₀ then !(b i₀) else b i

private theorem parityBool_flipBit {n : ℕ} (i₀ : Fin n) (b : Fin n → Bool) :
    parityBool (flipBit i₀ b) = !(parityBool b) := by
  unfold parityBool
  let f : Fin n → ℕ := fun i => if b i then 1 else 0
  let g : Fin n → ℕ := fun i => if flipBit i₀ b i then 1 else 0
  have hrest : ∀ i ∈ Finset.univ.erase i₀, g i = f i := by
    intro i hi
    have hne : i ≠ i₀ := (Finset.mem_erase.mp hi).1
    simp [g, f, flipBit, hne]
  have hsum_f : (∑ i : Fin n, f i) = f i₀ + ∑ i ∈ Finset.univ.erase i₀, f i :=
    (Finset.add_sum_erase Finset.univ f (Finset.mem_univ i₀)).symm
  have hsum_g : (∑ i : Fin n, g i) = g i₀ + ∑ i ∈ Finset.univ.erase i₀, g i :=
    (Finset.add_sum_erase Finset.univ g (Finset.mem_univ i₀)).symm
  have hcong : (∑ i ∈ Finset.univ.erase i₀, g i) = ∑ i ∈ Finset.univ.erase i₀, f i :=
    Finset.sum_congr rfl hrest
  change decide ((∑ i : Fin n, g i) % 2 = 1) = !decide ((∑ i : Fin n, f i) % 2 = 1)
  rw [hsum_g, hsum_f, hcong]
  have hgi₀ : g i₀ = if !(b i₀) then 1 else 0 := by simp [g, flipBit]
  have hfi₀ : f i₀ = if b i₀ then 1 else 0 := rfl
  rw [hgi₀, hfi₀]
  have hs : (∑ i ∈ Finset.univ.erase i₀, f i) % 2 = 0 ∨
      (∑ i ∈ Finset.univ.erase i₀, f i) % 2 = 1 := by omega
  rcases Bool.eq_false_or_eq_true (b i₀) with hb | hb <;> rcases hs with hs0 | hs1
  · simp [hb, Nat.add_mod, hs0]
  · simp [hb, Nat.add_mod, hs1]
  · simp [hb, Nat.add_mod, hs0]
  · simp [hb, Nat.add_mod, hs1]

/-- `B12`: any algorithm inspecting strictly fewer than `n` coordinates errs on XOR parity. -/
theorem xor_parity_read_lower_bound {n : ℕ} (alg : (Fin n → Bool) → Bool)
    (S : Finset (Fin n)) (hcard : S.card < n)
    (h_only_S : ∀ b₁ b₂ : Fin n → Bool, (∀ i ∈ S, b₁ i = b₂ i) → alg b₁ = alg b₂) :
    ∃ b : Fin n → Bool, alg b ≠ parityBool b := by
  have hex : ∃ i₀ : Fin n, i₀ ∉ S := by
    by_contra hnone
    push Not at hnone
    have hsub : (Finset.univ : Finset (Fin n)) ⊆ S := fun i _ => hnone i
    have hle : (Finset.univ : Finset (Fin n)).card ≤ S.card := Finset.card_le_card hsub
    rw [Finset.card_fin] at hle
    omega
  rcases hex with ⟨i₀, hi₀⟩
  let b₀ : Fin n → Bool := fun _ => false
  let b₁ : Fin n → Bool := flipBit i₀ b₀
  have h_agree : ∀ i ∈ S, b₀ i = b₁ i := by
    intro i hi
    have hne : i ≠ i₀ := fun heq => hi₀ (heq ▸ hi)
    simp [b₁, flipBit, hne]
  have halg : alg b₀ = alg b₁ := h_only_S b₀ b₁ h_agree
  have hpar : parityBool b₁ = !(parityBool b₀) := parityBool_flipBit i₀ b₀
  by_cases h0 : alg b₀ = parityBool b₀
  · refine ⟨b₁, ?_⟩
    rw [← halg, h0, hpar]
    cases parityBool b₀ <;> decide
  · exact ⟨b₀, h0⟩

/-- `B12`: finite state `S` with `< 2^n` distinguishable states cannot injectively encode
arbitrary `n` independent Boolean facts. -/
theorem finite_state_capacity_bound {S : Type*} [Fintype S] (n : ℕ)
    (hcap : Fintype.card S < 2 ^ n) (enc : (Fin n → Bool) → S) :
    ¬ Function.Injective enc := by
  intro hinj
  have hle : Fintype.card (Fin n → Bool) ≤ Fintype.card S := Fintype.card_le_of_injective enc hinj
  rw [Fintype.card_fun, Fintype.card_bool, Fintype.card_fin] at hle
  omega

end CGB.GenerativeCausalDomain
