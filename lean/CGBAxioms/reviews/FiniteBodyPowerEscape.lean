import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Order.Filter.AtTopBot.Tendsto

/-! Fixed-width identifiable byte world. A query selects a subset of operations;
its answer is their parity. The composition law, not any operation's effect, is
innate. Only a matched external answer to a singleton can train this organ. -/
namespace CGB.FiniteBodyPowerEscape
open Filter

abbrev World (d : ℕ) := Fin d → Bool
abbrev Memory (d : ℕ) := Fin d → Option Bool

def answer {d : ℕ} (w : World d) (q : List (Fin d)) : Bool :=
  q.foldl (fun bit i => xor bit (w i)) false

def learn {d : ℕ} (s : Memory d) (i : Fin d) (externalBit : Bool) : Memory d :=
  Function.update s i (some externalBit)

/-- The menu contains the singleton probes. Visit them in wire order; after d
    probes the controller is idle (the implementation's cursor saturates). -/
def life {d : ℕ} (w : World d) : ℕ → Memory d
  | 0 => fun _ => none
  | t+1 => if h : t < d then learn (life w t) ⟨t,h⟩ (answer w [⟨t,h⟩]) else life w t

theorem reachable {d : ℕ} (w : World d) (t : ℕ) (j : Fin d) :
    life w t j = if j.val < t then some (w j) else none := by
  induction t with
  | zero => simp [life]
  | succ t ih =>
    by_cases ht : t < d
    · by_cases he : j.val = t
      · have hj : j = ⟨t,ht⟩ := Fin.ext he
        subst j
        simp [life, ht, learn, answer]
      · have hj : j ≠ ⟨t,ht⟩ := fun h => he (congrArg Fin.val h)
        simp only [life, dite_eq_left ht, learn, Function.update_of_ne hj, ih]
        by_cases h : j.val < t <;> simp [h, show (j.val < t+1) ↔ (j.val < t) by omega]
    · have h := j.isLt
      simp [life, ht, ih, show j.val < t by omega, show j.val < t+1 by omega]

/-- Outside the identified coordinates an ordinary byte predictor may supply
    any fallback. Once complete, the structural prediction is independent of it. -/
def decode {d : ℕ} (s : Memory d) (q : List (Fin d)) (fallback : Bool) : Bool :=
  if q.all (fun i => (s i).isSome) then answer (fun i => (s i).getD false) q else fallback

theorem transfer {d : ℕ} (w : World d) (t : ℕ) (h : d ≤ t) (q : List (Fin d)) (fallback : Bool) :
    decode (life w t) q fallback = answer w q := by
  have hs : life w t = fun i => some (w i) := by
    funext i
    rw [reachable, ite_eq_left (Nat.lt_of_lt_of_le i.isLt h)]
  simp [decode, hs]

/-- B charges a worst-case bounded probe + response + update; setup is charged
    separately. Worst-case error vanishes, hence so does every held-out mean. -/
noncomputable def risk {d : ℕ} (w : World d) (t : ℕ) (fallback : List (Fin d) → Bool) : ℝ := by
  classical
  exact if ∀ q, decode (life w t) q (fallback q) = answer w q then 0 else 1

theorem beyond_every_power {d : ℕ} (w : World d) (B setup : ℕ) (hB : 0 < B)
    (fallback : List (Fin d) → Bool) (p : ℝ) :
    Tendsto (fun C : ℕ => (C : ℝ)^p * risk w ((C-setup)/B) fallback) atTop (nhds 0) := by
  apply tendsto_const_nhds.congr'
  filter_upwards [eventually_ge_atTop (setup+d*B)] with C hc
  have ht : d ≤ (C-setup)/B := (Nat.le_div_iff_mul_le hB).2 (by omega)
  simp [risk, transfer w _ ht]

/-- An unobserved generator is not identifiable by all the other probes. -/
theorem blind_spot {d : ℕ} (i : Fin d) : ∃ v w : World d,
    (∀ j ≠ i, answer v [j] = answer w [j]) ∧ answer v [i] ≠ answer w [i] := by
  refine ⟨fun _ => false, Function.update (fun _ => false) i true, ?_, ?_⟩
  · intro j hj; simp [answer, Function.update_of_ne hj]
  · simp [answer]

/-- For an unrestricted lookup world on the same 2^d menus, any unobserved
    combination can have opposite answers in two observationally equal worlds. -/
theorem independent_table_obstruction {d : ℕ} (seen : Finset (Finset (Fin d)))
    (q : Finset (Fin d)) (unseen : q ∉ seen) :
    ∃ a b : Finset (Fin d) → Bool, (∀ x ∈ seen, a x = b x) ∧ a q ≠ b q := by
  refine ⟨fun _ => false, Function.update (fun _ => false) q true, ?_, ?_⟩
  · intro x hx
    have h : x ≠ q := fun eq => unseen (eq ▸ hx)
    simp [Function.update_of_ne h]
  · simp

/-- Distinct input combinations, not distinct operations. -/
theorem menu_size (d : ℕ) : Fintype.card (Finset (Fin d)) = 2^d := by simp

/-- A same-world separation: besides the prompt singleton probes above, the
    menu permits passive reading. Conditional on not yet seeing a useful
    example, passive contact t reveals the hidden bit with probability 1/(t+2).
    Silence carries no information about the balanced bit. These are WORLD
    exposure conditions, not claims about natural text or the checkpoint. -/
noncomputable def passiveSurvival : ℕ → ℝ
  | 0 => 1
  | t+1 => passiveSurvival t * (1 - 1 / ((t:ℝ)+2))

theorem passive_survival_exact (t : ℕ) : passiveSurvival t = 1 / ((t:ℝ)+1) := by
  induction t with
  | zero => simp [passiveSurvival]
  | succ t ih =>
    simp only [passiveSurvival, ih, Nat.cast_succ]
    field_simp
    ring

/-- With a fair unknown bit either fallback prediction errs in exactly one
    world while it remains unseen. After revelation it can be read perfectly. -/
theorem passive_power_one (t : ℕ) (guess : Bool) :
    passiveSurvival t * (((if guess = false then 0 else 1 : ℝ) +
      (if guess = true then 0 else 1 : ℝ)) / 2) = 1/(2*((t:ℝ)+1)) := by
  rw [passive_survival_exact]
  cases guess <;> simp

#print axioms beyond_every_power
end CGB.FiniteBodyPowerEscape
