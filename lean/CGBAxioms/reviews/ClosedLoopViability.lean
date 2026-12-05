import Std

namespace MengLi.ClosedLoopViability

-- Signed fixed-point readout relative to a versioned functional anchor.
-- d is the predicted effect of the *executed* write on this readout.
def Band (lo hi y : Int) : Prop := lo ≤ y ∧ y ≤ hi

theorem robust_write_iff (lo hi y d err : Int) (he : 0 ≤ err) :
    (∀ w : Int, -err ≤ w → w ≤ err → Band lo hi (y + d + w)) ↔
    lo + err - y ≤ d ∧ d ≤ hi - err - y := by
  constructor
  · intro h
    obtain ⟨hl, _⟩ := h (-err) (by omega) (by omega)
    obtain ⟨_, hu⟩ := h err (by omega) (by omega)
    omega
  · intro h w h₁ h₂
    unfold Band
    omega

-- A nonzero inward write can preserve the readout where holding cannot.
theorem hold_fails_at_edge :
    ¬ Band 0 10 (10 + 0 + 1) ∧
    (∀ w : Int, -1 ≤ w → w ≤ 1 → Band 0 10 (10 + (-1) + w)) := by
  constructor
  · unfold Band; decide
  · intro w hl hu; unfold Band; omega

-- An unchanging anchor: a bound on each increment cannot bound its sum.
theorem bounded_steps_escape (cap : Nat) :
    (∀ n : Nat, (n+1)-n ≤ 1) ∧ ¬ ((cap+1 : Nat) ≤ cap) := by
  constructor
  · intro n; omega
  · omega

-- Uniform guarantee for a causal policy: action uses current state only;
-- world outcomes may depend on that action. The invariant need not be a box.
theorem closed_loop_persists {X A E : Type} (K : X → Prop) (act : X → A)
    (world : X → A → E → Prop) (step : X → A → E → X)
    (closed : ∀ x, K x → ∀ e, world x (act x) e → K (step x (act x) e))
    (x : Nat → X) (e : Nat → E) (start : K (x 0))
    (arrives : ∀ n, world (x n) (act (x n)) (e n))
    (runs : ∀ n, x (n+1) = step (x n) (act (x n)) (e n)) :
    ∀ n, K (x n) := by
  intro n
  induction n with
  | zero => exact start
  | succ n ih => rw [runs n]; exact closed _ ih _ (arrives n)

-- Scalar component; averaging over a tile gives the migration cross term.
theorem inherited_cross_term (b m g : Rat) :
    (b*m+(1-b)*g)^2 - (b^2*m^2+(1-b)^2*g^2) = 2*b*(1-b)*m*g := by grind

-- Exact observer recurrence for arbitrary amplitudes and retained historical energy.
theorem pairwise_coherence_recurrence (b m g n : Rat) :
    (b*m+(1-b)*g)^2 - (b^2*n+(1-b)^2*g^2) =
      b^2*(m^2-n)+2*b*(1-b)*m*g := by grind

end MengLi.ClosedLoopViability
