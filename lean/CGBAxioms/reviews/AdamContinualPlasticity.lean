import Std
/-! Exact rational identities of budgeted_adamw.py. Update clock counts events
with gradients. This models optimizer algebra, not FP32 rounding or network
convergence. The positive sqrt(v)+epsilon denominator is abstracted explicitly. -/
namespace MengLi.AdamContinualPlasticity

def ema (b x g : Rat) : Rat := b*x + (1-b)*g

theorem ema_history_difference (b x y g : Rat) :
    ema b x g - ema b y g = b*(x-y) := by unfold ema; grind

def repeated (b g x : Rat) : Nat → Rat
  | 0 => x
  | n+1 => ema b (repeated b g x n) g

theorem constant_evidence_history (b g x : Rat) (n : Nat) :
    repeated b g x n = g + b^n*(x-g) := by
  induction n with
  | zero => simp [repeated]; grind
  | succ n ih => simp only [repeated, ih]; unfold ema; grind

-- Convex-bound identity: each right-hand term is nonnegative under bounded gradients.
theorem second_moment_slack (b v g B : Rat) :
    B - ema b v (g*g) = b*(B-v)+(1-b)*(B-g*g) := by
  unfold ema; grind

-- No gate in moment recursion: evidence still accumulates while write is closed.
theorem closed_write_observes (b g : Rat) :
    ema b 0 g = (1-b)*g := by unfold ema; grind

-- At coherent signal s=e, the raw Wiener numerator equals its denominator.
theorem coherent_wiener_numerator (e c : Rat) :
    e-c*e = (1-c)*e := by grind

theorem positive_signal_rejected_example :
    (1 : Rat) > 0 ∧ (1 : Rat) - (1/19)*20 < 0 := by grind

-- New ungated proposal cue releases even an extreme allocation phase.
theorem allocation_reopening (b cue : Rat) :
    1-ema b 1 cue = (1-b)*(1-cue) := by unfold ema; grind

def numerator (lr gate alloc moment : Rat) : Rat := lr*gate*alloc*moment

theorem zero_direction_stays_zero (lr gate alloc : Rat) :
    numerator lr gate alloc 0 = 0 := by unfold numerator; grind

theorem closed_gate_zero_write (lr alloc moment : Rat) :
    numerator lr 0 alloc moment = 0 := by unfold numerator; grind

-- An open gate can coexist with a small step due to a large denominator.
theorem open_gate_small_step :
    numerator 1 1 1 1 / 100 = (1/100 : Rat) := by unfold numerator <;> grind

end MengLi.AdamContinualPlasticity
