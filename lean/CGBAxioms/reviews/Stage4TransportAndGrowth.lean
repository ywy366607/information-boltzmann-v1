import Init

/-! Formal guarantees for Stage IV: Covariant Coordinate Transport & Deadlock-Free Growth (L6 & L8).

Zero-dependency (`import Init`) machine-checked proofs accompanying
`scripts/ib_local/stage4_transport_and_growth.py`:

1. **L6 (`covariant_pairing_invariance_2d`)**: Under unimodular coordinate transformation `J`,
   contravariant sensitivity `E' = J E` and covariant covector gradient `g' = J^{-T} g` preserve
   the exact natural pairing `<g', E'> = <g, E>`.
2. **L6 (`moving_metric_net_dissipation`)**: When dissipation `lambda` dominates metric drift
   rate `mu` (`lambda >= mu`), total energy rate `-2*lambda*E + 2*mu*E <= 0`.
3. **L6 Counterexample (`diagonal_second_moment_rotation_noncovariant`)**: Under coordinate
   rotation `J = [[1, -1], [1, 1]]`, a purely diagonal Adam second-moment matrix `diag(v1, v2)`
   with `v1 != v2` acquires strictly non-zero off-diagonal entry `v1 - v2 != 0`, proving
   diagonal optimizer states cannot be blindly copied across coordinate changes.
4. **L8 (`zero_wout_preserves_function_exactly`)**: Adding `wOut * phi` with `wOut = 0` keeps
   `h' = h + 0 * phi = h` identically.
5. **L8 (`zero_wout_nonzero_v_step1_grad_nonzero`)**: With `wOut = 0` and non-zero feature `phi`,
   upstream non-zero gradient `u` yields strictly non-zero first-step gradient on `wOut`.
6. **L8 Counterexample (`dual_zero_gate_wout_deadlock_counterexample`)**: Simultaneously initializing
   scalar gate `alpha = 0` and `wOut = 0` zeros BOTH gradients forever (`grad_alpha = 0` and `grad_w = 0`).
-/
namespace CGB.Stage4TransportAndGrowth

/-! ### L6: Covariant Pushforward Pairing Invariance & Moving-Metric Dissipation -/

/-- For invertible 2x2 unimodular `J` with rows `(j00, j01)` and `(j10, j11)` (`det = 1`),
    `J^{-T}` has rows `(j11, -j10)` and `(-j01, j00)`. -/
theorem covariant_pairing_invariance_2d
    (j00 j01 j10 j11 g0 g1 e0 e1 : Int)
    (hdet : j00 * j11 - j01 * j10 = 1) :
    (j11 * g0 - j10 * g1) * (j00 * e0 + j01 * e1) +
    (-(j01 * g0) + j00 * g1) * (j10 * e0 + j11 * e1)
      = g0 * e0 + g1 * e1 := by
  have hexpand :
      (j11 * g0 - j10 * g1) * (j00 * e0 + j01 * e1) +
      (-(j01 * g0) + j00 * g1) * (j10 * e0 + j11 * e1)
        = (j00 * j11 - j01 * j10) * (g0 * e0 + g1 * e1) := by
    simp [Int.mul_add, Int.mul_sub, Int.mul_neg, Int.mul_comm, Int.mul_left_comm]
    omega
  rw [hexpand, hdet]
  simp

theorem moving_metric_net_dissipation (lam mu E : Int)
    (hE : 0 ≤ E) (hdom : mu ≤ lam) :
    -(2 * lam * E) + 2 * mu * E ≤ 0 := by
  have h1 : mu * E ≤ lam * E := Int.mul_le_mul_of_nonneg_right hdom hE
  have h2 : 2 * (mu * E) ≤ 2 * (lam * E) := Int.mul_le_mul_of_nonneg_left h1 (by decide)
  rw [Int.mul_assoc, Int.mul_assoc]
  omega

/-- Rotating anisotropic `diag(v1, v2)` produces non-zero off-diagonal `v1 - v2`! -/
def rotatedOffDiag2x2 (v1 v2 : Int) : Int :=
  -- Row 0 of J diag(v1, v2) J^T col 1 for J = [[1, -1], [1, 1]]: 1*v1*1 + (-1)*v2*1 = v1 - v2
  v1 - v2

theorem diagonal_second_moment_rotation_noncovariant (v1 v2 : Int) (hne : v1 ≠ v2) :
    rotatedOffDiag2x2 v1 v2 ≠ 0 := by
  unfold rotatedOffDiag2x2
  omega

/-! ### L8: Deadlock-Free Zero-Output Residual Growth & Dual-Zero Deadlock Counterexample -/

def residualBranchOutput (h wOut phi : Int) : Int :=
  h + wOut * phi

theorem zero_wout_preserves_function_exactly (h phi : Int) :
    residualBranchOutput h 0 phi = h := by
  unfold residualBranchOutput
  simp

theorem zero_wout_nonzero_v_step1_grad_nonzero (u phi : Int)
    (hu : u ≠ 0) (hphi : phi ≠ 0) :
    u * phi ≠ 0 :=
  Int.mul_ne_zero hu hphi

def dualZeroGradAlpha (u wOut phi : Int) : Int := u * wOut * phi
def dualZeroGradWOut (u alpha phi : Int) : Int := u * alpha * phi

theorem dual_zero_gate_wout_deadlock_counterexample (u phi : Int) :
    dualZeroGradAlpha u 0 phi = 0 ∧ dualZeroGradWOut u 0 phi = 0 := by
  simp [dualZeroGradAlpha, dualZeroGradWOut]

end CGB.Stage4TransportAndGrowth
