import Mathlib.Analysis.SpecialFunctions.Pow.Real

/-! Conditional end-to-end cost for a grounded request. The wanted fact is
ambiguous; one of two contacts resolves the reference, and a real passage
must be read and cited. Count costs only at equal citation quality. -/
namespace CGB.GroundedRequestTransfer
noncomputable section

def cost (book first : ℝ) := first*(book+1)+(1-first)*(book+2)

theorem transfer_saving (book pOld pNew : ℝ) :
    cost book pOld - cost book pNew = pNew-pOld := by unfold cost; ring

/-- Across N independent new requests the gain must repay acquisition. The
single-source ordering effect by itself saves at most one contact per case. -/
theorem net_saving (N book pOld pNew setup : ℝ) :
    N*cost book pOld-(setup+N*cost book pNew) = N*(pNew-pOld)-setup := by unfold cost; ring
end
end CGB.GroundedRequestTransfer
