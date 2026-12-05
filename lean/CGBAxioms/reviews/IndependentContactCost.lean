import Mathlib.Analysis.SpecialFunctions.Pow.Real

/-!
# Irreducible contacts and reuse

A contact is independent only when some alternative world agrees on the whole
available transcript without that contact, while changing a required external
answer. Access routines, parameters, and the size of an action menu are not
counts of independent contacts.
-/

namespace CGB.IndependentContactCost

/-- The paired world may differ in any hidden state. Its entire transcript must
agree, so this also applies to adaptive actions, including a fixed random seed. -/
theorem correctness_requires_contact {World Task Transcript Result : Type*}
    (trace : World → Transcript) (selected : Transcript → Task → Prop)
    (answer : World → Task → Result) (decide : Transcript → Task → Result)
    (alternative : World → Task → World)
    (hide : ∀ w j, ¬selected (trace w) j → trace (alternative w j) = trace w)
    (separates : ∀ w j, answer (alternative w j) j ≠ answer w j)
    (correct : ∀ w j, decide (trace w) j = answer w j) (w : World) (j : Task) :
    selected (trace w) j := by
  by_contra missed
  apply separates w j
  rw [← correct (alternative w j) j, hide w j missed, correct w j]

/-- At equal correctness, all disjoint, independently necessary contacts must
be paid for. The cost hypothesis here requires disjoint charging, so a single
shared receipt must be accounted for as one contact, not one per application. -/
theorem paid_independent_lower
    {World Task Transcript Result : Type*} [Fintype Task]
    (trace : World → Transcript) (selected : Transcript → Task → Prop)
    (answer : World → Task → Result) (decide : Transcript → Task → Result)
    (alternative : World → Task → World)
    (hide : ∀ w j, ¬selected (trace w) j → trace (alternative w j) = trace w)
    (separates : ∀ w j, answer (alternative w j) j ≠ answer w j)
    (correct : ∀ w j, decide (trace w) j = answer w j)
    (price allWork : ℝ) (w : World)
    (charged : (∀ j, selected (trace w) j) → (Fintype.card Task : ℝ) * price ≤ allWork) :
    (Fintype.card Task : ℝ) * price ≤ allWork :=
  charged (correctness_requires_contact trace selected answer decide alternative
    hide separates correct w)

/-- In a held-out family, valid reuse can answer any member from its shared
result and its own visible operands. Identifiability is then evaluated for the
scope, and exceptions have to be included as new distinguishable scopes. -/
theorem apply_shared_result {World Task Scope Operand Shared Result : Type*}
    (scope : Task → Scope) (operands : Task → Operand)
    (truth : World → Scope → Shared) (applyLaw : Shared → Operand → Result)
    (answer : World → Task → Result)
    (semantics : ∀ w j, applyLaw (truth w (scope j)) (operands j) = answer w j)
    (w : World) (learned : Scope → Shared) (covered : Set Scope)
    (verified : ∀ s ∈ covered, learned s = truth w s) (j : Task)
    (member : scope j ∈ covered) :
    applyLaw (learned (scope j)) (operands j) = answer w j := by
  rw [verified (scope j) member, semantics]

/-- If direct access pays per instance, acquiring and maintaining scope
results changes the cost order only when both the scope bill and the complete
application bill are small. This inequality keeps them on the same ledger. -/
theorem paid_reuse_saves_iff
    (newContacts oldContacts contactPrice applyWork repairWork : ℝ) :
    newContacts * contactPrice + applyWork + repairWork < oldContacts * contactPrice ↔
      applyWork + repairWork < (oldContacts - newContacts) * contactPrice := by
  constructor <;> intro h <;> linarith only [h]

/-- Under a uniform prior over paired worlds, an adaptive policy's average
error is at least half its missed-contact rate for the required result. Task
weights can be summed over these inequalities on a fixed external task set. -/
theorem paired_world_error_lower
    {World Transcript Result : Type*} [Fintype World] [DecidableEq Result]
    (trace : World → Transcript) (selected : Transcript → Prop) [DecidablePred selected]
    (answer : World → Result) (decide : Transcript → Result) (alternative : World ≃ World)
    (hide : ∀ w, ¬selected (trace w) → trace (alternative w) = trace w)
    (separates : ∀ w, answer (alternative w) ≠ answer w) :
    (∑ w, (if selected (trace w) then 0 else 1 : ℝ)) ≤
      2 * ∑ w, (if decide (trace w) = answer w then 0 else 1 : ℝ) := by
  let err (w : World) : ℝ := if decide (trace w) = answer w then 0 else 1
  have hnonneg (w : World) : 0 ≤ err w := by
    unfold err
    split <;> norm_num
  have hpair (w : World) :
      (if selected (trace w) then 0 else 1 : ℝ) ≤ err w + err (alternative w) := by
    by_cases took : selected (trace w)
    · simpa [took] using add_nonneg (hnonneg w) (hnonneg (alternative w))
    · by_cases right : decide (trace w) = answer w
      · have wrong : decide (trace (alternative w)) ≠ answer (alternative w) := by
          rw [hide w took, right]
          exact (separates w).symm
        simp [took, err, right, wrong]
      · simpa [took, err, right] using hnonneg (alternative w)
  change _ ≤ 2 * ∑ w, err w
  calc
    _ ≤ ∑ w, (err w + err (alternative w)) := Finset.sum_le_sum (fun w _ => hpair w)
    _ = 2 * ∑ w, err w := by
      rw [Finset.sum_add_distrib, Equiv.sum_comp alternative err, two_mul]

#print axioms paired_world_error_lower
#print axioms correctness_requires_contact
#print axioms paid_independent_lower
#print axioms apply_shared_result
#print axioms paid_reuse_saves_iff

end CGB.IndependentContactCost
