import CGBAxioms.GenerativeCausalDomain.V8_Unified
import Mathlib.Computability.PartrecCode

/-! Discrete higher-order counterexamples in the same recursive D.  These
distinguish existence of a semantic delta from finite computability. -/
noncomputable section
open OmegaCompletePartialOrder
open scoped ENNReal
namespace CGB.GenerativeCausalDomain.V9Boundary
open RandomizedExpectation GeneratedOmegaQBS MixedRecursiveDomain
local instance v9WeightCPO : OmegaCompletePartialOrder ℝ≥0∞ := scalarCPO
local instance v9CarrierCPO {A : Type*} [OmegaCompletePartialOrder A] (s : Set (ℝ → A)) :
    OmegaCompletePartialOrder (Carrier s) := carrierCPO s

/-- Even restricting all candidates to have the same baseline at 0
does not defeat the diagonal argument. -/
def diagonal (rows : ℕ → ℕ → Bool) : ℕ → Bool
  | 0 => false
  | n+1 => !(rows n (n+1))

theorem diagonal_not_listed (rows : ℕ → ℕ → Bool) (i : ℕ) :
    diagonal rows ≠ rows i := by
  intro he
  have h := congrFun he (i+1)
  change (!rows i (i+1)) = rows i (i+1) at h
  cases e : rows i (i+1) <;> simp [e] at h

theorem no_countable_boolean_tables : ¬ Countable (ℕ → Bool) := by
  intro h
  letI : Countable (ℕ → Bool) := h
  obtain ⟨e,he⟩ := exists_surjective_nat (ℕ → Bool)
  obtain ⟨n,hn⟩ := he (diagonal e)
  exact diagonal_not_listed e n hn.symm

private theorem computableBitTables_countable : Countable {f : ℕ → Bool // Computable f} := by
  let e : {f : ℕ → Bool // Computable f} → {f : ℕ → ℕ // Computable f} :=
    fun f => ⟨fun n => Encodable.encode (f.val n), Computable.encode.comp f.property⟩
  apply Function.Injective.countable (f := e)
  intro f g h
  apply Subtype.ext
  funext n
  exact Encodable.encode_injective (congrArg (fun t : {f : ℕ → ℕ // Computable f} => t.val n) h)

theorem noncomputable_table_at_fixed_baseline :
    ∃ f : ℕ → Bool, f 0 = false ∧ ¬ Computable f := by
  letI : Countable {f : ℕ → Bool // Computable f} := computableBitTables_countable
  letI : Nonempty {f : ℕ → Bool // Computable f} := ⟨⟨fun _ => false,Computable.const false⟩⟩
  obtain ⟨e,he⟩ := exists_surjective_nat {f : ℕ → Bool // Computable f}
  let rows : ℕ → ℕ → Bool := fun n => (e n).val
  refine ⟨diagonal rows,rfl,?_⟩
  intro hc
  obtain ⟨n,hn⟩ := he ⟨diagonal rows,hc⟩
  have he' : rows n = diagonal rows := congrArg Subtype.val hn
  exact diagonal_not_listed rows n he'.symm

/-- The executable observer model: input changes replace the query with n,
and the output patch optionally flips the single baseline bit. A semantic
delta always exists for this change law. -/
def flipPatch (old delta : Bool) : Bool := if delta then !old else old

def ExactBitDelta (f d : ℕ → Bool) : Prop :=
  ∀ n, flipPatch (f 0) (d n) = f n

theorem semantic_bit_delta_exists (f : ℕ → Bool) : ∃ d, ExactBitDelta f d := by
  refine ⟨fun n => f n != f 0, ?_⟩
  intro n
  change flipPatch (f 0) (f n != f 0) = f n
  cases h0 : f 0 <;> cases hn : f n <;> simp [flipPatch,h0,hn]

theorem exact_delta_at_false_is_table {f d : ℕ → Bool}
    (h0 : f 0 = false) (hd : ExactBitDelta f d) : d = f := by
  funext n
  have h := hd n
  rw [h0] at h
  cases e : d n <;> simpa [flipPatch, e] using h

/-- The obstruction already holds for genuine morphisms between the
countable discrete ground ωQBS objects. -/
theorem omegaQBS_map_without_computable_exact_delta :
    ∃ k : OmegaQBSHom V6.base.space OmegaQBSChangeAction.discreteXor.oA,
      ¬ (∃ Δ : ℕ → Bool, Computable Δ ∧ ExactBitDelta (fun n => k.toHom n) Δ) := by
  obtain ⟨f,h0,hC⟩ := noncomputable_table_at_fixed_baseline
  refine ⟨V6.fromNat OmegaQBSChangeAction.discreteXor.oA f,?_⟩
  rintro ⟨d,hd,h⟩
  exact hC ((exact_delta_at_false_is_table h0 h) ▸ hd)

/-- A table is interpreted in V6 as a first-class weighted law. Total mass
0/1 is the bit. This includes arbitrary semantic tables, not just codes. -/
def tableLaw (f : ℕ → Bool) : V6.Closure :=
  fun q _ => if f q.threshold then some ⟨0,4⟩ else none

def realizeTable (f : ℕ → Bool) : V6.D := V6.encodeClosure (tableLaw f)

theorem table_mass (f : ℕ → Bool) (n : ℕ) :
    V6.observeMass (tableLaw f) ⟨n,0⟩ = if f n then 1 else 0 := by
  rw [V6.observeMass_formula]
  cases h : f n <;> norm_num [tableLaw,h,Fin.sum_univ_succ]

/-- Observable on all D; values outside the probability-closure branch
are treated as false. This decoder is a semantic observation, not an
algorithm for black-box ωQBS elements. -/
def observeBit (d : V6.D) (n : ℕ) : Bool :=
  match (unfoldDomain V6.base).toHom d with
  | .inr (.inr k) =>
      if 0 < ((k.toHom (V6.embedNat (V6.encodeQuery ⟨n,0⟩))).val.toHom
        (V6.constantHom scalar V6.oD 1)).toReal then true else false
  | _ => false

theorem observeBit_realize (f : ℕ → Bool) (n : ℕ) :
    observeBit (realizeTable f) n = f n := by
  unfold observeBit realizeTable
  rw [V6.encodeClosure_unfold]
  change (if 0 < (((V6.denotedKernel (tableLaw f)).toHom
    (V6.embedNat (V6.encodeQuery ⟨n,0⟩))).val.toHom (V6.constantHom scalar V6.oD 1)).toReal
    then true else false) = f n
  rw [V6.denotedKernel_call]
  change (if 0 < V6.observeMass (tableLaw f) ⟨n,0⟩ then true else false) = f n
  rw [table_mass]
  cases f n <;> norm_num

theorem realizeTable_injective : Function.Injective realizeTable := by
  intro a b h
  funext n
  simpa only [observeBit_realize] using congrArg (fun d => observeBit d n) h

/-- No countable family of codes can denote every value of this actual D.
This does not rule out a computable presentation of a useful sublanguage. -/
theorem not_countable_recursive_D : ¬ Countable V6.D := by
  intro h
  letI : Countable V6.D := h
  exact no_countable_boolean_tables (Function.Injective.countable realizeTable_injective)

/-- A first-class D law admits an exact semantic delta for this observable,
but no Mathlib-computable total exact delta with that interface. This is
stronger than merely lacking a uniform compiler for all laws. -/
theorem actual_D_law_with_no_computable_exact_delta :
    ∃ d : V6.D,
      (∃ Δ, ExactBitDelta (observeBit d) Δ) ∧
      ¬ (∃ Δ : ℕ → Bool, Computable Δ ∧ ExactBitDelta (observeBit d) Δ) := by
  obtain ⟨f,h0,hC⟩ := noncomputable_table_at_fixed_baseline
  have hobs : observeBit (realizeTable f) = f := funext (observeBit_realize f)
  refine ⟨realizeTable f, semantic_bit_delta_exists _, ?_⟩
  rw [hobs]
  rintro ⟨Δ,hΔ,h⟩
  exact hC ((exact_delta_at_false_is_table h0 h) ▸ hΔ)

end CGB.GenerativeCausalDomain.V9Boundary
