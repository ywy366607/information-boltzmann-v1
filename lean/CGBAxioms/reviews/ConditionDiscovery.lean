import reviews.GenerativeRequirement

/-!
A witnessed continuation at a public cut. Kinds of observation, admissible
interventions H and the protected effect are parameters. There is no
assumption that two pointwise optimal acts coincide, or that an intervention
on a read is a receipt from the world.
-/
namespace MengLi.ConditionDiscovery
open MengLi.PaidContinuation

variable {H P I E : Type*}

def cell (U : Set H) (read : H → I → Prop) (S : Finset I) : Set H :=
  {h | h ∈ U ∧ ∀ i ∈ S, read h i}

def Serves (ok : H → P → Prop) (U : Set H) (read : H → I → Prop)
    (S : Finset I) (p : P) : Prop :=
  ∀ h ∈ cell U read S, ok h p

def Hits (ok : H → P → Prop) (U : Set H) (read : H → I → Prop)
    (S : Finset I) (p : P) : Prop :=
  ∀ h ∈ U, ¬ok h p → ∃ i ∈ S, ¬ read h i

/-- The same predicates are executable guards and tests against refutations. -/
theorem serves_iff_hits (ok : H → P → Prop) (U : Set H) (read : H → I → Prop)
    (S : Finset I) (p : P) :
    Serves ok U read S p ↔ Hits ok U read S p := by
  classical
  constructor
  · intro works h hu bad
    by_contra none
    exact bad (works h ⟨hu, fun i hi => Classical.byContradiction
      (fun no => none ⟨i, hi, no⟩)⟩)
  · intro cuts h hx
    by_contra bad
    obtain ⟨i, hi, miss⟩ := cuts h hx.1 bad
    exact miss (hx.2 i hi)

/-- A lower bound supplied by the interventions already performed is
    sufficient for global minimality once a complete separator accepts. -/
theorem minimal (ok : H → P → Prop) {sample U : Set H} (sub : sample ⊆ U)
    (read : H → I → Prop) (S : Finset I) (p : P)
    (lower : ∀ T, Hits ok sample read T p → S.card ≤ T.card)
    (done : Hits ok U read S p) :
    Serves ok U read S p ∧ ∀ T, Serves ok U read T p → S.card ≤ T.card := by
  refine ⟨(serves_iff_hits ..).mpr done, ?_⟩
  intro T valid
  exact lower T (fun h mem => (serves_iff_hits ..).mp valid h (sub mem))

/-- A retained test has a possibly joint witness. Other, discarded tests
    can also change in this witness. One-at-a-time checks can miss it. -/
theorem necessary [DecidableEq I] (ok : H → P → Prop) (U : Set H)
    (read : H → I → Prop) (S : Finset I) (p : P)
    (valid : Serves ok U read S p)
    (lower : ∀ T, Serves ok U read T p → S.card ≤ T.card) {i : I} (hi : i ∈ S) :
    ∃ h ∈ cell U read (S.erase i), ¬ok h p ∧ ¬read h i := by
  classical
  by_contra none
  have small : Serves ok U read (S.erase i) p := by
    intro h belongs
    by_contra bad
    apply none
    refine ⟨h, belongs, bad, fun yes => bad (valid h ⟨belongs.1, ?_⟩)⟩
    intro j hj
    by_cases eq : j = i
    · exact eq.symm ▸ yes
    · exact belongs.2 j (Finset.mem_erase.mpr ⟨eq, hj⟩)
  exact (Nat.not_le_of_lt (Finset.card_erase_lt_of_mem hi)) (lower _ small)

/-- A public test may have several possible replies per explanation.
    Every reply still needs a single admissible continuation. -/
theorem probe (ok : H → P → Prop) (U : Set H) (reply : H → E → Prop) :
    (∀ e, Common ok {h | h ∈ U ∧ reply h e}) ↔
    ∀ e, ∃ p, ∀ h ∈ U, ¬ok h p → ¬reply h e := by
  constructor
  · intro yes e
    obtain ⟨p, good⟩ := yes e
    exact ⟨p, fun h hu no r => no (good h ⟨hu, r⟩)⟩
  · intro cert e
    obtain ⟨p, safe⟩ := cert e
    exact ⟨p, fun h hx => Classical.byContradiction
      (fun no => safe h hx.1 no hx.2)⟩

end MengLi.ConditionDiscovery
