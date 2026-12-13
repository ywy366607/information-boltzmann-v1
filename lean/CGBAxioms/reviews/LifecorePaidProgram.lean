import reviews.ActionDomains
import Mathlib.Tactic.Linarith

/-! LC04 / LC10 / LC12 / LC21. A public continuation is chosen AFTER
intersecting its validity domains. A saved past application is one such
continuation. These statements assume exact execution and the declared fee
schedule. Floating point errors, clocks and the database are checked separately. -/
namespace MengLi.PaidProgram

open MengLi.ActionDomains

variable {H A V X S : Type*} [LinearOrder V]

/-- The union of local top score cells, preserving ties. -/
def accepts (q : H → A → V) (a : A) : Set H :=
  {h | ∃ v, h ∈ level q a v ∧ h ∉ higher q v}

theorem union_test (q : H → A → V) (a : A) (h : H) :
    h ∈ accepts q a ↔ h ∉ losing q a := by
  constructor
  · rintro ⟨v, hv, safe⟩ ⟨w, hw, high⟩
    have e : v = w := (show q h a = v from hv).symm.trans hw
    exact safe (e.symm ▸ high)
  · intro ok
    exact ⟨q h a, rfl, fun high => ok ⟨q h a, rfl, high⟩⟩

/-- The earlier competitors need a witness each. They need not lose
together, and a different local tie break cannot replace this test. -/
theorem first_public (q : H → A → V) (U : Set H) (a : A) (earlier : Set A) :
    (U ⊆ accepts q a ∧ ∀ b ∈ earlier, ¬ U ⊆ accepts q b) ↔
      (∀ h ∈ U, ∀ b, q h b ≤ q h a) ∧
        ∀ b ∈ earlier, ∃ h ∈ U, q h b < q h a := by
  have valid (b : A) : U ⊆ accepts q b ↔ ∀ h ∈ U, ∀ c, q h c ≤ q h b := by
    exact forall_congr' fun h => forall_congr' fun _ =>
      (union_test q b h).trans (local_exact q b h)
  constructor
  · rintro ⟨ok, prior⟩
    have best := (valid a).mp ok
    refine ⟨best, fun b hb => ?_⟩
    by_contra missing
    apply prior b hb
    exact (valid b).mpr fun h hu c =>
      le_trans (best h hu c) (le_of_not_gt fun e => missing ⟨h, hu, e⟩)
  · rintro ⟨best, prior⟩
    refine ⟨(valid a).mpr best, fun b hb ok => ?_⟩
    obtain ⟨h, hu, lt⟩ := prior b hb
    exact (not_lt_of_ge ((valid b).mp ok h hu a)) lt

/-- Generation of the family commutes with removal of the part untouched
by EVERY retained edit. The prefix may be proved without storing its value. -/
theorem common_word (edit : H → X → X) (U : Set H) (pre tail : List X)
    (inert : ∀ h ∈ U, ∀ x ∈ pre, edit h x = x) (h : H) (hh : h ∈ U) :
    (pre ++ tail).map (edit h) = pre ++ tail.map (edit h) := by
  have eq : pre.map (edit h) = pre := by
    exact (List.map_congr_left (inert h hh) : pre.map (edit h) = pre.map id).trans
      (List.map_id _)
  rw [List.map_append, eq]

/-- The reader may recover only a shorter prefix than the common word.
The gap is paid and regenerated in order. No operation crosses a new hole. -/
theorem resume_word (step : S → X → S) (init saved : S)
    (edit : H → X → X) (U : Set H) (pre gap tail : List X)
    (inert : ∀ h ∈ U, ∀ x ∈ pre ++ gap, edit h x = x)
    (sealed : pre.foldl step init = saved) :
    ∀ h ∈ U, (((pre ++ gap) ++ tail).map (edit h)).foldl step init =
      (tail.map (edit h)).foldl step (gap.foldl step saved) := by
  intro h hu
  rw [common_word edit U (pre ++ gap) tail inert h hu,
      List.foldl_append, List.foldl_append, sealed]

/-- A cut-local opportunity, not a claim about later income or utility. -/
theorem new_eligibility (wallet floor full saved : ℕ) (can : floor + full - saved ≤ wallet)
    (insufficient : wallet < floor + full) (honest : saved ≤ full) :
    0 < saved ∧ floor + (full - saved) ≤ wallet ∧ ¬ floor + full ≤ wallet := by
  omega

end MengLi.PaidProgram
