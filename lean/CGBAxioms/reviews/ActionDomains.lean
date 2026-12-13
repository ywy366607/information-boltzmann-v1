import reviews.GenerativeRequirement

/-! One public choice, computed from action-local domains.
    Scores already include the price and eligibility of a public continuation.
    A simultaneous tie is allowed. The fallback when no common optimum exists
    is a separate policy. -/
namespace MengLi.ActionDomains

variable {H A V E Y : Type*} [LinearOrder V]

def level (q : H → A → V) (a : A) (v : V) : Set H :=
  {h | q h a = v}

def higher (q : H → A → V) (v : V) : Set H :=
  {h | ∃ b, v < q h b}

def losing (q : H → A → V) (a : A) : Set H :=
  {h | ∃ v, h ∈ level q a v ∩ higher q v}

/-- A score comparison has to meet on the SAME history. -/
theorem local_exact (q : H → A → V) (a : A) (h : H) :
    h ∉ losing q a ↔ ∀ b, q h b ≤ q h a := by
  constructor
  · intro noLoss b
    exact le_of_not_gt (fun lt => noLoss ⟨q h a, rfl, b, lt⟩)
  · rintro best ⟨v, hv, b, hb⟩
    have eq : q h a = v := hv
    exact (not_lt_of_ge (best b)) (eq.symm ▸ hb : q h a < q h b)

/-- The choice comes before, not after, the hidden history. -/
theorem public_exact (q : H → A → V) (U : Set H) :
    PaidContinuation.Common (fun h a => ∀ b, q h b ≤ q h a) U ↔
      ∃ a, U ∩ losing q a = ∅ := by
  constructor
  · rintro ⟨a, ha⟩
    refine ⟨a, Set.eq_empty_of_forall_notMem ?_⟩
    exact fun h hh => (local_exact q a h).mpr (ha h hh.1) hh.2
  · rintro ⟨a, ha⟩
    refine ⟨a, fun h hu => (local_exact q a h).mp ?_⟩
    intro bad
    have both : h ∈ U ∩ losing q a := ⟨hu, bad⟩
    rw [ha] at both
    exact both

/-- Reuse only depends on comparative order. Hidden histories can be
    relabelled, and score magnitudes may change. This preserves common
    optimality, not the fallback split counts or worst-case prices. -/
theorem inherit_on (q : H → A → V) (q' : Y → A → V) (U : Set Y)
    (link : Y → H) (a : A)
    (order : ∀ y ∈ U, ∀ b, q' y b ≤ q' y a ↔ q (link y) b ≤ q (link y) a) :
    U ∩ losing q' a = U ∩ link ⁻¹' (losing q a) := by
  ext y
  change (y ∈ U ∧ y ∈ losing q' a) ↔ (y ∈ U ∧ link y ∈ losing q a)
  by_cases hy : y ∈ U
  · have ok : y ∉ losing q' a ↔ link y ∉ losing q a := by
      rw [local_exact, local_exact]
      exact forall_congr' (order y hy)
    exact and_congr_right fun _ => not_iff_not.mp ok
  · simp [hy]

/-- Partial execution. No legal successor is itself an obstruction. -/
def blocked (step : H → E → Y → Prop) (bad : E → Set Y) : Set H :=
  {h | (¬ ∃ e y, step h e y) ∨ ∃ e y, step h e y ∧ y ∈ bad e}

/-- An old prefix may be salvaged when the suffix is repaired. No possible
    failing successor may disappear by existentially flattening the trace. -/
theorem resume (step : H → E → Y → Prop) (bad : E → Set Y) (h : H) :
    h ∉ blocked step bad ↔
      (∃ e y, step h e y) ∧ ∀ e y, step h e y → y ∉ bad e := by
  classical
  constructor
  · intro ok
    exact ⟨Classical.byContradiction fun dead => ok (Or.inl dead),
      fun e y reached fails => ok (Or.inr ⟨e, y, reached, fails⟩)⟩
  · rintro ⟨live, safe⟩ (dead | ⟨e, y, reached, fails⟩)
    · exact dead live
    · exact safe e y reached fails

/-- Restrict revalidation to where a changed suffix is reachable. -/
theorem unchanged (step : H → E → Y → Prop) (old new : E → Set Y) (h : H)
    (same : ∀ e y, step h e y → (y ∈ old e ↔ y ∈ new e)) :
    h ∉ blocked step old ↔ h ∉ blocked step new := by
  rw [resume, resume]
  exact and_congr_right fun _ => forall_congr' fun e =>
    forall_congr' fun y => forall_congr' fun hy => not_congr (same e y hy)

end MengLi.ActionDomains
