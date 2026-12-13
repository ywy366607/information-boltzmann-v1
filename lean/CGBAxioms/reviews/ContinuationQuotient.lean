import reviews.PublicContinuationCover

/-! Capacity invariance of online admissibility under an exact public
quotient. The initial set descends by image and each mark's possible
successors descend by image at every entrance. No surjectivity outside
the reachable image is needed. -/

namespace CGB.ContinuationQuotient

open PublicContinuationCover

variable {H S A Y K : Type*} {initial : Set H}
  {good : H → A → Prop} {step : H → A → Y → H → Prop}
  {good' : S → A → Prop} {step' : S → A → Y → S → Prop}

/-- An exact quotient preserves admissibility and lifts every possible
public successor from each fine representative, with the same action and mark. -/
structure Exact (q : H → S) (good : H → A → Prop) (step : H → A → Y → H → Prop)
    (good' : S → A → Prop) (step' : S → A → Y → S → Prop) : Prop where
  good_iff : ∀ h a, good h a ↔ good' (q h) a
  step_iff : ∀ h a y s', step' (q h) a y s' ↔ ∃ h', step h a y h' ∧ q h' = s'

variable {q : H → S}

/-- Push every fine cell forward. Overlapping images are allowed. -/
def Exact.pushCover (contract : Exact q good step good' step')
    (cover : Cover K initial good step) : Cover K (q '' initial) good' step' where
  cell k := q '' cover.cell k
  initial_covered := by
    rintro _ ⟨h, hi, rfl⟩
    obtain ⟨k, hk⟩ := cover.initial_covered h hi
    exact ⟨k, h, hk, rfl⟩
  closed k := by
    obtain ⟨a, hg, hs⟩ := cover.closed k
    refine ⟨a, ?_, ?_⟩
    · rintro _ ⟨h, hc, rfl⟩
      exact (contract.good_iff h a).mp (hg h hc)
    · intro y
      obtain ⟨k', hn⟩ := hs y
      refine ⟨k', ?_⟩
      rintro _ ⟨h, hc, rfl⟩ s' he
      obtain ⟨h', hf, rfl⟩ := (contract.step_iff h a y s').mp he
      exact ⟨h', hn h hc h' hf, rfl⟩

/-- Pull every coarse cell back along the same quotient. -/
def Exact.pullCover (contract : Exact q good step good' step')
    (cover : Cover K (q '' initial) good' step') : Cover K initial good step where
  cell k := q ⁻¹' cover.cell k
  initial_covered h hi := cover.initial_covered (q h) ⟨h, hi, rfl⟩
  closed k := by
    obtain ⟨a, hg, hs⟩ := cover.closed k
    refine ⟨a, fun h hc => (contract.good_iff h a).mpr (hg (q h) hc), ?_⟩
    intro y
    obtain ⟨k', hn⟩ := hs y
    refine ⟨k', fun h hc h' he => hn (q h) hc (q h') ?_⟩
    exact (contract.step_iff h a y (q h')).mpr ⟨h', he, rfl⟩

theorem Exact.cover_iff (contract : Exact q good step good' step') :
    Nonempty (Cover K initial good step) ↔ Nonempty (Cover K (q '' initial) good' step') := by
  constructor
  · rintro ⟨c⟩
    exact ⟨contract.pushCover c⟩
  · rintro ⟨c⟩
    exact ⟨contract.pullCover c⟩

/-- Exact public quotients preserve the feasible online index types, not just
what a controller can do when given the whole current entrance. -/
theorem Exact.online_iff (contract : Exact q good step good' step') :
    (∃ m : Online A Y K initial, ∀ h k, Reachable m step h k → good h (m.act k)) ↔
      (∃ m : Online A Y K (q '' initial), ∀ s k, Reachable m step' s k → good' s (m.act k)) := by
  rw [← cover_iff_online (good := good), ← cover_iff_online (good := good')]
  exact contract.cover_iff

end CGB.ContinuationQuotient
