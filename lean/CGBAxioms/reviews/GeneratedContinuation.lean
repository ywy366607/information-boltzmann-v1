import reviews.GenerativeRequirement

/-! Backward requirements for a paid action with a public result.
The new means are available only on the successor side of the cut. -/
namespace MengLi.Requirement
variable {I E : Type*}

structure Producer (I E : Type*) where
  uses : Set I
  phase : Phase
  replies : Set E
  live : replies.Nonempty
  makes : E → Set I

def advance (p : Producer I E) (s : Stock I) (e : E) : Stock I :=
  ⟨s.ways ∪ p.makes e, s.cash - p.phase.debit⟩

def wp (p : Producer I E) (goal : E → Need I) : Need I := fun s =>
  p.uses ⊆ s.ways ∧ p.phase.guard ≤ s.cash ∧ p.phase.debit ≤ s.cash ∧
  ∀ e ∈ p.replies, goal e (advance p s e)

/-- Executable inverse: consume the fee once; subtract products, not guards. -/
def pull (p : Producer I E) (e : E) (d : Stock I) : Stock I :=
  ⟨p.uses ∪ (d.ways \ p.makes e), before p.phase d.cash⟩

theorem pull_exact (p : Producer I E) (s d : Stock I) (e : E) :
    Covers s (pull p e d) ↔ p.uses ⊆ s.ways ∧ p.phase.guard ≤ s.cash ∧
      p.phase.debit ≤ s.cash ∧ Covers (advance p s e) d := by
  simp only [Covers, pull, advance, preimage, Set.union_subset_iff]
  constructor
  · rintro ⟨⟨u,h⟩,g,b,k⟩
    refine ⟨u,g,b,?_,k⟩
    intro i hi
    by_cases hm : i ∈ p.makes e
    · exact Or.inr hm
    · exact Or.inl (h ⟨hi,hm⟩)
  · rintro ⟨u,g,b,h,k⟩
    exact ⟨⟨u,fun _ hi => (h hi.1).resolve_right hi.2⟩,g,b,k⟩

theorem all_replies (p : Producer I E) (s : Stock I) (d : E → Set (Stock I)) :
    wp p (fun e => Offers (d e)) s ↔
      ∀ e ∈ p.replies, ∃ x ∈ d e, Covers s (pull p e x) := by
  constructor
  · rintro ⟨u,g,b,h⟩ e he
    obtain ⟨x,hx,c⟩ := h e he
    exact ⟨x,hx,(pull_exact ..).mpr ⟨u,g,b,c⟩⟩
  · intro h
    obtain ⟨a,ha⟩ := p.live
    obtain ⟨x,_,cx⟩ := h a ha
    obtain ⟨u,g,b,_⟩ := (pull_exact ..).mp cx
    refine ⟨u,g,b,fun e he => ?_⟩
    obtain ⟨y,hy,cy⟩ := h e he
    exact ⟨y,hy,((pull_exact ..).mp cy).2.2.2⟩

theorem wp_stable (p : Producer I E) (goal : E → Need I)
    (h : ∀ e, Stable (goal e)) : Stable (wp p goal) := by
  rintro x y ⟨sub,le⟩ ⟨u,g,b,k⟩
  refine ⟨Set.Subset.trans u sub,g.trans le,b.trans le,fun e he => ?_⟩
  exact h e (x := advance p x e) (y := advance p y e)
    ⟨Set.union_subset_union sub (Set.Subset.refl _), Nat.sub_le_sub_right le _⟩ (k e he)

/-- An arbitrary depth of deterministic, version-labelled productions. -/
def run : List (Producer I Unit) → Stock I → Stock I → Prop
  | [], s, t => s = t
  | p :: ps, s, t => p.uses ⊆ s.ways ∧ p.phase.guard ≤ s.cash ∧
      p.phase.debit ≤ s.cash ∧ run ps (advance p s ()) t

theorem witness (ps : List (Producer I Unit)) (s d : Stock I) :
    Covers s (ps.foldr (fun p x => pull p () x) d) ↔ ∃ t, run ps s t ∧ Covers t d := by
  induction ps generalizing s with
  | nil => simp [run]
  | cons p ps ih =>
    simp only [List.foldr_cons, pull_exact, ih, run]
    constructor
    · rintro ⟨a,b,c,t,r,k⟩
      exact ⟨t,⟨a,b,c,r⟩,k⟩
    · rintro ⟨t,⟨a,b,c,r⟩,k⟩
      exact ⟨a,b,c,t,r,k⟩

end MengLi.Requirement
