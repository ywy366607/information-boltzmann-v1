import reviews.PaidContinuation
import Mathlib.Data.Set.Basic

/-! Reusable methods and a divisible stock of integer units at ONE public cut.
No money is added across a saturation, receipt, or change of version. Such a
transition must first be pulled back by its own execution rule. -/
namespace MengLi.Requirement

variable {I : Type*}

structure Stock (I : Type*) where
  ways : Set I
  cash : ℕ

def Covers (x d : Stock I) := d.ways ⊆ x.ways ∧ d.cash ≤ x.cash

def pool (x y : Stock I) : Stock I := ⟨x.ways ∪ y.ways, x.cash + y.cash⟩

def gap (d x : Stock I) : Stock I := ⟨d.ways \ x.ways, d.cash - x.cash⟩

theorem gap_iff (x y d : Stock I) :
    Covers (pool x y) d ↔ Covers y (gap d x) := by
  change (d.ways ⊆ x.ways ∪ y.ways ∧ d.cash ≤ x.cash + y.cash) ↔
    (d.ways \ x.ways ⊆ y.ways ∧ d.cash - x.cash ≤ y.cash)
  constructor
  · rintro ⟨h,k⟩
    exact ⟨fun _ hi => (h hi.1).resolve_left hi.2, by omega⟩
  · rintro ⟨h,k⟩
    refine ⟨fun i hi => ?_, by omega⟩
    by_cases hx : i ∈ x.ways
    · exact Or.inl hx
    · exact Or.inr (h ⟨hi,hx⟩)

abbrev Need (I : Type*) := Stock I → Prop
def Stable (B : Need I) := ∀ ⦃x y⦄, Covers y x → B x → B y
def Offers (d : Set (Stock I)) : Need I := fun x => ∃ b ∈ d, Covers x b
def add (A B : Need I) : Need I := fun s =>
  ∃ x y, A x ∧ B y ∧ Covers s (pool x y)
def via (A B : Need I) : Need I := fun s => ∀ x, A x → B (pool x s)
def Entails (A B : Need I) := ∀ x, A x → B x

theorem closed (A B : Need I) (hb : Stable B) : Stable (via A B) := by
  rintro x y ⟨hy,hc⟩ hv z hz
  exact hb (x := pool z x) (y := pool z y)
    ⟨Set.union_subset_union (Set.Subset.refl _) hy, Nat.add_le_add_left hc _⟩ (hv z hz)

/-- The same specification language describes the weakest sufficient supplement. -/
theorem adjoint (A B C : Need I) (hc : Stable C) :
    Entails (add A B) C ↔ Entails B (via A C) := by
  constructor
  · intro h y hy x hx
    exact h _ ⟨x,y,hx,hy,Set.Subset.refl _,le_rfl⟩
  · rintro h _ ⟨x,y,hx,hy,hs⟩
    exact hc hs (h y hy x hx)

/-- Every alternative of the premise matters. Its actual public realisation
    can determine which completion we take, without reading hidden truth. -/
theorem compile (a b : Set (Stock I)) (s : Stock I) :
    via (Offers a) (Offers b) s ↔ ∀ x ∈ a, ∃ d ∈ b, Covers s (gap d x) := by
  constructor
  · intro h x hx
    obtain ⟨d, hd, hw⟩ := h x ⟨x,hx,Set.Subset.refl _,le_rfl⟩
    exact ⟨d, hd, (gap_iff ..).mp hw⟩
  · rintro h y ⟨x,hx,hsub,hfee⟩
    obtain ⟨d,hd,hw⟩ := h x hx
    obtain ⟨hdw,hdc⟩ := (gap_iff ..).mpr hw
    exact ⟨d,hd,Set.Subset.trans hdw (Set.union_subset_union hsub (Set.Subset.refl _)),
           hdc.trans (Nat.add_le_add_right hfee _)⟩

theorem higher (A B C : Need I) (hc : Stable C) (s : Stock I) :
    via (add A B) C s ↔ via A (via B C) s := by
  have assoc (x y : Stock I) : pool (pool x y) s = pool y (pool x s) := by
    simp only [pool]
    congr 1
    · rw [Set.union_comm x.ways,Set.union_assoc]
    · omega
  constructor
  · intro h x hx y hy
    rw [← assoc]
    exact h _ ⟨x,y,hx,hy,Set.Subset.refl _,le_rfl⟩
  · rintro h z ⟨x,y,hx,hy,hz,hc'⟩
    have alt : C (pool (pool x y) s) := (assoc x y).symm ▸ h x hx y hy
    exact hc (x := pool (pool x y) s)
      ⟨Set.union_subset_union hz (Set.Subset.refl _),Nat.add_le_add_right hc' _⟩ alt

/-- The programme must be common to the whole public cell. Changing the
    resource question does not distribute choice over the hidden entrances. -/
theorem public_cell {H P : Type*} (legal : H → P → Prop) (cost : P → Stock I)
    (U : Set H) (hne : U.Nonempty) (s : Stock I) :
    PaidContinuation.Common (fun h p => legal h p ∧ Covers s (cost p)) U ↔
    Offers {d | ∃ p, cost p = d ∧ ∀ h ∈ U, legal h p} s := by
  constructor
  · rintro ⟨p,h⟩
    exact ⟨cost p, ⟨p,rfl,fun x hx => (h x hx).1⟩,(h hne.choose hne.choose_spec).2⟩
  · rintro ⟨_,⟨p,rfl,h⟩,hc⟩
    exact ⟨p, fun x hx => ⟨h x hx,hc⟩⟩

/-- A destructive cut must touch every sufficient alternative. -/
theorem cut (a : Set (Stock I)) (fund : ℕ) (D : Set I) :
    ¬ Offers a ⟨Dᶜ,fund⟩ ↔ ∀ x ∈ a, x.cash ≤ fund → ∃ i ∈ x.ways, i ∈ D := by
  classical
  constructor
  · intro h x hx hw
    by_contra no
    exact h ⟨x,hx,fun i hi hd => no ⟨i,hi,hd⟩,hw⟩
  · rintro h ⟨x,hx,sub,fee⟩
    obtain ⟨i,hi,hd⟩ := h x hx fee
    exact sub hi hd

/-- A phase checks a guard before its actual debit. -/
structure Phase where
  guard : ℕ
  debit : ℕ

def before (p : Phase) (tail : ℕ) := max p.guard (p.debit + tail)

theorem preimage (p : Phase) (r k : ℕ) :
    before p k ≤ r ↔ p.guard ≤ r ∧ p.debit ≤ r ∧ k ≤ r - p.debit := by
  unfold before
  omega

theorem concatenate (p q : Phase) (k : ℕ) :
    before ⟨before p q.guard,p.debit+q.debit⟩ k = before p (before q k) := by
  simp only [before]
  omega

theorem alternative (p q : Phase) (k r : ℕ) :
    max (before p k) (before q k) ≤ r ↔ before p k ≤ r ∧ before q k ≤ r :=
  max_le_iff

end MengLi.Requirement

