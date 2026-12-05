import CGBAxioms.GenerativeCausalDomain.V1D_ChangeAlgebraAndLearning

/-!
# V1E: Cross-Type Structural Edits, Non-Linear Value Pullback & Non-Flat ωQBS Change Propagation

This module implements **Step 1E** of the Open Generative Causal Domain program,
closing the three remaining theoretical gaps identified in `V1D_ChangeAlgebraAndLearning`:

1. **Cross-Type Structural Edit Category (`TypedEditCategory`)**:
   Generalizes intra-type `ChangeAction` (`X × ΔX → X`) to a genuine cross-type
   edit category (`δ : X → Y`) with state-dependent validity (`Valid e x`), edit
   composition, semantic transport (`TypedEditFunctor`), an embedding of total
   endomorphism edits back into `ChangeAction`, and a concrete causal port-signature
   editing category (`portSignatureEditCat`) supporting port addition, removal,
   conditional concept splitting, and port flipping.

2. **Generalized Non-Linear Value Pullback & Factored Reverse Propagation**:
   Defines `changePullback` directly on `ChangeDeriv` (`fₓ^* V (δx) = V (D_f (x, δx))`)
   with no vector-space or linearity assumption, proves compositionality and exact
   non-differentiable loss pullback (`changePullback_exact_loss_diff`), extends pullback
   to cross-type edits (`editPullback`), instantiates non-linear discrete Boolean
   pullback (`boolAnd_pullback_exact`), and proves via `OpStepMachine` that factored
   reverse table pullback (`L * k + m` steps) strictly beats forward candidate-by-candidate
   rollout (`m * L` steps) while documenting the `2 ^ n` unstructured edit boundary.

3. **Non-Flat `OmegaQBS` Change Algebra & Fixed-Point Change Propagation**:
   Constructs strict partial change actions on `OmegaQBS.liftPart`, genuinely
   non-flat infinite-chain `OmegaQBS.piNat` spaces (`piNat_part_strictly_ascending_chain`),
   `OmegaQBSChangeDeriv`, the general Kleene fixed-point propagation theorem
   `omegaQbs_lfp_change_propagation`, and a concrete recursive witness
   `nonflat_recursive_nonzero_change_propagation` demonstrating non-zero change
   propagation into a non-flat recursive domain fixed point.
-/

namespace CGB.GenerativeCausalDomain

open scoped BigOperators
open OmegaCompletePartialOrder

section CrossTypeStructuralEdits

/-- Cross-type edit category with state-dependent validity and typed semantic transport.
Unlike `TypedChangeSystem` (which models intra-type updates `X × ΔX → X`), an edit
`e : Edit X Y` can change the underlying carrier type `Carrier X → Carrier Y`. -/
structure TypedEditCategory (Obj : Type*) where
  Carrier : Obj → Type*
  Edit : Obj → Obj → Type*
  Valid : {X Y : Obj} → Edit X Y → Carrier X → Prop
  idEdit : (X : Obj) → Edit X X
  compEdit : {X Y Z : Obj} → Edit X Y → Edit Y Z → Edit X Z
  apply : {X Y : Obj} → (e : Edit X Y) → (x : Carrier X) → Valid e x → Carrier Y
  valid_id : ∀ (X : Obj) (x : Carrier X), Valid (idEdit X) x
  apply_id : ∀ (X : Obj) (x : Carrier X), apply (idEdit X) x (valid_id X x) = x
  valid_comp : ∀ {X Y Z : Obj} (e₁ : Edit X Y) (e₂ : Edit Y Z) (x : Carrier X)
    (h₁ : Valid e₁ x), Valid e₂ (apply e₁ x h₁) → Valid (compEdit e₁ e₂) x
  apply_comp : ∀ {X Y Z : Obj} (e₁ : Edit X Y) (e₂ : Edit Y Z) (x : Carrier X)
    (h₁ : Valid e₁ x) (h₂ : Valid e₂ (apply e₁ x h₁)),
    apply (compEdit e₁ e₂) x (valid_comp e₁ e₂ x h₁ h₂) =
      apply e₂ (apply e₁ x h₁) h₂
  comp_id_left : ∀ {X Y : Obj} (e : Edit X Y), compEdit (idEdit X) e = e
  comp_id_right : ∀ {X Y : Obj} (e : Edit X Y), compEdit e (idEdit Y) = e
  comp_assoc : ∀ {W X Y Z : Obj} (e₁ : Edit W X) (e₂ : Edit X Y) (e₃ : Edit Y Z),
    compEdit (compEdit e₁ e₂) e₃ = compEdit e₁ (compEdit e₂ e₃)

/-- Every total intra-type endomorphism submonoid of a `TypedEditCategory` recovers
a standard `ChangeAction`. -/
def TypedEditCategory.endoChangeAction {Obj : Type*} (C : TypedEditCategory Obj) (X : Obj) :
    ChangeAction (C.Carrier X) { e : C.Edit X X // ∀ x, C.Valid e x } where
  zero := ⟨C.idEdit X, C.valid_id X⟩
  comp d₁ d₂ := ⟨C.compEdit d₁.1 d₂.1, fun x => C.valid_comp d₁.1 d₂.1 x (d₁.2 x) (d₂.2 _)⟩
  act x d := C.apply d.1 x (d.2 x)
  act_zero x := C.apply_id X x
  act_comp x d₁ d₂ := C.apply_comp d₁.1 d₂.1 x (d₁.2 x) (d₂.2 _)
  zero_comp d := Subtype.ext (C.comp_id_left d.1)
  comp_zero d := Subtype.ext (C.comp_id_right d.1)
  comp_assoc d₁ d₂ d₃ := Subtype.ext (C.comp_assoc d₁.1 d₂.1 d₃.1)

/-- Structure-preserving cross-type transport functor between two `TypedEditCategory`
systems: generalizes `ChangeDeriv` to edits whose source and target types may differ. -/
structure TypedEditFunctor {Obj₁ Obj₂ : Type*}
    (C : TypedEditCategory Obj₁) (D : TypedEditCategory Obj₂) where
  mapObj : Obj₁ → Obj₂
  mapVal : {X : Obj₁} → C.Carrier X → D.Carrier (mapObj X)
  mapEdit : {X Y : Obj₁} → C.Edit X Y → D.Edit (mapObj X) (mapObj Y)
  map_id : ∀ X : Obj₁, mapEdit (C.idEdit X) = D.idEdit (mapObj X)
  map_comp : ∀ {X Y Z : Obj₁} (e₁ : C.Edit X Y) (e₂ : C.Edit Y Z),
    mapEdit (C.compEdit e₁ e₂) = D.compEdit (mapEdit e₁) (mapEdit e₂)
  map_valid : ∀ {X Y : Obj₁} (e : C.Edit X Y) (x : C.Carrier X),
    C.Valid e x → D.Valid (mapEdit e) (mapVal x)
  transport_law : ∀ {X Y : Obj₁} (e : C.Edit X Y) (x : C.Carrier X) (hv : C.Valid e x),
    mapVal (C.apply e x hv) = D.apply (mapEdit e) (mapVal x) (map_valid e x hv)

/-- Generalized cross-type chain rule: composition of `TypedEditFunctor`s. -/
def TypedEditFunctor.comp {Obj₁ Obj₂ Obj₃ : Type*}
    {C : TypedEditCategory Obj₁} {D : TypedEditCategory Obj₂} {E : TypedEditCategory Obj₃}
    (G : TypedEditFunctor D E) (F : TypedEditFunctor C D) :
    TypedEditFunctor C E where
  mapObj X := G.mapObj (F.mapObj X)
  mapVal x := G.mapVal (F.mapVal x)
  mapEdit e := G.mapEdit (F.mapEdit e)
  map_id X := by rw [F.map_id, G.map_id]
  map_comp e₁ e₂ := by rw [F.map_comp, G.map_comp]
  map_valid e x hv := G.map_valid (F.mapEdit e) (F.mapVal x) (F.map_valid e x hv)
  transport_law e x hv := by
    rw [F.transport_law e x hv,
      G.transport_law (F.mapEdit e) (F.mapVal x) (F.map_valid e x hv)]

/-- State-guarded causal port-signature edit between arity `m` and arity `n`. -/
@[ext]
structure GuardedPortEdit (m n : ℕ) where
  guard : (Fin m → Bool) → Prop
  fn : (Fin m → Bool) → (Fin n → Bool)

/-- Concrete `TypedEditCategory ℕ` where object `n` carries `n`-port Boolean states
`Fin n → Bool` and morphisms are guarded structural port edits `m → n`. -/
def portSignatureEditCat : TypedEditCategory ℕ where
  Carrier n := Fin n → Bool
  Edit m n := GuardedPortEdit m n
  Valid e x := e.guard x
  idEdit _ := ⟨fun _ => True, id⟩
  compEdit e₁ e₂ := ⟨fun x => e₁.guard x ∧ e₂.guard (e₁.fn x), e₂.fn ∘ e₁.fn⟩
  apply e x _ := e.fn x
  valid_id _ _ := trivial
  apply_id _ _ := rfl
  valid_comp _ _ _ h₁ h₂ := ⟨h₁, h₂⟩
  apply_comp _ _ _ _ _ := rfl
  comp_id_left e := by ext x <;> simp
  comp_id_right e := by ext x <;> simp
  comp_assoc e₁ e₂ e₃ := by ext x <;> simp [and_assoc]

/-- Add a new causal port initialized to `b`, changing arity `m → m + 1`. -/
def addPortEdit (m : ℕ) (b : Bool) : GuardedPortEdit m (m + 1) where
  guard _ := True
  fn x := Fin.snoc x b

/-- Remove the last causal port, changing arity `m + 1 → m`. -/
def dropLastPortEdit (m : ℕ) : GuardedPortEdit (m + 1) m where
  guard _ := True
  fn x i := x i.castSucc

/-- Split causal port `k`, valid ONLY in states where port `k` is currently active
(`x k = true`). -/
def splitConceptEdit (m : ℕ) (k : Fin m) : GuardedPortEdit m (m + 1) where
  guard x := x k = true
  fn x := Fin.snoc x (x k)

/-- Flip single causal port `k` in place (`m → m`). -/
def flipPortEdit (m : ℕ) (k : Fin m) : GuardedPortEdit m m where
  guard _ := True
  fn x := Function.update x k (!(x k))

/-- State-dependent legality theorem: splitting concept `k` is legal iff `x k = true`. -/
theorem splitConcept_valid_iff {m : ℕ} (k : Fin m) (x : Fin m → Bool) :
    portSignatureEditCat.Valid (splitConceptEdit m k) x ↔ x k = true :=
  Iff.rfl

/-- Adding a port and then dropping it commutes back to the original state along
cross-type composition in `portSignatureEditCat`. -/
theorem addPort_dropLastPort_transport (m : ℕ) (b : Bool) (x : Fin m → Bool) :
    portSignatureEditCat.apply
      (portSignatureEditCat.compEdit (addPortEdit m b) (dropLastPortEdit m))
      x ⟨trivial, trivial⟩ = x := by
  funext i
  exact Fin.snoc_castSucc (α := fun _ => Bool) b x i

/-- Cross-type port addition strictly alters the state-space cardinality (`2^m → 2^(m+1)`). -/
theorem addPort_changes_type_card (m : ℕ) :
    Fintype.card (Fin (m + 1) → Bool) = 2 * Fintype.card (Fin m → Bool) := by
  simp [pow_succ']

end CrossTypeStructuralEdits

section NonlinearValuePullback

/-- Generalized non-linear value pullback along a `ChangeDeriv`:
`fₓ^* V (δa) = V (D_f(a, δa))`. Requires NO vector-space or linearity structure. -/
def changePullback {A ΔA B ΔB R : Type*}
    {cA : ChangeAction A ΔA} {cB : ChangeAction B ΔB} {f : A → B}
    (df : ChangeDeriv cA cB f) (V : ΔB → R) (a : A) (δa : ΔA) : R :=
  V (df.df a δa)

theorem changePullback_id {A ΔA R : Type*} (cA : ChangeAction A ΔA)
    (V : ΔA → R) (a : A) (δa : ΔA) :
    changePullback (ChangeDeriv.id cA) V a δa = V δa := rfl

theorem changePullback_comp {A ΔA B ΔB C ΔC R : Type*}
    {cA : ChangeAction A ΔA} {cB : ChangeAction B ΔB} {cC : ChangeAction C ΔC}
    {f : A → B} {g : B → C}
    (dg : ChangeDeriv cB cC g) (df : ChangeDeriv cA cB f)
    (V : ΔC → R) (a : A) (δa : ΔA) :
    changePullback (ChangeDeriv.comp dg df) V a δa =
      changePullback df (fun δb => changePullback dg V (f a) δb) a δa :=
  rfl

theorem changePullback_zero {A ΔA B ΔB R : Type*}
    {cA : ChangeAction A ΔA} {cB : ChangeAction B ΔB} {f : A → B}
    (df : ChangeDeriv cA cB f) (V : ΔB → R) (a : A) :
    changePullback df V a cA.zero = V cB.zero := by
  dsimp [changePullback]
  rw [df.map_zero]

/-- Exact loss-difference pullback law for an arbitrary (possibly discontinuous/discrete)
objective `L : B → ℝ`. -/
theorem changePullback_exact_loss_diff {A ΔA B ΔB : Type*}
    {cA : ChangeAction A ΔA} {cB : ChangeAction B ΔB} {f : A → B}
    (df : ChangeDeriv cA cB f) (L : B → ℝ) (a : A) (δa : ΔA) :
    changePullback df (fun δb => L (cB.act (f a) δb) - L (f a)) a δa =
      L (f (cA.act a δa)) - L (f a) := by
  dsimp [changePullback]
  rw [df.change_law]

/-- Value pullback along a cross-type `TypedEditFunctor`. -/
def editPullback {Obj₁ Obj₂ : Type*}
    {C : TypedEditCategory Obj₁} {D : TypedEditCategory Obj₂}
    {R : Type*} (F : TypedEditFunctor C D)
    (V : {A B : Obj₂} → D.Carrier A → D.Edit A B → R)
    {X Y : Obj₁} (x : C.Carrier X) (e : C.Edit X Y) : R :=
  V (F.mapVal x) (F.mapEdit e)

theorem editPullback_comp {Obj₁ Obj₂ Obj₃ : Type*}
    {C : TypedEditCategory Obj₁} {D : TypedEditCategory Obj₂} {E : TypedEditCategory Obj₃}
    {R : Type*} (G : TypedEditFunctor D E) (F : TypedEditFunctor C D)
    (V : {A B : Obj₃} → E.Carrier A → E.Edit A B → R)
    {X Y : Obj₁} (x : C.Carrier X) (e : C.Edit X Y) :
    editPullback (TypedEditFunctor.comp G F) V x e =
      editPullback F (fun y e' => editPullback G V y e') x e :=
  rfl

/-- Concrete `ChangeDeriv` for non-linear Boolean conjunction under joint XOR perturbations. -/
def boolAndChangeDeriv :
    ChangeDeriv (ChangeAction.hybridProd ChangeAction.discreteXor ChangeAction.discreteXor)
      ChangeAction.discreteXor boolAnd where
  df p δ := boolAndJointDeriv p δ
  map_zero p := by
    rcases p with ⟨p1, p2⟩
    cases p1 <;> cases p2 <;> rfl
  change_law p δ := bool_and_exact_joint_change p δ
  map_comp p δ₁ δ₂ := by
    rcases p with ⟨p1, p2⟩
    rcases δ₁ with ⟨a1, a2⟩
    rcases δ₂ with ⟨b1, b2⟩
    cases p1 <;> cases p2 <;> cases a1 <;> cases a2 <;> cases b1 <;> cases b2 <;> rfl

/-- Exact discrete value pullback for `boolAnd` against any objective `V : Bool → ℝ`. -/
theorem boolAnd_pullback_exact (V : Bool → ℝ) (p δ : Bool × Bool) :
    changePullback boolAndChangeDeriv V p δ =
      V (xor (boolAnd p) (boolAnd (xor p.1 δ.1, xor p.2 δ.2))) := by
  dsimp [changePullback, boolAndChangeDeriv]
  rw [bool_and_exact_joint_change]
  rcases boolAnd p with _ | _ <;> rcases boolAndJointDeriv p δ with _ | _ <;> rfl

/-- Unstructured `n`-bit edit space grows exponentially (`2 ^ n`), motivating factored
finite-summary reverse propagation over brute-force unstructured enumeration. -/
theorem unstructured_bool_edit_space_exp (n : ℕ) :
    Fintype.card (Fin n → Bool) = 2 ^ n := by
  simp

section FactoredReversePullback

/-- Forward propagation along a depth-`L` factored transition chain (`rem` layers left
starting at layer `i`, `i + rem = L`). -/
def forwardAt {L k : ℕ} (layers : Fin L → (Fin k → Fin k)) :
    (i rem : ℕ) → i + rem = L → Fin k → Fin k
  | _, 0, _, x => x
  | i, rem + 1, hi, x =>
    have hlt : i < L := by omega
    forwardAt layers (i + 1) rem (by omega) (layers ⟨i, hlt⟩ x)

/-- Factored reverse value-table pullback from layer `L` back to layer `i`: pulls back
the `k`-entry summary table `V_end` across `rem` layers without rolling out `m` inputs. -/
def reverseTableAt {L k q : ℕ} (layers : Fin L → (Fin k → Fin k))
    (V_end : Fin k → ZMod (q + 1)) :
    (i rem : ℕ) → i + rem = L → (Fin k → ZMod (q + 1))
  | _, 0, _ => V_end
  | i, rem + 1, hi =>
    have hlt : i < L := by omega
    let V_next := reverseTableAt layers V_end (i + 1) rem (by omega)
    fun s => V_next (layers ⟨i, hlt⟩ s)

/-- Exact semantic equivalence between factored reverse value-table pullback and
per-candidate forward rollout. -/
theorem reverseTableAt_eq_forwardAt {L k q : ℕ}
    (layers : Fin L → (Fin k → Fin k)) (V_end : Fin k → ZMod (q + 1)) :
    ∀ (i rem : ℕ) (hi : i + rem = L) (x : Fin k),
      reverseTableAt layers V_end i rem hi x =
        V_end (forwardAt layers i rem hi x) := by
  intro i rem
  induction rem generalizing i with
  | zero =>
    intro hi x
    rfl
  | succ rem ih =>
    intro hi x
    have hlt : i < L := by omega
    change (reverseTableAt layers V_end (i + 1) rem (by omega)) (layers ⟨i, hlt⟩ x) =
      V_end (forwardAt layers (i + 1) rem (by omega) (layers ⟨i, hlt⟩ x))
    exact ih (i + 1) (by omega) (layers ⟨i, hlt⟩ x)

/-- Operations for forward candidate-by-candidate evaluation (`fwdStep`) vs
reverse table pullback + `O(1)` per-candidate lookup (`revFill`, `revLookup`). -/
inductive ChainPullbackOp
  | fwdStep
  | revFill
  | revLookup
  deriving DecidableEq

private def castTraceE {Op State : Type*} {step : Op → State → State}
    {s₁ s₁' s₂ : State} (h : s₁ = s₁') (t : LegalTrace step s₁' s₂) :
    LegalTrace step s₁ s₂ := h ▸ t

private theorem castTraceE_steps {Op State : Type*} {step : Op → State → State}
    {s₁ s₁' s₂ : State} (h : s₁ = s₁') (t : LegalTrace step s₁' s₂) :
    (castTraceE h t).steps = t.steps := by
  cases h; rfl

private def appendTraceE {Op State : Type*} {step : Op → State → State} :
    {s₀ s₁ s₂ : State} →
      LegalTrace step s₀ s₁ → LegalTrace step s₁ s₂ → LegalTrace step s₀ s₂
  | _, _, _, .halt, t₂ => t₂
  | _, _, _, .cons op t₁, t₂ => LegalTrace.cons op (appendTraceE t₁ t₂)

private theorem appendTraceE_steps {Op State : Type*} {step : Op → State → State} :
    ∀ {s₀ s₁ s₂ : State} (t₁ : LegalTrace step s₀ s₁) (t₂ : LegalTrace step s₁ s₂),
      (appendTraceE t₁ t₂).steps = t₁.steps + t₂.steps
  | _, _, _, .halt, t₂ => by simp [appendTraceE, LegalTrace.steps]
  | _, _, _, .cons op t₁, t₂ => by
    simp only [appendTraceE, LegalTrace.steps, appendTraceE_steps t₁ t₂]
    omega

/-- State for naive forward evaluation machine over `m` candidates and depth `L`. -/
structure FwdBatchState (L k m q : ℕ) where
  layers : Fin L → (Fin k → Fin k)
  cands : Fin m → Fin k
  V_end : Fin k → ZMod (q + 1)
  candIdx : ℕ
  layerIdx : ℕ
  cur : Fin k
  acc : Fin m → ZMod (q + 1)

private def fwdBatchStep {L k m q : ℕ} (hm : 0 < m) :
    ChainPullbackOp → FwdBatchState L k m q → FwdBatchState L k m q
  | .fwdStep, s =>
    if hc : s.candIdx < m then
      if hl : s.layerIdx < L then
        let nxt := s.layers ⟨s.layerIdx, hl⟩ s.cur
        if _hlast : s.layerIdx + 1 < L then
          { s with layerIdx := s.layerIdx + 1, cur := nxt }
        else
          let acc' := Function.update s.acc ⟨s.candIdx, hc⟩ (s.V_end nxt)
          let nextCur :=
            if hn : s.candIdx + 1 < m then s.cands ⟨s.candIdx + 1, hn⟩ else s.cands ⟨0, hm⟩
          { s with candIdx := s.candIdx + 1, layerIdx := 0, cur := nextCur, acc := acc' }
      else s
    else s
  | _, s => s

private def fwdOneCandTrace {L k m q : ℕ} (hm : 0 < m) {candIdx : ℕ} (hc : candIdx < m)
    (layers : Fin L → (Fin k → Fin k)) (cands : Fin m → Fin k)
    (V_end : Fin k → ZMod (q + 1)) (acc : Fin m → ZMod (q + 1)) :
    (i rem : ℕ) → i + rem = L → rem ≥ 1 → (cur : Fin k) →
    Σ s_end : FwdBatchState L k m q,
      LegalTrace (fwdBatchStep hm) ⟨layers, cands, V_end, candIdx, i, cur, acc⟩ s_end
  | i, 1, hi, _, cur =>
    have hlt : i < L := by omega
    have hnot : ¬ i + 1 < L := by omega
    let nxt := layers ⟨i, hlt⟩ cur
    let acc' := Function.update acc ⟨candIdx, hc⟩ (V_end nxt)
    let nextCur := if hn : candIdx + 1 < m then cands ⟨candIdx + 1, hn⟩ else cands ⟨0, hm⟩
    let s_end : FwdBatchState L k m q :=
      ⟨layers, cands, V_end, candIdx + 1, 0, nextCur, acc'⟩
    have hstep : fwdBatchStep hm ChainPullbackOp.fwdStep
        ⟨layers, cands, V_end, candIdx, i, cur, acc⟩ = s_end := by
      simp [fwdBatchStep, hc, hlt, hnot, s_end, nxt, acc', nextCur]
    ⟨s_end, LegalTrace.cons ChainPullbackOp.fwdStep (castTraceE hstep LegalTrace.halt)⟩
  | i, rem + 2, hi, _, cur =>
    have hlt : i < L := by omega
    have hnext_lt : i + 1 < L := by omega
    let nxt := layers ⟨i, hlt⟩ cur
    let rest := fwdOneCandTrace hm hc layers cands V_end acc (i + 1) (rem + 1)
      (by omega) (Nat.succ_pos _) nxt
    have hstep : fwdBatchStep hm ChainPullbackOp.fwdStep
        ⟨layers, cands, V_end, candIdx, i, cur, acc⟩ =
        ⟨layers, cands, V_end, candIdx, i + 1, nxt, acc⟩ := by
      simp [fwdBatchStep, hc, hlt, hnext_lt, nxt]
    ⟨rest.1, LegalTrace.cons ChainPullbackOp.fwdStep (castTraceE hstep rest.2)⟩

private theorem fwdOneCandTrace_spec {L k m q : ℕ} (hm : 0 < m) {candIdx : ℕ} (hc : candIdx < m)
    (layers : Fin L → (Fin k → Fin k)) (cands : Fin m → Fin k)
    (V_end : Fin k → ZMod (q + 1)) (acc : Fin m → ZMod (q + 1)) :
    ∀ (i rem : ℕ) (hi : i + rem = L) (hrem : rem ≥ 1) (cur : Fin k),
      (fwdOneCandTrace hm hc layers cands V_end acc i rem hi hrem cur).1 =
        ⟨layers, cands, V_end, candIdx + 1, 0,
          if hn : candIdx + 1 < m then cands ⟨candIdx + 1, hn⟩ else cands ⟨0, hm⟩,
          Function.update acc ⟨candIdx, hc⟩
            (V_end (forwardAt layers i rem hi cur))⟩ ∧
      (fwdOneCandTrace hm hc layers cands V_end acc i rem hi hrem cur).2.steps = rem := by
  intro i rem
  induction rem generalizing i with
  | zero =>
    intro _ hrem
    omega
  | succ rem' ih =>
    intro hi hrem cur
    cases rem' with
    | zero =>
      simp only [fwdOneCandTrace, LegalTrace.steps, castTraceE_steps, and_true]
      rfl
    | succ r =>
      have hlt : i < L := by omega
      rcases ih (i + 1) (by omega) (Nat.succ_pos _) (layers ⟨i, hlt⟩ cur) with
        ⟨h1, h2⟩
      refine ⟨?_, ?_⟩
      · change (fwdOneCandTrace hm hc layers cands V_end acc (i + 1) (r + 1) _ _ _).1 = _
        rw [h1]
        rfl
      · simp only [fwdOneCandTrace, LegalTrace.steps, castTraceE_steps]
        exact congrArg (· + 1) h2

private def fwdAllCandTrace {L k m q : ℕ} (hm : 0 < m) (hL : 1 ≤ L)
    (layers : Fin L → (Fin k → Fin k)) (cands : Fin m → Fin k)
    (V_end : Fin k → ZMod (q + 1)) :
    (j remCand : ℕ) → j + remCand = m → (cur : Fin k) →
    (hcur : ∀ hj : j < m, cur = cands ⟨j, hj⟩) →
    (acc : Fin m → ZMod (q + 1)) →
    Σ s_end : FwdBatchState L k m q,
      LegalTrace (fwdBatchStep hm) ⟨layers, cands, V_end, j, 0, cur, acc⟩ s_end
  | j, 0, hj, cur, _, acc =>
    have heq : (⟨layers, cands, V_end, j, 0, cur, acc⟩ : FwdBatchState L k m q) =
        ⟨layers, cands, V_end, m, 0, cur, acc⟩ := by
      simp [show j = m from hj]
    ⟨⟨layers, cands, V_end, m, 0, cur, acc⟩, castTraceE heq LegalTrace.halt⟩
  | j, rem + 1, hj, cur, hcur, acc =>
    have hjm : j < m := by omega
    let seg := fwdOneCandTrace hm hjm layers cands V_end acc 0 L (zero_add L) hL cur
    let hspec := fwdOneCandTrace_spec hm hjm layers cands V_end acc 0 L (zero_add L) hL cur
    let nextCur := if hn : j + 1 < m then cands ⟨j + 1, hn⟩ else cands ⟨0, hm⟩
    let nextAcc := Function.update acc ⟨j, hjm⟩ (V_end (forwardAt layers 0 L (zero_add L) cur))
    let tail := fwdAllCandTrace hm hL layers cands V_end (j + 1) rem (by omega) nextCur
      (fun hn => by simp [nextCur, hn]) nextAcc
    ⟨tail.1, appendTraceE seg.2 (castTraceE hspec.1 tail.2)⟩

private theorem fwdAllCandTrace_spec {L k m q : ℕ} (hm : 0 < m) (hL : 1 ≤ L)
    (layers : Fin L → (Fin k → Fin k)) (cands : Fin m → Fin k)
    (V_end : Fin k → ZMod (q + 1)) :
    ∀ (j remCand : ℕ) (hj : j + remCand = m) (cur : Fin k)
      (hcur : ∀ hj : j < m, cur = cands ⟨j, hj⟩) (acc : Fin m → ZMod (q + 1)),
      (fwdAllCandTrace hm hL layers cands V_end j remCand hj cur hcur acc).1.acc =
        (fun idx : Fin m =>
          if j ≤ (idx : ℕ) then V_end (forwardAt layers 0 L (zero_add L) (cands idx))
          else acc idx) ∧
      (fwdAllCandTrace hm hL layers cands V_end j remCand hj cur hcur acc).2.steps =
        remCand * L := by
  intro j remCand
  induction remCand generalizing j with
  | zero =>
    intro hj cur hcur acc
    have hjm : j = m := by omega
    refine ⟨?_, ?_⟩
    · funext idx
      have hnot : ¬ j ≤ (idx : ℕ) := by
        have := idx.isLt
        omega
      simp only [fwdAllCandTrace, hnot, ↓reduceIte]
    · simp only [fwdAllCandTrace, castTraceE_steps, LegalTrace.steps, Nat.zero_mul]
  | succ rem ih =>
    intro hj cur hcur acc
    have hjm : j < m := by omega
    have hspec := fwdOneCandTrace_spec hm hjm layers cands V_end acc 0 L (zero_add L) hL cur
    let nextCur := if hn : j + 1 < m then cands ⟨j + 1, hn⟩ else cands ⟨0, hm⟩
    let nextAcc := Function.update acc ⟨j, hjm⟩ (V_end (forwardAt layers 0 L (zero_add L) cur))
    rcases ih (j + 1) (by omega) nextCur (fun hn => by simp [nextCur, hn]) nextAcc with
      ⟨hacc, hsteps⟩
    refine ⟨?_, ?_⟩
    · change (fwdAllCandTrace hm hL layers cands V_end (j + 1) rem _ nextCur _ nextAcc).1.acc = _
      rw [hacc]
      funext idx
      by_cases hjidx : idx = ⟨j, hjm⟩
      · subst hjidx
        simp [nextAcc, hcur hjm]
      · have hjne : (idx : ℕ) ≠ j := fun h => hjidx (Fin.ext h)
        by_cases hle : j ≤ (idx : ℕ)
        · have hle1 : j + 1 ≤ (idx : ℕ) := Nat.lt_of_le_of_ne hle (Ne.symm hjne)
          simp [hle, hle1]
        · have hgt1 : ¬ j + 1 ≤ (idx : ℕ) := by omega
          simp [hle, hgt1, nextAcc, Function.update_of_ne hjidx]
    · dsimp only [fwdAllCandTrace]
      dsimp only [nextCur, nextAcc] at hsteps
      erw [appendTraceE_steps, castTraceE_steps, hspec.2, hsteps]
      ring

/-- Naive candidate-by-candidate forward rollout machine (`m * L` unit steps). -/
def forwardBatchOpMachine (L k m q : ℕ) (hL : 1 ≤ L) (hm : 0 < m) :
    OpStepMachine ChainPullbackOp
      ((Fin L → (Fin k → Fin k)) × (Fin m → Fin k) × (Fin k → ZMod (q + 1)))
      (Fin m → ZMod (q + 1)) where
  State := FwdBatchState L k m q
  initState x := ⟨x.1, x.2.1, x.2.2, 0, 0, x.2.1 ⟨0, hm⟩, fun _ => 0⟩
  step := fwdBatchStep hm
  opCost _ := 1
  opCost_nonneg _ := zero_le_one
  run x :=
    let res := fwdAllCandTrace hm hL x.1 x.2.1 x.2.2 0 m (zero_add m) (x.2.1 ⟨0, hm⟩)
      (fun _ => rfl) (fun _ => 0)
    ⟨res.1, res.2⟩
  readout s := ExecOutcome.completed (NoiseDist.dirac s.acc)

/-- State for factored reverse table pullback machine: fills `L` backward `k`-entry
layers (`L * k` steps), then looks up `m` candidates in `O(1)` per candidate (`m` steps). -/
structure RevPullbackState (L k m q : ℕ) where
  layers : Fin L → (Fin k → Fin k)
  cands : Fin m → Fin k
  table : Fin k → ZMod (q + 1)
  tempRow : Fin k → ZMod (q + 1)
  leftRem : ℕ
  kIdx : ℕ
  lookupIdx : ℕ
  acc : Fin m → ZMod (q + 1)

private def revPullbackStep {L k m q : ℕ} :
    ChainPullbackOp → RevPullbackState L k m q → RevPullbackState L k m q
  | .revFill, s =>
    if hr : 1 ≤ s.leftRem then
      if hrev : s.leftRem ≤ L then
        if hk : s.kIdx < k then
          let layerPos : Fin L := ⟨s.leftRem - 1, by omega⟩
          let val := s.table (s.layers layerPos ⟨s.kIdx, hk⟩)
          let row' := Function.update s.tempRow ⟨s.kIdx, hk⟩ val
          if _hlast : s.kIdx + 1 < k then
            { s with kIdx := s.kIdx + 1, tempRow := row' }
          else
            { s with leftRem := s.leftRem - 1, kIdx := 0, table := row', tempRow := fun _ => 0 }
        else s
      else s
    else s
  | .revLookup, s =>
    if hj : s.lookupIdx < m then
      let val := s.table (s.cands ⟨s.lookupIdx, hj⟩)
      { s with lookupIdx := s.lookupIdx + 1,
               acc := Function.update s.acc ⟨s.lookupIdx, hj⟩ val }
    else s
  | .fwdStep, s => s

private def revOneLayerTrace {L k m q : ℕ} {leftRem : ℕ} (hk : 1 ≤ k)
    (hrev_pos : 1 ≤ leftRem) (hrev_le : leftRem ≤ L)
    (layers : Fin L → (Fin k → Fin k)) (cands : Fin m → Fin k)
    (table : Fin k → ZMod (q + 1)) (acc : Fin m → ZMod (q + 1)) :
    (ki remK : ℕ) → ki + remK = k → remK ≥ 1 → (tempRow : Fin k → ZMod (q + 1)) →
    Σ s_end : RevPullbackState L k m q,
      LegalTrace revPullbackStep
        ⟨layers, cands, table, tempRow, leftRem, ki, 0, acc⟩ s_end
  | ki, 1, hki, _, tempRow =>
    have hlt : ki < k := by omega
    have hnot : ¬ ki + 1 < k := by omega
    let layerPos : Fin L := ⟨leftRem - 1, by omega⟩
    let val := table (layers layerPos ⟨ki, hlt⟩)
    let row' := Function.update tempRow ⟨ki, hlt⟩ val
    let s_end : RevPullbackState L k m q :=
      ⟨layers, cands, row', fun _ => 0, leftRem - 1, 0, 0, acc⟩
    have hstep : revPullbackStep ChainPullbackOp.revFill
        ⟨layers, cands, table, tempRow, leftRem, ki, 0, acc⟩ = s_end := by
      simp [revPullbackStep, hrev_pos, hrev_le, hlt, hnot, s_end, layerPos, val, row']
    ⟨s_end, LegalTrace.cons ChainPullbackOp.revFill (castTraceE hstep LegalTrace.halt)⟩
  | ki, remK + 2, hki, _, tempRow =>
    have hlt : ki < k := by omega
    have hnext_lt : ki + 1 < k := by omega
    let layerPos : Fin L := ⟨leftRem - 1, by omega⟩
    let val := table (layers layerPos ⟨ki, hlt⟩)
    let row' := Function.update tempRow ⟨ki, hlt⟩ val
    let rest := revOneLayerTrace hk hrev_pos hrev_le layers cands table acc
      (ki + 1) (remK + 1) (by omega) (Nat.succ_pos _) row'
    have hstep : revPullbackStep ChainPullbackOp.revFill
        ⟨layers, cands, table, tempRow, leftRem, ki, 0, acc⟩ =
        ⟨layers, cands, table, row', leftRem, ki + 1, 0, acc⟩ := by
      simp [revPullbackStep, hrev_pos, hrev_le, hlt, hnext_lt, layerPos, val, row']
    ⟨rest.1, LegalTrace.cons ChainPullbackOp.revFill (castTraceE hstep rest.2)⟩

private theorem revOneLayerTrace_spec {L k m q : ℕ} {leftRem : ℕ} (hk : 1 ≤ k)
    (hrev_pos : 1 ≤ leftRem) (hrev_le : leftRem ≤ L)
    (layers : Fin L → (Fin k → Fin k)) (cands : Fin m → Fin k)
    (table : Fin k → ZMod (q + 1)) (acc : Fin m → ZMod (q + 1)) :
    ∀ (ki remK : ℕ) (hki : ki + remK = k) (hremK : remK ≥ 1)
      (tempRow : Fin k → ZMod (q + 1)),
      (revOneLayerTrace hk hrev_pos hrev_le layers cands table acc ki remK hki hremK tempRow).1 =
        ⟨layers, cands,
          (fun idx : Fin k =>
            if ki ≤ (idx : ℕ) then table (layers ⟨leftRem - 1, by omega⟩ idx) else tempRow idx),
          fun _ => 0, leftRem - 1, 0, 0, acc⟩ ∧
      (revOneLayerTrace hk hrev_pos hrev_le layers cands table acc
          ki remK hki hremK tempRow).2.steps =
        remK := by
  intro ki remK
  induction remK generalizing ki with
  | zero =>
    intro _ hremK
    omega
  | succ rem' ih =>
    intro hki hremK tempRow
    cases rem' with
    | zero =>
      have hlt : ki < k := by omega
      simp only [revOneLayerTrace, LegalTrace.steps, castTraceE_steps, and_true]
      congr 1
      funext idx
      by_cases hidx : idx = ⟨ki, hlt⟩
      · subst hidx
        simp
      · have hne : (idx : ℕ) ≠ ki := fun h => hidx (Fin.ext h)
        have hnot_le : ¬ ki ≤ (idx : ℕ) := by
          have := idx.isLt
          omega
        simp [Function.update_of_ne hidx, hnot_le]
    | succ r =>
      have hlt : ki < k := by omega
      let row' := Function.update tempRow ⟨ki, hlt⟩
        (table (layers ⟨leftRem - 1, by omega⟩ ⟨ki, hlt⟩))
      rcases ih (ki + 1) (by omega) (Nat.succ_pos _) row' with ⟨h1, h2⟩
      refine ⟨?_, ?_⟩
      · change (revOneLayerTrace hk hrev_pos hrev_le layers cands table acc
          (ki + 1) (r + 1) _ _ row').1 = _
        rw [h1]
        congr 1
        funext idx
        by_cases hidx : idx = ⟨ki, hlt⟩
        · subst hidx
          simp [row']
        · have hne : (idx : ℕ) ≠ ki := fun h => hidx (Fin.ext h)
          by_cases hle : ki ≤ (idx : ℕ)
          · have hle1 : ki + 1 ≤ (idx : ℕ) := Nat.lt_of_le_of_ne hle (Ne.symm hne)
            simp [hle, hle1]
          · have hgt1 : ¬ ki + 1 ≤ (idx : ℕ) := by omega
            simp [hle, hgt1, row', Function.update_of_ne hidx]
      · simp only [revOneLayerTrace, LegalTrace.steps, castTraceE_steps]
        exact congrArg (· + 1) h2

private def revAllLayersTrace {L k m q : ℕ} (hk : 1 ≤ k)
    (layers : Fin L → (Fin k → Fin k)) (cands : Fin m → Fin k)
    (V_end : Fin k → ZMod (q + 1)) (acc : Fin m → ZMod (q + 1)) :
    (leftRem : ℕ) → (hrev : leftRem ≤ L) → (table : Fin k → ZMod (q + 1)) →
    Σ s_end : RevPullbackState L k m q,
      LegalTrace revPullbackStep ⟨layers, cands, table, fun _ => 0, leftRem, 0, 0, acc⟩ s_end
  | 0, _, table => ⟨⟨layers, cands, table, fun _ => 0, 0, 0, 0, acc⟩, LegalTrace.halt⟩
  | leftRem + 1, hrev, table =>
    have hpos : 1 ≤ leftRem + 1 := Nat.succ_pos _
    let seg := revOneLayerTrace hk hpos hrev layers cands table acc 0 k (zero_add k) hk (fun _ => 0)
    let hspec := revOneLayerTrace_spec hk hpos hrev layers cands table acc 0 k (zero_add k) hk
      (fun _ => 0)
    let nextTab : Fin k → ZMod (q + 1) :=
      fun idx => table (layers ⟨leftRem, by omega⟩ idx)
    have hseg_eq : seg.1 =
        ⟨layers, cands, nextTab, fun _ => 0, leftRem, 0, 0, acc⟩ := by
      rw [hspec.1]
      congr 1
    let tail := revAllLayersTrace hk layers cands V_end acc leftRem (Nat.le_of_succ_le hrev) nextTab
    ⟨tail.1, appendTraceE seg.2 (castTraceE hseg_eq tail.2)⟩

private theorem revAllLayersTrace_spec {L k m q : ℕ} (hk : 1 ≤ k)
    (layers : Fin L → (Fin k → Fin k)) (cands : Fin m → Fin k)
    (V_end : Fin k → ZMod (q + 1)) (acc : Fin m → ZMod (q + 1)) :
    ∀ (leftRem done : ℕ) (hsum : leftRem + done = L) (table : Fin k → ZMod (q + 1)),
      (table = reverseTableAt layers V_end leftRem done hsum) →
      (revAllLayersTrace hk layers cands V_end acc leftRem (by omega) table).1 =
        ⟨layers, cands, reverseTableAt layers V_end 0 L (zero_add L),
          fun _ => 0, 0, 0, 0, acc⟩ ∧
      (revAllLayersTrace hk layers cands V_end acc leftRem (by omega) table).2.steps =
        leftRem * k := by
  intro leftRem
  induction leftRem with
  | zero =>
    intro done hsum table htab
    have hdone : done = L := by omega
    subst done
    refine ⟨?_, by simp [revAllLayersTrace, LegalTrace.steps]⟩
    change (⟨layers, cands, table, fun _ => 0, 0, 0, 0, acc⟩ : RevPullbackState L k m q) = _
    rw [htab]
  | succ leftRem ih =>
    intro done hsum table htab
    have hrev : leftRem + 1 ≤ L := by omega
    have hpos : 1 ≤ leftRem + 1 := Nat.succ_pos _
    have hspec := revOneLayerTrace_spec hk hpos hrev layers cands table acc 0 k (zero_add k) hk
      (fun _ => 0)
    let nextTab : Fin k → ZMod (q + 1) := fun idx => table (layers ⟨leftRem, by omega⟩ idx)
    have hnext_eq :
        nextTab = reverseTableAt layers V_end leftRem (done + 1) (by omega) := by
      funext idx
      dsimp [nextTab]
      rw [htab]
      rfl
    rcases ih (done + 1) (by omega) nextTab hnext_eq with ⟨ht1, ht2⟩
    refine ⟨ht1, ?_⟩
    dsimp only [nextTab] at ht2
    simp only [revAllLayersTrace, appendTraceE_steps, castTraceE_steps, hspec.2, ht2]
    ring

private def revLookupTrace {L k m q : ℕ}
    (layers : Fin L → (Fin k → Fin k)) (cands : Fin m → Fin k)
    (table : Fin k → ZMod (q + 1)) :
    (j remM : ℕ) → j + remM = m → (acc : Fin m → ZMod (q + 1)) →
    Σ s_end : RevPullbackState L k m q,
      LegalTrace revPullbackStep ⟨layers, cands, table, fun _ => 0, 0, 0, j, acc⟩ s_end
  | j, 0, hj, acc =>
    have heq : (⟨layers, cands, table, fun _ => 0, 0, 0, j, acc⟩ : RevPullbackState L k m q) =
        ⟨layers, cands, table, fun _ => 0, 0, 0, m, acc⟩ := by
      simp [show j = m from hj]
    ⟨⟨layers, cands, table, fun _ => 0, 0, 0, m, acc⟩, castTraceE heq LegalTrace.halt⟩
  | j, remM + 1, hj, acc =>
    have hjm : j < m := by omega
    let acc' := Function.update acc ⟨j, hjm⟩ (table (cands ⟨j, hjm⟩))
    let rest := revLookupTrace layers cands table (j + 1) remM (by omega) acc'
    have hstep : revPullbackStep ChainPullbackOp.revLookup
        ⟨layers, cands, table, fun _ => 0, 0, 0, j, acc⟩ =
        ⟨layers, cands, table, fun _ => 0, 0, 0, j + 1, acc'⟩ := by
      simp [revPullbackStep, hjm, acc']
    ⟨rest.1, LegalTrace.cons ChainPullbackOp.revLookup (castTraceE hstep rest.2)⟩

private theorem revLookupTrace_spec {L k m q : ℕ}
    (layers : Fin L → (Fin k → Fin k)) (cands : Fin m → Fin k)
    (table : Fin k → ZMod (q + 1)) :
    ∀ (j remM : ℕ) (hj : j + remM = m) (acc : Fin m → ZMod (q + 1)),
      (revLookupTrace layers cands table j remM hj acc).1.acc =
        (fun idx : Fin m => if j ≤ (idx : ℕ) then table (cands idx) else acc idx) ∧
      (revLookupTrace layers cands table j remM hj acc).2.steps = remM := by
  intro j remM
  induction remM generalizing j with
  | zero =>
    intro hj acc
    have hjm : j = m := by omega
    refine ⟨?_, ?_⟩
    · funext idx
      have hnot : ¬ j ≤ (idx : ℕ) := by
        have := idx.isLt
        omega
      simp only [revLookupTrace, hnot, ↓reduceIte]
    · simp only [revLookupTrace, castTraceE_steps, LegalTrace.steps]
  | succ rem ih =>
    intro hj acc
    have hjm : j < m := by omega
    let acc' := Function.update acc ⟨j, hjm⟩ (table (cands ⟨j, hjm⟩))
    rcases ih (j + 1) (by omega) acc' with ⟨h1, h2⟩
    refine ⟨?_, ?_⟩
    · simp only [revLookupTrace]
      rw [h1]
      funext idx
      by_cases hidx : idx = ⟨j, hjm⟩
      · subst hidx
        simp [acc']
      · have hne : (idx : ℕ) ≠ j := fun h => hidx (Fin.ext h)
        by_cases hle : j ≤ (idx : ℕ)
        · have hle1 : j + 1 ≤ (idx : ℕ) := Nat.lt_of_le_of_ne hle (Ne.symm hne)
          simp [hle, hle1]
        · have hgt1 : ¬ j + 1 ≤ (idx : ℕ) := by omega
          simp [hle, hgt1, acc', Function.update_of_ne hidx]
    · simp only [revLookupTrace, LegalTrace.steps, castTraceE_steps]
      exact congrArg (· + 1) h2

/-- Factored reverse value-table pullback machine (`L * k + m` unit steps). -/
def reversePullbackOpMachine (L k m q : ℕ) (hk : 1 ≤ k) :
    OpStepMachine ChainPullbackOp
      ((Fin L → (Fin k → Fin k)) × (Fin m → Fin k) × (Fin k → ZMod (q + 1)))
      (Fin m → ZMod (q + 1)) where
  State := RevPullbackState L k m q
  initState x := ⟨x.1, x.2.1, x.2.2, fun _ => 0, L, 0, 0, fun _ => 0⟩
  step := revPullbackStep
  opCost _ := 1
  opCost_nonneg _ := zero_le_one
  run x :=
    let revPart := revAllLayersTrace hk x.1 x.2.1 x.2.2 (fun _ => 0) L (le_refl L) x.2.2
    let hrev := revAllLayersTrace_spec hk x.1 x.2.1 x.2.2 (fun _ => 0) L 0 (add_zero L) x.2.2
      rfl
    let table0 := reverseTableAt x.1 x.2.2 0 L (zero_add L)
    let lkpPart := revLookupTrace x.1 x.2.1 table0 0 m (zero_add m) (fun _ => 0)
    ⟨lkpPart.1, appendTraceE revPart.2 (castTraceE hrev.1 lkpPart.2)⟩
  readout s := ExecOutcome.completed (NoiseDist.dirac s.acc)

/-- **Factored Reverse Pullback Efficiency Theorem (`OpStepMachine`)**:
Whenever `L * k + m < m * L` (for example, `m` candidate edits exceed compact bottleneck
width `k` along depth `L`), reverse table pullback computes the **exact same** certified
score vector as forward rollout, while strictly reducing primitive execution cost from
`m * L` to `L * k + m`. -/
theorem reversePullback_beats_forwardEval {L k m q : ℕ}
    (hk : 1 ≤ k) (hL : 1 ≤ L) (hm : 0 < m)
    (hcMP : L * k + m < m * L)
    (layers : Fin L → (Fin k → Fin k))
    (cands : Fin m → Fin k)
    (V_end : Fin k → ZMod (q + 1)) :
    let MF := (forwardBatchOpMachine L k m q hL hm).toExecMachine
    let MR := (reversePullbackOpMachine L k m q hk).toExecMachine
    MF.readout (MF.run (layers, cands, V_end)) =
      MR.readout (MR.run (layers, cands, V_end)) ∧
    MF.readout (MF.run (layers, cands, V_end)) =
      ExecOutcome.completed
        (NoiseDist.dirac (fun idx => V_end (forwardAt layers 0 L (zero_add L) (cands idx)))) ∧
    MF.costOn (layers, cands, V_end) = ((m * L : ℕ) : ℝ) ∧
    MR.costOn (layers, cands, V_end) = ((L * k + m : ℕ) : ℝ) ∧
    MR.costOn (layers, cands, V_end) < MF.costOn (layers, cands, V_end) := by
  dsimp only
  have hfwd := fwdAllCandTrace_spec hm hL layers cands V_end 0 m (zero_add m) (cands ⟨0, hm⟩)
    (fun _ => rfl) (fun _ => 0)
  have hrev := revAllLayersTrace_spec hk layers cands V_end (fun _ => 0) L 0 (add_zero L) V_end
    rfl
  let table0 := reverseTableAt layers V_end 0 L (zero_add L)
  have hlkp := revLookupTrace_spec layers cands table0 0 m (zero_add m) (fun _ => 0)
  have hfwd_acc :
      (fwdAllCandTrace hm hL layers cands V_end 0 m (zero_add m) (cands ⟨0, hm⟩)
        (fun _ => rfl) (fun _ => 0)).1.acc =
      fun idx => V_end (forwardAt layers 0 L (zero_add L) (cands idx)) := by
    rw [hfwd.1]
    funext idx
    simp only [Nat.zero_le, ↓reduceIte]
  have hrev_acc :
      (revLookupTrace layers cands table0 0 m (zero_add m) (fun _ => 0)).1.acc =
      fun idx => V_end (forwardAt layers 0 L (zero_add L) (cands idx)) := by
    rw [hlkp.1]
    funext idx
    simp only [Nat.zero_le, ↓reduceIte, table0, reverseTableAt_eq_forwardAt]
  have hcostF :
      (forwardBatchOpMachine L k m q hL hm).toExecMachine.costOn (layers, cands, V_end) =
        ((m * L : ℕ) : ℝ) := by
    dsimp [ExecMachine.costOn, OpStepMachine.toExecMachine, forwardBatchOpMachine]
    rw [LegalTrace.cost_unit _, hfwd.2]
  have hcostR :
      (reversePullbackOpMachine L k m q hk).toExecMachine.costOn (layers, cands, V_end) =
        ((L * k + m : ℕ) : ℝ) := by
    dsimp [ExecMachine.costOn, OpStepMachine.toExecMachine, reversePullbackOpMachine]
    rw [LegalTrace.cost_unit _, appendTraceE_steps, castTraceE_steps, hrev.2, hlkp.2]
  refine ⟨?_, ?_, hcostF, hcostR, ?_⟩
  · dsimp [OpStepMachine.toExecMachine, forwardBatchOpMachine, reversePullbackOpMachine]
    rw [hfwd_acc, hrev_acc]
  · dsimp [OpStepMachine.toExecMachine, forwardBatchOpMachine]
    rw [hfwd_acc]
  · rw [hcostR, hcostF]
    exact_mod_cast hcMP

end FactoredReversePullback

end NonlinearValuePullback

section NonFlatOmegaQBSChange

/-- Product of two `OmegaQBSChangeAction` instances on `OmegaQBS.prod`. -/
def OmegaQBSChangeAction.prod {A ΔA B ΔB : Type*}
    [OmegaCompletePartialOrder A] [OmegaCompletePartialOrder ΔA]
    [OmegaCompletePartialOrder B] [OmegaCompletePartialOrder ΔB]
    (CA : OmegaQBSChangeAction A ΔA) (CB : OmegaQBSChangeAction B ΔB) :
    OmegaQBSChangeAction (A × B) (ΔA × ΔB) where
  oA := OmegaQBS.prod CA.oA CB.oA
  oΔ := OmegaQBS.prod CA.oΔ CB.oΔ
  toAction := ChangeAction.hybridProd CA.toAction CB.toAction
  actHom :=
    { toHom :=
        { toFun p := (CA.actHom.toHom (p.1.1, p.2.1), CB.actHom.toHom (p.1.2, p.2.2))
          monotone' := fun {p q} hpq => by
            rcases hpq with ⟨⟨hp1, hp2⟩, ⟨hq1, hq2⟩⟩
            exact ⟨CA.actHom.toHom.monotone (Prod.mk_le_mk.mpr ⟨hp1, hq1⟩),
              CB.actHom.toHom.monotone (Prod.mk_le_mk.mpr ⟨hp2, hq2⟩)⟩
          map_ωSup' := fun c => by
            apply Prod.ext
            · change CA.actHom.toHom ((ωSup c).1.1, (ωSup c).2.1) = _
              exact CA.actHom.toHom.map_ωSup'
                (c.map ⟨fun p => (p.1.1, p.2.1), fun _ _ h => ⟨h.1.1, h.2.1⟩⟩)
            · change CB.actHom.toHom ((ωSup c).1.2, (ωSup c).2.2) = _
              exact CB.actHom.toHom.map_ωSup'
                (c.map ⟨fun p => (p.1.2, p.2.2), fun _ _ h => ⟨h.1.2, h.2.2⟩⟩) }
      map_mem := fun {α} hα => by
        refine ⟨CA.actHom.map_mem ⟨hα.1.1, hα.2.1⟩, CB.actHom.map_mem ⟨hα.1.2, hα.2.2⟩⟩ }
  actHom_eq p δ :=
    Prod.ext (CA.actHom_eq p.1 δ.1) (CB.actHom_eq p.2 δ.2)

/-- Strict partial change action on `Part X` acted on by `Part ΔX`:
`partAct mx mδ = mx >>= fun x => mδ >>= fun δ => Part.some (cX.act x δ)`. -/
def partAct {X ΔX : Type*} (cX : ChangeAction X ΔX) (mx : Part X) (mδ : Part ΔX) : Part X :=
  mx.bind (fun x => mδ.bind (fun δ => Part.some (cX.act x δ)))

def partCompΔ {ΔX : Type*} (cΔ : ΔX → ΔX → ΔX) (d₁ d₂ : Part ΔX) : Part ΔX :=
  d₁.bind (fun δ₁ => d₂.bind (fun δ₂ => Part.some (cΔ δ₁ δ₂)))

def partChangeAction {X ΔX : Type*} (cX : ChangeAction X ΔX) :
    ChangeAction (Part X) (Part ΔX) where
  zero := Part.some cX.zero
  comp := partCompΔ cX.comp
  act := partAct cX
  act_zero mx := by
    ext y
    simp [partAct, cX.act_zero]
  act_comp mx d₁ d₂ := by
    ext y
    simp only [partAct, partCompΔ, Part.mem_bind_iff, Part.mem_some_iff]
    constructor
    · rintro ⟨x, hx, ⟨d, ⟨δ₁, hδ₁, ⟨δ₂, hδ₂, rfl⟩⟩, rfl⟩⟩
      refine ⟨cX.act x δ₁, ⟨x, hx, ⟨δ₁, hδ₁, rfl⟩⟩, ⟨δ₂, hδ₂, ?_⟩⟩
      rw [cX.act_comp]
    · rintro ⟨x₁, ⟨x, hx, ⟨δ₁, hδ₁, rfl⟩⟩, ⟨δ₂, hδ₂, rfl⟩⟩
      refine ⟨x, hx, ⟨cX.comp δ₁ δ₂, ⟨δ₁, hδ₁, ⟨δ₂, hδ₂, rfl⟩⟩, ?_⟩⟩
      rw [cX.act_comp]
  zero_comp d := by
    ext y
    simp [partCompΔ, cX.zero_comp]
  comp_zero d := by
    ext y
    simp [partCompΔ, cX.comp_zero]
  comp_assoc d₁ d₂ d₃ := by
    ext y
    simp only [partCompΔ, Part.mem_bind_iff, Part.mem_some_iff]
    constructor
    · rintro ⟨d₁₂, ⟨δ₁, hδ₁, ⟨δ₂, hδ₂, rfl⟩⟩, ⟨δ₃, hδ₃, rfl⟩⟩
      exact ⟨δ₁, hδ₁, ⟨cX.comp δ₂ δ₃, ⟨δ₂, hδ₂, ⟨δ₃, hδ₃, rfl⟩⟩, cX.comp_assoc δ₁ δ₂ δ₃⟩⟩
    · rintro ⟨δ₁, hδ₁, ⟨d₂₃, ⟨δ₂, hδ₂, ⟨δ₃, hδ₃, rfl⟩⟩, rfl⟩⟩
      exact ⟨cX.comp δ₁ δ₂, ⟨δ₁, hδ₁, ⟨δ₂, hδ₂, rfl⟩⟩, ⟨δ₃, hδ₃, (cX.comp_assoc δ₁ δ₂ δ₃).symm⟩⟩

theorem partAct_bot_bot {X ΔX : Type*} (cX : ChangeAction X ΔX) :
    (partChangeAction cX).act (⊥ : Part X) (⊥ : Part ΔX) = (⊥ : Part X) := by
  ext y
  change y ∈ (⊥ : Part X).bind (fun x => (⊥ : Part ΔX).bind fun δ => Part.some (cX.act x δ)) ↔
    y ∈ (⊥ : Part X)
  constructor
  · intro hy
    rcases Part.mem_bind_iff.mp hy with ⟨x, hx, _⟩
    exact False.elim (Part.notMem_none x hx)
  · intro hy
    exact False.elim (Part.notMem_none y hy)

private theorem partAct_mono {X ΔX : Type*} (cX : ChangeAction X ΔX) :
    Monotone (fun p : Part X × Part ΔX => partAct cX p.1 p.2) := by
  intro p q hpq y hy
  rcases Part.mem_bind_iff.mp hy with ⟨x, hx, hd⟩
  rcases Part.mem_bind_iff.mp hd with ⟨δ, hδ, hy_some⟩
  have hy_eq : y = cX.act x δ := Part.mem_some_iff.mp hy_some
  subst hy_eq
  exact Part.mem_bind_iff.mpr
    ⟨x, hpq.1 x hx, Part.mem_bind_iff.mpr ⟨δ, hpq.2 δ hδ, Part.mem_some _⟩⟩

private theorem part_mem_ωSup_iff_e {X : Type*} (c : Chain (Part X)) (x : X) :
    x ∈ ωSup c ↔ ∃ i : ℕ, x ∈ c i := by
  rw [Part.mem_ωSup]
  constructor
  · rintro ⟨i, hi⟩
    refine ⟨i, ?_⟩
    change Part.some x = c i at hi
    exact hi ▸ Part.mem_some x
  · rintro ⟨i, hi⟩
    refine ⟨i, ?_⟩
    exact (Part.eq_some_iff.mpr hi).symm

/-- Non-flat strict partial `OmegaQBSChangeAction` lifting any QBS-admissible `ChangeAction`
onto `OmegaQBS.liftPart qX` acted on by `OmegaQBS.liftPart qΔ`. -/
noncomputable def OmegaQBSChangeAction.liftPart {X ΔX : Type*}
    (qX : QBS X) (qΔ : QBS ΔX) (cX : ChangeAction X ΔX)
    (hAct : QBSHom (qX.prod qΔ) qX) (hEq : ∀ a δ, hAct.toFun (a, δ) = cX.act a δ) :
    OmegaQBSChangeAction (Part X) (Part ΔX) where
  oA := OmegaQBS.liftPart qX
  oΔ := OmegaQBS.liftPart qΔ
  toAction := partChangeAction cX
  actHom :=
    { toHom :=
        { toFun p := partAct cX p.1 p.2
          monotone' := partAct_mono cX
          map_ωSup' := by
            intro c
            apply le_antisymm
            · intro y hy
              change y ∈ (ωSup c).1.bind
                (fun x => (ωSup c).2.bind (fun δ => Part.some (cX.act x δ))) at hy
              rcases Part.mem_bind_iff.mp hy with ⟨x, hx, hd⟩
              rcases Part.mem_bind_iff.mp hd with ⟨δ, hδ, hy_some⟩
              rcases (part_mem_ωSup_iff_e (c.map ⟨Prod.fst, fun _ _ h => h.1⟩) x).mp hx with
                ⟨i, hci⟩
              rcases (part_mem_ωSup_iff_e (c.map ⟨Prod.snd, fun _ _ h => h.2⟩) δ).mp hδ with
                ⟨j, hcj⟩
              let k := max i j
              have hxk : x ∈ (c k).1 := c.mono (le_max_left i j) |>.1 x hci
              have hδk : δ ∈ (c k).2 := c.mono (le_max_right i j) |>.2 δ hcj
              have hmemk : y ∈ partAct cX (c k).1 (c k).2 :=
                Part.mem_bind_iff.mpr ⟨x, hxk, Part.mem_bind_iff.mpr ⟨δ, hδk, hy_some⟩⟩
              exact le_ωSup (c.map ⟨fun p => partAct cX p.1 p.2, partAct_mono cX⟩) k y hmemk
            · exact ωSup_le _ _ fun i => partAct_mono cX (le_ωSup c i) }
      map_mem := by
        intro α hα
        rcases hα with ⟨⟨hDom₁, hWit₁⟩, ⟨hDom₂, hWit₂⟩⟩
        have hDomAct : ∀ r,
            (partAct cX (α r).1 (α r).2).Dom ↔ (α r).1.Dom ∧ (α r).2.Dom := by
          intro r
          simp [partAct, Part.bind_dom]
        refine ⟨?_, ?_⟩
        · have hset :
              {r | (partAct cX (α r).1 (α r).2).Dom} =
                {r | (α r).1.Dom} ∩ {r | (α r).2.Dom} := by
            ext r
            exact hDomAct r
          change MeasurableSet {r | (partAct cX (α r).1 (α r).2).Dom}
          rw [hset]
          exact hDom₁.inter hDom₂
        · intro hX
          by_cases hΔ : Nonempty ΔX
          · rcases hWit₁ hX with ⟨β₁, hβ₁, hag₁⟩
            rcases hWit₂ hΔ with ⟨β₂, hβ₂, hag₂⟩
            refine ⟨fun r => hAct.toFun (β₁ r, β₂ r), hAct.map_mem ⟨hβ₁, hβ₂⟩, ?_⟩
            intro r hr
            have hr1 : (α r).1.Dom := ((hDomAct r).mp hr).1
            have hr2 : (α r).2.Dom := ((hDomAct r).mp hr).2
            have h1 : (α r).1.get hr1 = β₁ r := hag₁ r hr1
            have h2 : (α r).2.get hr2 = β₂ r := hag₂ r hr2
            change cX.act ((α r).1.get hr1) ((α r).2.get hr2) = hAct.toFun (β₁ r, β₂ r)
            rw [h1, h2, hEq]
          · rcases hX with ⟨x₀⟩
            refine ⟨fun _ => x₀, qX.const x₀, ?_⟩
            intro r hr
            exact False.elim (hΔ ⟨(α r).2.get ((hDomAct r).mp hr).2⟩) }
  actHom_eq _ _ := rfl

/-- Countable-stream `OmegaQBS (ℕ → Y)` preserving ω-chains pointwise. -/
def OmegaQBS.piNat {Y : Type*} [OmegaCompletePartialOrder Y] (oY : OmegaQBS Y) :
    OmegaQBS (ℕ → Y) where
  M := { α : ℝ → ℕ → Y | ∀ n : ℕ, (fun r => α r n) ∈ oY.M }
  reparam hα hφ n := oY.reparam (hα n) hφ
  const f n := oY.const (f n)
  glue hP hα n := oY.glue hP (fun m => hα m n)
  ωSup_closed c hmono hc n :=
    oY.ωSup_closed (fun i r => c i r n) (fun r _ _ hij => hmono r hij n) (fun i => hc i n)

/-- **Genuine Non-Flatness Theorem**: `OmegaQBS.piNat (OmegaQBS.liftPart (QBS.ofMeasurable Bool))`
admits a strictly ascending infinite ω-chain `c 0 < c 1 < c 2 < ...`. -/
theorem piNat_part_strictly_ascending_chain :
    ∃ c : Chain (ℕ → Part Bool), ∀ k : ℕ, c k < c (k + 1) := by
  let f : ℕ → ℕ → Part Bool := fun k n => if n < k then Part.some true else ⊥
  have hmono : Monotone f := by
    intro i j hij n y hy
    by_cases hni : n < i
    · have hnj : n < j := Nat.lt_of_lt_of_le hni hij
      simp only [f, hni, hnj, ↓reduceIte] at hy ⊢
      exact hy
    · exfalso
      simp only [f, hni, ↓reduceIte] at hy
      exact Part.notMem_none y hy
  refine ⟨⟨f, hmono⟩, ?_⟩
  intro k
  refine ⟨hmono (Nat.le_succ k), ?_⟩
  intro hle
  have hmem : true ∈ f (k + 1) k := by simp [f]
  have hmemk := hle k true hmem
  change true ∈ f k k at hmemk
  dsimp only [f] at hmemk
  simp only [lt_self_iff_false, ↓reduceIte] at hmemk
  exact Part.notMem_none true hmemk

/-- Pointwise lift of `OmegaQBSChangeAction` onto `ℕ → X` acted on by `ℕ → ΔX`. -/
def OmegaQBSChangeAction.piNat {X ΔX : Type*}
    [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder ΔX]
    (CX : OmegaQBSChangeAction X ΔX) :
    OmegaQBSChangeAction (ℕ → X) (ℕ → ΔX) where
  oA := OmegaQBS.piNat CX.oA
  oΔ := OmegaQBS.piNat CX.oΔ
  toAction :=
    { zero := fun _ => CX.toAction.zero
      comp d₁ d₂ n := CX.toAction.comp (d₁ n) (d₂ n)
      act f d n := CX.toAction.act (f n) (d n)
      act_zero f := funext fun n => CX.toAction.act_zero (f n)
      act_comp f d₁ d₂ := funext fun n => CX.toAction.act_comp (f n) (d₁ n) (d₂ n)
      zero_comp d := funext fun n => CX.toAction.zero_comp (d n)
      comp_zero d := funext fun n => CX.toAction.comp_zero (d n)
      comp_assoc d₁ d₂ d₃ := funext fun n => CX.toAction.comp_assoc (d₁ n) (d₂ n) (d₃ n) }
  actHom :=
    { toHom :=
        { toFun p n := CX.actHom.toHom (p.1 n, p.2 n)
          monotone' := fun {p q} hpq n =>
            CX.actHom.toHom.monotone ⟨hpq.1 n, hpq.2 n⟩
          map_ωSup' := fun c => by
            funext n
            change CX.actHom.toHom ((ωSup c).1 n, (ωSup c).2 n) =
              ωSup (c.map ⟨fun p => CX.actHom.toHom (p.1 n, p.2 n),
                fun _ _ h => CX.actHom.toHom.monotone ⟨h.1 n, h.2 n⟩⟩)
            exact CX.actHom.toHom.map_ωSup'
              (c.map ⟨fun p => (p.1 n, p.2 n), fun _ _ h => ⟨h.1 n, h.2 n⟩⟩) }
      map_mem := fun {α} hα n => CX.actHom.map_mem ⟨hα.1 n, hα.2 n⟩ }
  actHom_eq f d := funext fun n => CX.actHom_eq (f n) (d n)

/-- Change derivative compatible with `OmegaQBS`: both `f` and its change derivative
`dfHom` are ω-continuous QBS morphisms satisfying all `ChangeDeriv` axioms. -/
structure OmegaQBSChangeDeriv {A ΔA B ΔB : Type*}
    [OmegaCompletePartialOrder A] [OmegaCompletePartialOrder ΔA]
    [OmegaCompletePartialOrder B] [OmegaCompletePartialOrder ΔB]
    (CA : OmegaQBSChangeAction A ΔA) (CB : OmegaQBSChangeAction B ΔB)
    (f : OmegaQBSHom CA.oA CB.oA) where
  dfHom : OmegaQBSHom (OmegaQBS.prod CA.oA CA.oΔ) CB.oΔ
  deriv : ChangeDeriv CA.toAction CB.toAction f.toHom
  dfHom_eq : ∀ a δ, dfHom.toHom (a, δ) = deriv.df a δ

/-- Composition of `OmegaQBSChangeDeriv`s (ω-continuous non-flat chain rule). -/
def OmegaQBSChangeDeriv.comp {A ΔA B ΔB C ΔC : Type*}
    [OmegaCompletePartialOrder A] [OmegaCompletePartialOrder ΔA]
    [OmegaCompletePartialOrder B] [OmegaCompletePartialOrder ΔB]
    [OmegaCompletePartialOrder C] [OmegaCompletePartialOrder ΔC]
    {CA : OmegaQBSChangeAction A ΔA} {CB : OmegaQBSChangeAction B ΔB}
    {CC : OmegaQBSChangeAction C ΔC}
    {f : OmegaQBSHom CA.oA CB.oA} {g : OmegaQBSHom CB.oA CC.oA}
    (dg : OmegaQBSChangeDeriv CB CC g) (df : OmegaQBSChangeDeriv CA CB f) :
    OmegaQBSChangeDeriv CA CC (OmegaQBSHom.comp g f) where
  dfHom :=
    { toHom :=
        { toFun p := dg.dfHom.toHom (f.toHom p.1, df.dfHom.toHom p)
          monotone' := fun {p q} hpq =>
            dg.dfHom.toHom.monotone (Prod.mk_le_mk.mpr
              ⟨f.toHom.monotone hpq.1, df.dfHom.toHom.monotone hpq⟩)
          map_ωSup' := fun c => by
            have hf : f.toHom (ωSup (c.map ⟨Prod.fst, fun _ _ h => h.1⟩)) =
                ωSup (c.map ⟨fun p => f.toHom p.1, fun _ _ h => f.toHom.monotone h.1⟩) :=
              f.toHom.map_ωSup' _
            have hdf : df.dfHom.toHom (ωSup c) =
                ωSup (c.map ⟨df.dfHom.toHom, df.dfHom.toHom.monotone⟩) :=
              df.dfHom.toHom.map_ωSup' c
            have hpair :
                (f.toHom (ωSup c).1, df.dfHom.toHom (ωSup c)) =
                  ωSup (c.map ⟨fun p => (f.toHom p.1, df.dfHom.toHom p),
                    fun _ _ h => Prod.mk_le_mk.mpr
                      ⟨f.toHom.monotone h.1, df.dfHom.toHom.monotone h⟩⟩) := by
              apply Prod.ext
              · exact hf
              · exact hdf
            rw [hpair]
            exact dg.dfHom.toHom.map_ωSup' _ }
      map_mem := fun {α} hα =>
        dg.dfHom.map_mem ⟨f.map_mem hα.1, df.dfHom.map_mem hα⟩ }
  deriv :=
    let dc := ChangeDeriv.comp dg.deriv df.deriv
    { df := dc.df
      map_zero := dc.map_zero
      change_law := dc.change_law
      map_comp := dc.map_comp }
  dfHom_eq a δ := by
    change dg.dfHom.toHom (f.toHom a, df.dfHom.toHom (a, δ)) =
      dg.deriv.df (f.toHom a) (df.deriv.df a δ)
    rw [df.dfHom_eq, dg.dfHom_eq]

private def constChainE {Z : Type*} [OmegaCompletePartialOrder Z] (z : Z) : Chain Z :=
  ⟨fun _ => z, fun _ _ _ => le_rfl⟩

private theorem constChainE_ωSup {Z : Type*} [OmegaCompletePartialOrder Z] (z : Z) :
    z = ωSup (constChainE z) :=
  le_antisymm (le_ωSup (constChainE z) 0) (ωSup_le (constChainE z) z fun _ => le_rfl)

private def sliceF {P ΔP X ΔX : Type*}
    [OmegaCompletePartialOrder P] [OmegaCompletePartialOrder ΔP]
    [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder ΔX]
    (CP : OmegaQBSChangeAction P ΔP) (CX : OmegaQBSChangeAction X ΔX)
    (F : OmegaQBSHom (CP.prod CX).oA CX.oA) (p : P) :
    OmegaQBSHom CX.oA CX.oA where
  toHom :=
    { toFun x := F.toHom (p, x)
      monotone' := fun {_ _} h => F.toHom.monotone (Prod.mk_le_mk.mpr ⟨le_rfl, h⟩)
      map_ωSup' := fun c => by
        have hp :
            (p, ωSup c) =
              ωSup (c.map ⟨fun x => (p, x), fun _ _ h => Prod.mk_le_mk.mpr ⟨le_rfl, h⟩⟩) := by
          apply Prod.ext
          · exact constChainE_ωSup p
          · rfl
        change F.toHom (p, ωSup c) = _
        rw [hp]
        exact F.toHom.map_ωSup' _ }
  map_mem hα := F.map_mem ⟨CP.oA.const p, hα⟩

private def coupledStepHom {P ΔP X ΔX : Type*}
    [OmegaCompletePartialOrder P] [OmegaCompletePartialOrder ΔP]
    [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder ΔX]
    (CP : OmegaQBSChangeAction P ΔP) (CX : OmegaQBSChangeAction X ΔX)
    (F : OmegaQBSHom (CP.prod CX).oA CX.oA)
    (dF : OmegaQBSChangeDeriv (CP.prod CX) CX F)
    (p : P) (δp : ΔP) :
    OmegaQBSHom (OmegaQBS.prod CX.oA CX.oΔ) (OmegaQBS.prod CX.oA CX.oΔ) where
  toHom :=
    { toFun q := (F.toHom (p, q.1), dF.dfHom.toHom ((p, q.1), (δp, q.2)))
      monotone' := fun {a b} hab =>
        ⟨F.toHom.monotone (Prod.mk_le_mk.mpr ⟨le_rfl, hab.1⟩),
          dF.dfHom.toHom.monotone (Prod.mk_le_mk.mpr
            ⟨Prod.mk_le_mk.mpr ⟨le_rfl, hab.1⟩, Prod.mk_le_mk.mpr ⟨le_rfl, hab.2⟩⟩)⟩
      map_ωSup' := fun c => by
        apply Prod.ext
        · exact (sliceF CP CX F p).toHom.map_ωSup'
            (c.map ⟨Prod.fst, fun _ _ h => h.1⟩)
        · have hc_pair :
              ((p, (ωSup c).1), (δp, (ωSup c).2)) =
                ωSup (c.map ⟨fun q => ((p, q.1), (δp, q.2)),
                  fun _ _ h => Prod.mk_le_mk.mpr
                    ⟨Prod.mk_le_mk.mpr ⟨le_rfl, h.1⟩, Prod.mk_le_mk.mpr ⟨le_rfl, h.2⟩⟩⟩) := by
            apply Prod.ext
            · apply Prod.ext
              · exact constChainE_ωSup p
              · rfl
            · apply Prod.ext
              · exact constChainE_ωSup δp
              · rfl
          change dF.dfHom.toHom ((p, (ωSup c).1), (δp, (ωSup c).2)) = _
          rw [hc_pair]
          exact dF.dfHom.toHom.map_ωSup' _ }
  map_mem hα :=
    ⟨F.map_mem ⟨CP.oA.const p, hα.1⟩,
      dF.dfHom.map_mem ⟨⟨CP.oA.const p, hα.1⟩, ⟨CP.oΔ.const δp, hα.2⟩⟩⟩

/-- **Main Recursive Fixed-Point Change Propagation Theorem (`omegaQbs_lfp_change_propagation`)**:
For any parametrized ω-continuous operator `F : P × X → X` with `OmegaQBSChangeDeriv`,
iterating the coupled step `(x, δx) ↦ (F(p, x), D_F((p, x), (δp, δx)))` from `(⊥, ⊥)`
converges in `OmegaQBS` to `(x_∞, δx_∞)` satisfying:
1. `x_∞ = lfp (F(p, -))`,
2. `x_∞ ⊕ δx_∞ = lfp (F(p ⊕ δp, -))`,
3. `(fun _ => δx_∞) ∈ CX.oΔ.M` (measurable / QBS-admissible propagated change). -/
theorem omegaQbs_lfp_change_propagation {P ΔP X ΔX : Type*}
    [OmegaCompletePartialOrder P] [OmegaCompletePartialOrder ΔP]
    [OmegaCompletePartialOrder X] [OmegaCompletePartialOrder ΔX]
    [OrderBot X] [OrderBot ΔX]
    (CP : OmegaQBSChangeAction P ΔP) (CX : OmegaQBSChangeAction X ΔX)
    (hbot : CX.toAction.act ⊥ ⊥ = ⊥)
    (F : OmegaQBSHom (CP.prod CX).oA CX.oA)
    (dF : OmegaQBSChangeDeriv (CP.prod CX) CX F)
    (p : P) (δp : ΔP) :
    let stepH := coupledStepHom CP CX F dF p δp
    let fixPair := (OmegaQBS.prod CX.oA CX.oΔ).omegaQbs_lfp stepH
    fixPair.1 = CX.oA.omegaQbs_lfp (sliceF CP CX F p) ∧
    CX.toAction.act (CX.oA.omegaQbs_lfp (sliceF CP CX F p)) fixPair.2 =
      CX.oA.omegaQbs_lfp (sliceF CP CX F (CP.toAction.act p δp)) ∧
    (fun _ : ℝ => fixPair.2) ∈ CX.oΔ.M := by
  intro stepH fixPair
  let c_cpl := fixedPoints.iterateChain stepH.toHom.toOrderHom ⊥ bot_le
  let c₀ := fixedPoints.iterateChain (sliceF CP CX F p).toHom.toOrderHom ⊥ bot_le
  let c' :=
    fixedPoints.iterateChain (sliceF CP CX F (CP.toAction.act p δp)).toHom.toOrderHom ⊥ bot_le
  have hiter : ∀ n : ℕ,
      (c_cpl n).1 = c₀ n ∧
      CX.toAction.act (c_cpl n).1 (c_cpl n).2 = c' n := by
    intro n
    induction n with
    | zero =>
      exact ⟨rfl, hbot⟩
    | succ n ih =>
      rcases ih with ⟨ih1, ih2⟩
      have hstep_cpl : c_cpl (n + 1) = stepH.toHom (c_cpl n) :=
        Function.iterate_succ_apply' stepH.toHom.toOrderHom n ⊥
      have hstep_0 : c₀ (n + 1) = (sliceF CP CX F p).toHom (c₀ n) :=
        Function.iterate_succ_apply' (sliceF CP CX F p).toHom.toOrderHom n ⊥
      have hstep_p : c' (n + 1) = (sliceF CP CX F (CP.toAction.act p δp)).toHom (c' n) :=
        Function.iterate_succ_apply'
          (sliceF CP CX F (CP.toAction.act p δp)).toHom.toOrderHom n ⊥
      refine ⟨?_, ?_⟩
      · rw [hstep_cpl, hstep_0]
        change F.toHom (p, (c_cpl n).1) = F.toHom (p, c₀ n)
        rw [ih1]
      · rw [hstep_cpl, hstep_p]
        change CX.toAction.act (F.toHom (p, (c_cpl n).1))
            (dF.dfHom.toHom ((p, (c_cpl n).1), (δp, (c_cpl n).2))) =
          F.toHom (CP.toAction.act p δp, c' n)
        rw [dF.dfHom_eq, ← dF.deriv.change_law]
        change F.toHom (CP.toAction.act p δp, CX.toAction.act (c_cpl n).1 (c_cpl n).2) =
          F.toHom (CP.toAction.act p δp, c' n)
        rw [ih2]
  have hx_eq : fixPair.1 = CX.oA.omegaQbs_lfp (sliceF CP CX F p) := by
    change (ωSup c_cpl).1 = ωSup c₀
    have hchain1 : c_cpl.map ⟨Prod.fst, fun _ _ h => h.1⟩ = c₀ := by
      ext n
      exact (hiter n).1
    exact congrArg ωSup hchain1
  have hact_eq :
      CX.toAction.act (CX.oA.omegaQbs_lfp (sliceF CP CX F p)) fixPair.2 =
        CX.oA.omegaQbs_lfp (sliceF CP CX F (CP.toAction.act p δp)) := by
    rw [← hx_eq, ← CX.actHom_eq]
    have hsup : CX.actHom.toHom (ωSup c_cpl) =
        ωSup (c_cpl.map ⟨CX.actHom.toHom, CX.actHom.toHom.monotone⟩) :=
      CX.actHom.toHom.map_ωSup' c_cpl
    have hchain2 : c_cpl.map ⟨CX.actHom.toHom, CX.actHom.toHom.monotone⟩ = c' := by
      ext n
      change CX.actHom.toHom (c_cpl n) = c' n
      rw [CX.actHom_eq]
      exact (hiter n).2
    exact hsup.trans (congrArg ωSup hchain2)
  have hsound := (OmegaQBS.prod CX.oA CX.oΔ).omegaQbs_lfp_sound stepH
  exact ⟨hx_eq, hact_eq, hsound.2.2.2⟩

private noncomputable def partBoolChangeAction : OmegaQBSChangeAction (Part Bool) (Part Bool) :=
  letI : MeasurableSpace Bool := ⊤
  OmegaQBSChangeAction.liftPart (QBS.ofMeasurable Bool) (QBS.ofMeasurable Bool)
    ChangeAction.discreteXor
    { toFun := fun p : Bool × Bool => xor p.1 p.2
      map_mem := fun {α} hα => by
        have h1 : Measurable (fun r => (α r).1) := hα.1
        have h2 : Measurable (fun r => (α r).2) := hα.2
        have hxor : Measurable (fun p : Bool × Bool => xor p.1 p.2) := by
          intro s _
          exact (Set.toFinite _).measurableSet
        exact hxor.comp (h1.prodMk h2) }
    (fun _ _ => rfl)

private noncomputable def piNatPartBoolChangeAction :
    OmegaQBSChangeAction (ℕ → Part Bool) (ℕ → Part Bool) :=
  OmegaQBSChangeAction.piNat partBoolChangeAction

/-- Concrete recursive stream operator `streamOp(p, x) = (Part.some p, x 0, x 1, ...)`
on the genuinely non-flat space `ℕ → Part Bool`. -/
private noncomputable def streamOpHom :
    OmegaQBSHom
      (OmegaQBSChangeAction.discreteXor.prod piNatPartBoolChangeAction).oA
      piNatPartBoolChangeAction.oA where
  toHom :=
    { toFun q n :=
        match n with
        | 0 => Part.some q.1
        | n + 1 => q.2 n
      monotone' := fun {a b} hab n => by
        cases n with
        | zero =>
          have h1 : a.1 = b.1 := hab.1
          exact le_of_eq (congrArg Part.some h1)
        | succ n =>
          exact hab.2 n
      map_ωSup' := fun c => by
        funext n
        cases n with
        | zero =>
          have h0 : (ωSup c).1 = (c 0).1 := (le_ωSup c 0).1.symm
          apply le_antisymm
          · refine le_of_eq_of_le (congrArg Part.some h0) ?_
            exact le_ωSup (c.map ⟨fun q => Part.some q.1, fun {a b} h => by
              have h1 : a.1 = b.1 := h.1
              exact le_of_eq (congrArg Part.some h1)⟩) 0
          · refine ωSup_le _ _ fun i => ?_
            have hi : (c i).1 = (ωSup c).1 := (le_ωSup c i).1
            exact le_of_eq (congrArg Part.some hi)
        | succ n => rfl }
  map_mem := fun {α} hα n => by
    cases n with
    | zero =>
      refine ⟨MeasurableSet.univ, ?_⟩
      intro _
      exact ⟨fun r => (α r).1, hα.1, fun _ _ => rfl⟩
    | succ n => exact hα.2 n

private noncomputable def streamOpDeriv :
    OmegaQBSChangeDeriv
      (OmegaQBSChangeAction.prod OmegaQBSChangeAction.discreteXor piNatPartBoolChangeAction)
      piNatPartBoolChangeAction
      (streamOpHom :
        OmegaQBSHom
          (OmegaQBSChangeAction.discreteXor.prod piNatPartBoolChangeAction).oA
          piNatPartBoolChangeAction.oA) where
  dfHom :=
    { toHom :=
        { toFun q n :=
            match n with
            | 0 => Part.some q.2.1
            | n + 1 => q.2.2 n
          monotone' := fun {a b} hab n => by
            cases n with
            | zero =>
              have h1 : a.2.1 = b.2.1 := hab.2.1
              exact le_of_eq (congrArg Part.some h1)
            | succ n =>
              exact hab.2.2 n
          map_ωSup' := fun c => by
            funext n
            cases n with
            | zero =>
              have h0 : (ωSup c).2.1 = (c 0).2.1 := (le_ωSup c 0).2.1.symm
              apply le_antisymm
              · refine le_of_eq_of_le (congrArg Part.some h0) ?_
                exact le_ωSup (c.map ⟨fun q => Part.some q.2.1, fun {a b} h => by
                  have h1 : a.2.1 = b.2.1 := h.2.1
                  exact le_of_eq (congrArg Part.some h1)⟩) 0
              · refine ωSup_le _ _ fun i => ?_
                have hi : (c i).2.1 = (ωSup c).2.1 := (le_ωSup c i).2.1
                exact le_of_eq (congrArg Part.some hi)
            | succ n => rfl }
      map_mem := fun {α} hα n => by
        cases n with
        | zero =>
          refine ⟨MeasurableSet.univ, ?_⟩
          intro _
          have h1 := hα.2
          exact ⟨fun r => (α r).2.1, h1.1, fun _ _ => rfl⟩
        | succ n =>
          have h2 := hα.2
          exact h2.2 n }
  deriv :=
    { df _ δ n :=
        match n with
        | 0 => Part.some δ.1
        | n + 1 => δ.2 n
      map_zero _ := by
        funext n
        cases n with
        | zero => rfl
        | succ n => rfl
      change_law a δ := by
        funext n
        cases n with
        | zero =>
          ext y
          change y ∈ Part.some (a.1 ^^ δ.1) ↔
            y ∈ (Part.some a.1).bind (fun x => (Part.some δ.1).bind fun d => Part.some (x ^^ d))
          simp only [Part.mem_bind_iff, Part.mem_some_iff]
          constructor
          · rintro rfl
            exact ⟨a.1, rfl, δ.1, rfl, rfl⟩
          · rintro ⟨x, rfl, d, rfl, rfl⟩
            rfl
        | succ n => rfl
      map_comp a δ₁ δ₂ := by
        funext n
        cases n with
        | zero =>
          ext y
          change y ∈ Part.some (δ₁.1 ^^ δ₂.1) ↔
            y ∈ (Part.some δ₁.1).bind
              (fun x => (Part.some δ₂.1).bind fun d => Part.some (x ^^ d))
          simp only [Part.mem_bind_iff, Part.mem_some_iff]
          constructor
          · rintro rfl
            exact ⟨δ₁.1, rfl, δ₂.1, rfl, rfl⟩
          · rintro ⟨x, rfl, d, rfl, rfl⟩
            rfl
        | succ n => rfl }
  dfHom_eq _ _ := rfl

private theorem iterateChain_succ_apply {α : Type*} [OmegaCompletePartialOrder α]
    (f : α →o α) (x : α) (hx : x ≤ f x) (k : ℕ) :
    fixedPoints.iterateChain f x hx (k + 1) = f (fixedPoints.iterateChain f x hx k) :=
  Function.iterate_succ_apply' f k x

/-- **Concrete Non-Flat Non-Zero Fixed-Point Change Propagation Witness**:
On `P = DiscreteOrder Bool` (`XOR`) and the genuinely non-flat space `X = ℕ → Part Bool`,
propagating a parameter change `δp = true` into the recursive stream fixed point
`lfp(false) = fun _ => Part.some false` yields a strictly non-zero fixed-point change
`δx_∞ = fun _ => Part.some true ≠ zero` satisfying `lfp(false) ⊕ δx_∞ = lfp(true)`. -/
theorem nonflat_recursive_nonzero_change_propagation :
    let CP := OmegaQBSChangeAction.discreteXor
    let CX := piNatPartBoolChangeAction
    let stepH := coupledStepHom CP CX streamOpHom streamOpDeriv (false : DiscreteOrder Bool)
      (true : DiscreteOrder Bool)
    let fixPair := (OmegaQBS.prod CX.oA CX.oΔ).omegaQbs_lfp stepH
    fixPair.1 = (fun _ : ℕ => Part.some false) ∧
    fixPair.2 = (fun _ : ℕ => Part.some true) ∧
    fixPair.2 ≠ CX.toAction.zero ∧
    CX.toAction.act (CX.oA.omegaQbs_lfp (sliceF CP CX streamOpHom false)) fixPair.2 =
      CX.oA.omegaQbs_lfp (sliceF CP CX streamOpHom true) ∧
    CX.oA.omegaQbs_lfp (sliceF CP CX streamOpHom true) ≠
      CX.oA.omegaQbs_lfp (sliceF CP CX streamOpHom false) := by
  let CP := OmegaQBSChangeAction.discreteXor
  let CX := piNatPartBoolChangeAction
  let pF : DiscreteOrder Bool := false
  let δpT : DiscreteOrder Bool := true
  have hbot : CX.toAction.act ⊥ ⊥ = ⊥ := by
    funext n
    exact partAct_bot_bot ChangeAction.discreteXor
  have hprop := omegaQbs_lfp_change_propagation CP CX hbot streamOpHom streamOpDeriv pF δpT
  have hc₀ : ∀ k : ℕ, ∀ n < k,
      (fixedPoints.iterateChain (sliceF CP CX streamOpHom pF).toHom.toOrderHom ⊥ bot_le k) n =
        Part.some false := by
    intro k
    induction k with
    | zero => intro _ hn; omega
    | succ k ih =>
      intro n hn
      rw [iterateChain_succ_apply]
      cases n with
      | zero => rfl
      | succ n => exact ih n (Nat.succ_lt_succ_iff.mp hn)
  have hc₀_bot : ∀ k n : ℕ, ¬ n < k →
      (fixedPoints.iterateChain (sliceF CP CX streamOpHom pF).toHom.toOrderHom ⊥ bot_le k) n =
        ⊥ := by
    intro k
    induction k with
    | zero => intro _ _; rfl
    | succ k ih =>
      intro n hnk
      rw [iterateChain_succ_apply]
      cases n with
      | zero => omega
      | succ n => exact ih n (fun h => hnk (Nat.succ_lt_succ h))
  have hc' : ∀ k : ℕ, ∀ n < k,
      (fixedPoints.iterateChain (sliceF CP CX streamOpHom δpT).toHom.toOrderHom ⊥ bot_le k) n =
        Part.some true := by
    intro k
    induction k with
    | zero => intro _ hn; omega
    | succ k ih =>
      intro n hn
      rw [iterateChain_succ_apply]
      cases n with
      | zero => rfl
      | succ n => exact ih n (Nat.succ_lt_succ_iff.mp hn)
  have hc'_bot : ∀ k n : ℕ, ¬ n < k →
      (fixedPoints.iterateChain (sliceF CP CX streamOpHom δpT).toHom.toOrderHom ⊥ bot_le k) n =
        ⊥ := by
    intro k
    induction k with
    | zero => intro _ _; rfl
    | succ k ih =>
      intro n hnk
      rw [iterateChain_succ_apply]
      cases n with
      | zero => omega
      | succ n => exact ih n (fun h => hnk (Nat.succ_lt_succ h))
  have hlfp_false : CX.oA.omegaQbs_lfp (sliceF CP CX streamOpHom pF) =
      fun _ => Part.some false := by
    funext n
    apply le_antisymm
    · refine ωSup_le _ _ fun k => ?_
      change (fixedPoints.iterateChain
        (sliceF CP CX streamOpHom pF).toHom.toOrderHom ⊥ bot_le k) n ≤ _
      by_cases hnk : n < k
      · rw [hc₀ k n hnk]
      · rw [hc₀_bot k n hnk]
        exact bot_le
    · have hle := le_ωSup
        (fixedPoints.iterateChain (sliceF CP CX streamOpHom pF).toHom.toOrderHom ⊥ bot_le)
        (n + 1) n
      change (fixedPoints.iterateChain
        (sliceF CP CX streamOpHom pF).toHom.toOrderHom ⊥ bot_le (n + 1)) n ≤ _ at hle
      rw [hc₀ (n + 1) n (Nat.lt_succ_self n)] at hle
      exact hle
  have hlfp_true : CX.oA.omegaQbs_lfp (sliceF CP CX streamOpHom δpT) =
      fun _ => Part.some true := by
    funext n
    apply le_antisymm
    · refine ωSup_le _ _ fun k => ?_
      change (fixedPoints.iterateChain
        (sliceF CP CX streamOpHom δpT).toHom.toOrderHom ⊥ bot_le k) n ≤ _
      by_cases hnk : n < k
      · rw [hc' k n hnk]
      · rw [hc'_bot k n hnk]
        exact bot_le
    · have hle := le_ωSup
        (fixedPoints.iterateChain (sliceF CP CX streamOpHom δpT).toHom.toOrderHom ⊥ bot_le)
        (n + 1) n
      change (fixedPoints.iterateChain
        (sliceF CP CX streamOpHom δpT).toHom.toOrderHom ⊥ bot_le (n + 1)) n ≤ _ at hle
      rw [hc' (n + 1) n (Nat.lt_succ_self n)] at hle
      exact hle
  have hdelta_steps : ∀ k : ℕ, ∀ n < k,
      (fixedPoints.iterateChain
        (coupledStepHom CP CX streamOpHom streamOpDeriv pF δpT).toHom.toOrderHom
        ⊥ bot_le k).2 n = Part.some true := by
    intro k
    induction k with
    | zero => intro _ hn; omega
    | succ k ih =>
      intro n hn
      rw [iterateChain_succ_apply]
      cases n with
      | zero => rfl
      | succ n => exact ih n (Nat.succ_lt_succ_iff.mp hn)
  have hdelta_bot : ∀ k n : ℕ, ¬ n < k →
      (fixedPoints.iterateChain
        (coupledStepHom CP CX streamOpHom streamOpDeriv pF δpT).toHom.toOrderHom
        ⊥ bot_le k).2 n = ⊥ := by
    intro k
    induction k with
    | zero => intro _ _; rfl
    | succ k ih =>
      intro n hnk
      rw [iterateChain_succ_apply]
      cases n with
      | zero => omega
      | succ n => exact ih n (fun h => hnk (Nat.succ_lt_succ h))
  have hdelta_eq :
      ((OmegaQBS.prod CX.oA CX.oΔ).omegaQbs_lfp
        (coupledStepHom CP CX streamOpHom streamOpDeriv pF δpT)).2 =
      fun _ => Part.some true := by
    funext n
    apply le_antisymm
    · refine ωSup_le _ _ fun k => ?_
      change ((fixedPoints.iterateChain
        (coupledStepHom CP CX streamOpHom streamOpDeriv pF δpT).toHom.toOrderHom
        ⊥ bot_le k).2) n ≤ _
      by_cases hnk : n < k
      · rw [hdelta_steps k n hnk]
      · rw [hdelta_bot k n hnk]
        exact bot_le
    · have hle := (le_ωSup (fixedPoints.iterateChain
          (coupledStepHom CP CX streamOpHom streamOpDeriv pF δpT).toHom.toOrderHom
          ⊥ bot_le) (n + 1)).2 n
      change ((fixedPoints.iterateChain
        (coupledStepHom CP CX streamOpHom streamOpDeriv pF δpT).toHom.toOrderHom
        ⊥ bot_le (n + 1)).2) n ≤ _ at hle
      rw [hdelta_steps (n + 1) n (Nat.lt_succ_self n)] at hle
      exact hle
  have hfix1 : ((OmegaQBS.prod CX.oA CX.oΔ).omegaQbs_lfp
        (coupledStepHom CP CX streamOpHom streamOpDeriv pF δpT)).1 =
      fun _ => Part.some false := by
    rw [hprop.1, hlfp_false]
  have hne_zero : (fun _ : ℕ => Part.some true) ≠ CX.toAction.zero := by
    intro h
    have h0 : Part.some true = Part.some false := congrFun h 0
    exact Bool.noConfusion (Part.some_inj.mp h0)
  have hne_lfp : CX.oA.omegaQbs_lfp (sliceF CP CX streamOpHom δpT) ≠
      CX.oA.omegaQbs_lfp (sliceF CP CX streamOpHom pF) := by
    rw [hlfp_true, hlfp_false]
    intro h
    have h0 : Part.some true = Part.some false := congrFun h 0
    exact Bool.noConfusion (Part.some_inj.mp h0)
  exact ⟨hfix1, hdelta_eq, by rw [hdelta_eq]; exact hne_zero, hprop.2.1, hne_lfp⟩

end NonFlatOmegaQBSChange

end CGB.GenerativeCausalDomain
