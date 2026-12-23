import Mathlib

/-! # When can the order of experience not matter?

A body learns tasks one after another. Each task `i` is learned by `learn i p`, which returns a cost
and a learned value, starting from a prior `p`. The body forms the prior from what it already holds,
`prior i mem`, where `mem j = some v` means task `j` was learned with value `v`.

If the prior of each task reads only the learned values of its parents `P i`, then every order in
which parents come before children gives the same learned values and the same total cost. Two
consequences for curriculum design (review of the 12-22 linear world, insight #107):

* a body whose priors read nothing (`P i = []`, fitting from scratch) pays the same in every order:
  no curriculum can help it;
* a body that reuses exactly its parents pays the same under every dependency-respecting order:
  ranking by measured catalysis cannot beat plain dependency order.

Learning itself is any deterministic function of the task and the prior (each task owns its data). -/

namespace MengLi.OrderInvariance

variable {T V : Type*} [DecidableEq T]

/-- Walk an order from memory `mem`; returns final memory and total cost. -/
def run (learn : T → V → ℕ × V) (prior : T → (T → Option V) → V) :
    List T → (T → Option V) → (T → Option V) × ℕ
  | [], mem => (mem, 0)
  | i :: rest, mem =>
    let cv := learn i (prior i mem)
    let out := run learn prior rest (Function.update mem i (some cv.2))
    (out.1, cv.1 + out.2)

/-- Parents come before children, given what is already `done`. -/
def Topo (P : T → List T) : List T → List T → Prop
  | _, [] => True
  | done, i :: rest => (∀ j ∈ P i, j ∈ done) ∧ Topo P (i :: done) rest

variable (learn : T → V → ℕ × V) (prior : T → (T → Option V) → V) (P : T → List T) (r : T → ℕ)

/-- The value a task gets when every parent holds its own canonical value (needs an acyclic `P`,
witnessed by a rank `r` that decreases from child to parent). -/
def val (hr : ∀ i, ∀ j ∈ P i, r j < r i) (i : T) : V :=
  (learn i (prior i (fun j => if h : j ∈ P i then some (val hr j) else none))).2
termination_by r i
decreasing_by exact hr i j h

/-- The memory a task sees when its parents hold their canonical values. -/
def canon (hr : ∀ i, ∀ j ∈ P i, r j < r i) (i : T) : T → Option V :=
  fun j => if j ∈ P i then some (val learn prior P r hr j) else none

theorem val_eq (hr : ∀ i, ∀ j ∈ P i, r j < r i) (i : T) :
    val learn prior P r hr i = (learn i (prior i (canon learn prior P r hr i))).2 := by
  rw [val]; rfl

/-- Cost a task pays when its parents hold their canonical values. -/
def cost (hr : ∀ i, ∀ j ∈ P i, r j < r i) (i : T) : ℕ :=
  (learn i (prior i (canon learn prior P r hr i))).1

/-- Running along any dependency-respecting order costs the sum of the canonical costs, provided
the prior reads only the parents. -/
theorem run_cost (hr : ∀ i, ∀ j ∈ P i, r j < r i)
    (local_prior : ∀ i (m m' : T → Option V), (∀ j ∈ P i, m j = m' j) → prior i m = prior i m') :
    ∀ (L done : List T) (mem : T → Option V),
      (∀ j ∈ done, mem j = some (val learn prior P r hr j)) → Topo P done L →
      (run learn prior L mem).2 = (L.map (cost learn prior P r hr)).sum := by
  intro L
  induction L with
  | nil => intro _ _ _ _; simp [run]
  | cons i rest ih =>
    intro done mem hgood htopo
    obtain ⟨hpar, hrest⟩ := htopo
    have hprior : prior i mem = prior i (canon learn prior P r hr i) := by
      apply local_prior
      intro j hj
      simp [canon, hj, hgood j (hpar j hj)]
    have hgood' : ∀ j ∈ i :: done,
        Function.update mem i (some (learn i (prior i mem)).2) j = some (val learn prior P r hr j) := by
      intro j hj
      by_cases hji : j = i
      · subst hji; simp [hprior, val_eq]
      · simp only [List.mem_cons, hji, false_or] at hj
        simp [Function.update, hji, hgood j hj]
    simp only [run, List.map_cons, List.sum_cons]
    rw [ih (i :: done) _ hgood' hrest, hprior]
    rfl

/-- Two dependency-respecting orders of the same tasks, from an empty memory, cost the same. -/
theorem same_cost_of_perm (hr : ∀ i, ∀ j ∈ P i, r j < r i)
    (local_prior : ∀ i (m m' : T → Option V), (∀ j ∈ P i, m j = m' j) → prior i m = prior i m')
    (L₁ L₂ : List T) (hperm : L₁.Perm L₂) (h₁ : Topo P [] L₁) (h₂ : Topo P [] L₂) :
    (run learn prior L₁ (fun _ => none)).2 = (run learn prior L₂ (fun _ => none)).2 := by
  rw [run_cost learn prior P r hr local_prior L₁ [] _ (by simp) h₁,
      run_cost learn prior P r hr local_prior L₂ [] _ (by simp) h₂]
  exact (hperm.map _).sum_eq

omit [DecidableEq T] in
/-- Without parents every order is topological. -/
theorem topo_of_no_parents (hP : ∀ i, P i = []) : ∀ (L done : List T), Topo P done L := by
  intro L
  induction L with
  | nil => intro _; trivial
  | cons i rest ih => intro done; exact ⟨by simp [hP i], ih _⟩

/-- Fitting from scratch (the prior reads nothing): every order of the same tasks costs the same. -/
theorem scratch_order_free (p0 : T → V) (L₁ L₂ : List T) (hperm : L₁.Perm L₂) :
    (run learn (fun i _ => p0 i) L₁ (fun _ => none)).2 =
      (run learn (fun i _ => p0 i) L₂ (fun _ => none)).2 :=
  same_cost_of_perm learn (fun i _ => p0 i) (fun _ => []) (fun _ => 0) (by simp)
    (fun _ _ _ _ => rfl) L₁ L₂ hperm
    (topo_of_no_parents (fun _ => []) (by simp) L₁ []) (topo_of_no_parents (fun _ => []) (by simp) L₂ [])

/-- Reusing exactly the parents: all dependency-respecting orders cost the same, so a ranking by
measured catalysis (any further tie-break among topological orders) cannot beat dependency order. -/
theorem reuse_topo_order_free (hr : ∀ i, ∀ j ∈ P i, r j < r i)
    (local_prior : ∀ i (m m' : T → Option V), (∀ j ∈ P i, m j = m' j) → prior i m = prior i m')
    (C D : List T) (hperm : C.Perm D) (hC : Topo P [] C) (hD : Topo P [] D) :
    (run learn prior C (fun _ => none)).2 = (run learn prior D (fun _ => none)).2 :=
  same_cost_of_perm learn prior P r hr local_prior C D hperm hC hD

end MengLi.OrderInvariance
