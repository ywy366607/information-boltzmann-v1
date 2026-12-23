/-
信用在重整化中的相容（思想谱系 #122；性质 P.credit_renormalization_compatible），12-25。
只用 Lean 核心库。R : B → Q 是重整化，U : B → B 是一份证据引起的修订。

已有结果（数学资产核对，12-25；不重复发明，这里只为现役构建补一份只用核心库的版本并补三条新结论）：
* 存在性的充要条件已证：`LanguageLifeKernel.history_transition_exists_iff`（:258）、
  `InformationEconomics.causal_carrier_contract_iff`（:33）、V21.1 `reencode_factor`、V16.1 `factor_iff`；
  它们都依赖 Mathlib，且带 fallback 或 `[Nonempty]`。
* 最粗相容商（Nerode）已证：V16.1 `coarsest`（合卷快照）、`LanguageLifeKernel.CausalState.minimal`，
  线性情形 `causal_tag_compression_20261108.silent_is_largest`。下面的 `nerode_*` 是核心库版本，
  字母表取“证据修订”；取“行动 ⊕ 证据修订”即得 #122 的“未来证据 × 未来后果”。
* 合并后丢失单独修订的反例已有：`causal_tag_compression_20261108.ownership_cannot_be_replaced_by_total`、
  V18.2 `selective_edit_no_factor`；`count_forgets_retraction` 是一个离散的核心库实例。

新的三条（仓库里没有找到）：
1. 自映射的下降不需要 fallback：像外取恒等即可（`descends_iff`）。
2. 下降在 R 的像上唯一（`descent_unique_on_image`）。
3. 下降整体唯一当且仅当 R 满射；否则像外的取值是任意选择，没有任何历史决定它
   （`descent_unique_iff_surjective`）。这把“在像上定义”与“在整个目标上扩展”分开：
   证据只决定像上那一段。
-/
namespace RenormalizationCongruence

universe u v w x

section Descent
variable {B : Type u} {Q : Type v}

/-- The kernel of `R` is a congruence for `U`. -/
def Congruent (R : B → Q) (U : B → B) : Prop :=
  ∀ b₁ b₂, R b₁ = R b₂ → R (U b₁) = R (U b₂)

/-- `U'` is a descent of `U` along `R`: `R ∘ U = U' ∘ R`. -/
def Descends (R : B → Q) (U : B → B) (U' : Q → Q) : Prop :=
  ∀ b, R (U b) = U' (R b)

theorem congruent_of_descends {R : B → Q} {U : B → B} {U' : Q → Q}
    (h : Descends R U U') : Congruent R U := by
  intro b₁ b₂ hb
  rw [h b₁, h b₂, hb]

open Classical in
/-- On the image of `R` the descent is read off a preimage; off the image it is the identity
(an arbitrary choice: nothing in the body determines it). -/
noncomputable def descent (R : B → Q) (U : B → B) (q : Q) : Q :=
  if h : ∃ b, R b = q then R (U (Classical.choose h)) else q

theorem descends_descent {R : B → Q} {U : B → B} (hc : Congruent R U) :
    Descends R U (descent R U) := by
  intro b
  have h : ∃ b', R b' = R b := ⟨b, rfl⟩
  unfold descent
  rw [dite_eq_left_of_eq_true (eq_true h)]
  exact hc b (Classical.choose h) (Classical.choose_spec h).symm

/-- Exact compatibility: a descent exists iff the kernel of `R` is a congruence for `U`. -/
theorem descends_iff (R : B → Q) (U : B → B) :
    (∃ U' : Q → Q, Descends R U U') ↔ Congruent R U :=
  ⟨fun ⟨_, h⟩ => congruent_of_descends h, fun hc => ⟨descent R U, descends_descent hc⟩⟩

/-- What the evidence determines: any two descents agree on the image of `R`. -/
theorem descent_unique_on_image {R : B → Q} {U : B → B} {U₁ U₂ : Q → Q}
    (h₁ : Descends R U U₁) (h₂ : Descends R U U₂) (b : B) : U₁ (R b) = U₂ (R b) := by
  rw [← h₁ b, ← h₂ b]

/-- When `R` is onto, the descent is unique. -/
theorem descent_unique_of_surjective {R : B → Q} {U : B → B} {U₁ U₂ : Q → Q}
    (hR : ∀ q, ∃ b, R b = q) (h₁ : Descends R U U₁) (h₂ : Descends R U U₂) : U₁ = U₂ := by
  funext q
  obtain ⟨b, rfl⟩ := hR q
  exact descent_unique_on_image h₁ h₂ b

open Classical in
/-- Global uniqueness of the descent holds exactly when `R` is onto (given one descent and a
nonempty body). Off the image the value is a free choice that no history determines. -/
theorem descent_unique_iff_surjective {R : B → Q} {U : B → B} (b₀ : B) {U₀ : Q → Q}
    (h₀ : Descends R U U₀) :
    (∀ U₁ U₂ : Q → Q, Descends R U U₁ → Descends R U U₂ → U₁ = U₂) ↔ (∀ q, ∃ b, R b = q) := by
  constructor
  · intro huniq q
    apply Classical.byContradiction
    intro hq
    -- change U₀ at q only, to a value different from U₀ q
    have hne : R b₀ ≠ q := fun h => hq ⟨b₀, h⟩
    let alt : Q := if U₀ q = q then R b₀ else q
    have halt : alt ≠ U₀ q := by
      show (if U₀ q = q then R b₀ else q) ≠ U₀ q
      by_cases h : U₀ q = q
      · simp only [h, ite_true]; exact hne
      · simp only [h, ite_false]; exact fun e => h e.symm
    let U₁ : Q → Q := fun q' => if q' = q then alt else U₀ q'
    have h₁ : Descends R U U₁ := by
      intro b
      have hb : R b ≠ q := fun h => hq ⟨b, h⟩
      show R (U b) = (if R b = q then alt else U₀ (R b))
      simp only [hb, ite_false]; exact h₀ b
    have := congrFun (huniq U₁ U₀ h₁ h₀) q
    have hq' : U₁ q = alt := by simp only [U₁, ite_true]
    exact halt (hq' ▸ this)
  · intro hR U₁ U₂ h₁ h₂
    exact descent_unique_of_surjective hR h₁ h₂

end Descent

section Nerode
variable {B : Type u} {E : Type v} {V : Type w} {Q : Type x}

/-- Apply a finite evidence sequence, first element first. -/
def run (U : E → B → B) : List E → B → B
  | [], b => b
  | e :: es, b => run U es (U e b)

/-- Same future consequences after every finite evidence sequence. -/
def NerodeEq (U : E → B → B) (O : B → V) (b₁ b₂ : B) : Prop :=
  ∀ es : List E, O (run U es b₁) = O (run U es b₂)

theorem nerode_respects_readout {U : E → B → B} {O : B → V} {b₁ b₂ : B}
    (h : NerodeEq U O b₁ b₂) : O b₁ = O b₂ := h []

theorem nerode_congruent {U : E → B → B} {O : B → V} {b₁ b₂ : B}
    (h : NerodeEq U O b₁ b₂) (e : E) : NerodeEq U O (U e b₁) (U e b₂) :=
  fun es => h (e :: es)

/-- The coarsest compatible renormalization: if `O` factors through `R` and the kernel of `R`
is a congruence for every update, then `R` only identifies Nerode-equivalent states. -/
theorem nerode_coarsest {U : E → B → B} {O : B → V} (R : B → Q) (O' : Q → V)
    (hO : ∀ b, O b = O' (R b)) (hc : ∀ e, Congruent R (U e)) :
    ∀ b₁ b₂, R b₁ = R b₂ → NerodeEq U O b₁ b₂ := by
  intro b₁ b₂ hb es
  induction es generalizing b₁ b₂ with
  | nil => simp only [run]; rw [hO, hO, hb]
  | cons e es ih => exact ih (U e b₁) (U e b₂) (hc e b₁ b₂ hb)

end Nerode

section Counterexample

/-- A history of verdicts, newest first; the compressed state keeps only the success count. -/
def successes : List Bool → Nat
  | [] => 0
  | true :: bs => successes bs + 1
  | false :: bs => successes bs

/-- One more observation descends: the count after it depends only on the count before. -/
theorem count_descends_observation (v : Bool) :
    Descends successes (fun bs => v :: bs) (fun n => if v then n + 1 else n) := by
  intro bs
  cases v <;> rfl

/-- Retracting one specific contribution (the newest verdict, found wrong later) does not:
two histories with the same count need different revisions. -/
theorem count_forgets_retraction : ¬ Congruent successes List.tail := by
  intro h
  have := h [true, false] [false, true] rfl
  exact absurd this (by decide)

end Counterexample

end RenormalizationCongruence

