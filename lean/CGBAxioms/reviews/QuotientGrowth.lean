/-
相容商随成长变化（思想谱系 #123 的数学入口），核心组草稿 12-25。只用 Lean 核心库。

设定与 `reviews/RenormalizationCongruence.lean` 相同：身体状态 B，可用操作（行动、工具、取证方式、
证据修订）的字母表 E，更新 U : E → B → B，后果读出 O : B → V。NerodeEq U O 是“对一切有限操作序列
后果相同”，在固定字母表下是最粗的相容商（那边的 `nerode_coarsest`，V16.1 `coarsest`）。

这里回答两件事：
(i)  成长单调：字母表扩大（旧操作保持原义）或读出变细（新的取证方式）时，Nerode 等价只会变细
     （`nerode_antitone`，及两个特例 `nerode_antitone_alphabet`、`nerode_antitone_readout`）。
     反过来说：撤掉操作只会让商变粗。商的变化方向由可用操作的包含关系决定。
(ii) 分裂与不可无代价恢复：
     * 一般形式 `merged_body_cannot_follow_growth`：一个只保留商 R 的身体，若 R 合并了两段在新字母表下
       可区分的状态，则必有某个新字母表中的操作在 R 上没有相容的下降（她无法在压缩态上正确执行它）。
     * 具体例子（两位状态，读出第一位，旧操作只动第一位，新操作 `copy` 把第二位抄进第一位）：
       旧商恰好按第一位分两类（`old_nerode_iff`），新商把四个状态全部分开（`new_nerode_iff`）；
       只保留旧商的身体不存在任何函数能给出 `copy` 后的读出（`old_quotient_cannot_answer_copy`）；
       旧商上不存在 `copy` 的下降（`copy_does_not_descend`）。
     * 恢复的代价 `recovery_needs_separating_side_information`：要从商 R 加旁路信息 σ 正确回答新读出，
       σ 必须把被合并的那对状态分开；所以旁路通道至少取两个值，且它承载的正是被消去的区别
       （再取证、重读、问人或重新学习都要付这一份）。`recovery_exists_with_lost_bit` 给出在例子里
       付这一位就够的构造。
(iii) `every_merge_is_fragile`：只要读出不恒定，任何两个不同状态都会被某个“只加一个新操作”的扩张分开。
     所以“哪些区别可以消去”不能只由当前字母表判定，它是对未来可用操作的押注；#123 必然是经济问题
     （新操作出现的可能 × 再取证代价 对 保存代价），不是纯代数问题。
-/
namespace QuotientGrowth

universe u v w x y

section General
variable {B : Type u} {V : Type w}

/-- Apply a finite operation sequence, first element first. -/
def run {E : Type v} (U : E → B → B) : List E → B → B
  | [], b => b
  | e :: es, b => run U es (U e b)

/-- Same consequence readout after every finite operation sequence over the alphabet `E`. -/
def NerodeEq {E : Type v} (U : E → B → B) (O : B → V) (b₁ b₂ : B) : Prop :=
  ∀ es : List E, O (run U es b₁) = O (run U es b₂)

theorem run_map {E : Type v} {E' : Type x} (U : E → B → B) (U' : E' → B → B) (ι : E → E')
    (hι : ∀ e b, U' (ι e) b = U e b) (es : List E) (b : B) :
    run U' (es.map ι) b = run U es b := by
  induction es generalizing b with
  | nil => rfl
  | cons e es ih => simp only [List.map, run]; rw [hι]; exact ih _

/-- (i) Growth is monotone. The new alphabet `E'` contains the old one through `ι` with the old
operations keeping their meaning, and the old readout is a function `g` of the new one (a new way
of taking evidence can only add to what is read). Then equivalence after growth implies
equivalence before: the compatible quotient can only become finer. -/
theorem nerode_antitone {E : Type v} {E' : Type x} {V' : Type y}
    (U : E → B → B) (U' : E' → B → B) (ι : E → E') (hι : ∀ e b, U' (ι e) b = U e b)
    (O : B → V) (O' : B → V') (g : V' → V) (hg : ∀ b, O b = g (O' b))
    {b₁ b₂ : B} (h : NerodeEq U' O' b₁ b₂) : NerodeEq U O b₁ b₂ := by
  intro es
  rw [hg, hg, ← run_map U U' ι hι es b₁, ← run_map U U' ι hι es b₂, h (es.map ι)]

/-- Special case: more operations, same readout. -/
theorem nerode_antitone_alphabet {E : Type v} {E' : Type x}
    (U : E → B → B) (U' : E' → B → B) (ι : E → E') (hι : ∀ e b, U' (ι e) b = U e b)
    (O : B → V) {b₁ b₂ : B} (h : NerodeEq U' O b₁ b₂) : NerodeEq U O b₁ b₂ :=
  nerode_antitone U U' ι hι O O id (fun _ => rfl) h

/-- Special case: same operations, a finer readout (a new way of taking evidence). -/
theorem nerode_antitone_readout {E : Type v} {V' : Type y}
    (U : E → B → B) (O : B → V) (O' : B → V') (g : V' → V) (hg : ∀ b, O b = g (O' b))
    {b₁ b₂ : B} (h : NerodeEq U O' b₁ b₂) : NerodeEq U O b₁ b₂ :=
  nerode_antitone U U id (fun _ _ => rfl) O O' g hg h

/-- The kernel of `R` is a congruence for `T` (as in RenormalizationCongruence). -/
def Congruent {Q : Type y} (R : B → Q) (T : B → B) : Prop :=
  ∀ b₁ b₂, R b₁ = R b₂ → R (T b₁) = R (T b₂)

/-- Coarsest compatible compression (core-library copy of `nerode_coarsest`). -/
theorem nerode_coarsest {E : Type v} {Q : Type y} (U : E → B → B) (O : B → V) (R : B → Q)
    (O' : Q → V) (hO : ∀ b, O b = O' (R b)) (hc : ∀ e, Congruent R (U e)) :
    ∀ b₁ b₂, R b₁ = R b₂ → NerodeEq U O b₁ b₂ := by
  intro b₁ b₂ hb es
  induction es generalizing b₁ b₂ with
  | nil => simp only [run]; rw [hO, hO, hb]
  | cons e es ih => exact ih (U e b₁) (U e b₂) (hc e b₁ b₂ hb)

/-- (ii, general) A body that keeps only `R`, reads its consequences off `R`, and has merged two
states that the grown alphabet distinguishes, cannot follow the grown alphabet: some operation of
it has no compatible descent to `R`. -/
theorem merged_body_cannot_follow_growth {E' : Type x} {Q : Type y} (U' : E' → B → B)
    (O : B → V) (R : B → Q) (O' : Q → V) (hO : ∀ b, O b = O' (R b))
    {b₁ b₂ : B} (hm : R b₁ = R b₂) (hsplit : ¬ NerodeEq U' O b₁ b₂) :
    ¬ ∀ e, Congruent R (U' e) :=
  fun hc => hsplit (nerode_coarsest U' O R O' hO hc b₁ b₂ hm)

/-- Recovery from the compressed state plus side information `σ` (a probe, a re-read, a question,
relearning) answers a readout `r` correctly only if `σ` separates every merged pair that `r`
separates: the side channel must carry exactly the eliminated distinction. -/
theorem recovery_needs_separating_side_information {Q : Type y} {W : Type x} {V' : Type v}
    (R : B → Q) (r : B → V') (σ : B → W) (f : Q → W → V') (hf : ∀ b, f (R b) (σ b) = r b)
    {b₁ b₂ : B} (hm : R b₁ = R b₂) (hr : r b₁ ≠ r b₂) : σ b₁ ≠ σ b₂ := by
  intro hs
  apply hr
  rw [← hf b₁, ← hf b₂, hm, hs]

/-- With no side information (`W` a single point) recovery is impossible. -/
theorem no_free_recovery {Q : Type y} {V' : Type v} (R : B → Q) (r : B → V')
    {b₁ b₂ : B} (hm : R b₁ = R b₂) (hr : r b₁ ≠ r b₂) :
    ¬ ∃ f : Q → V', ∀ b, f (R b) = r b := by
  rintro ⟨f, hf⟩
  exact recovery_needs_separating_side_information R r (fun _ => ()) (fun q _ => f q)
    (fun b => hf b) hm hr rfl

/-- Extend an alphabet by one new operation. -/
def extend {E : Type v} (U : E → B → B) (T : B → B) : Option E → B → B
  | none, b => T b
  | some e, b => U e b

/-- No merge is safe against every possible growth: if the readout takes two different values
somewhere, then any two different states are split by some one-operation extension of the
alphabet (old operations unchanged). Which merges are harmless is therefore a bet on which
operations will become available, not a fact about the present alphabet. -/
theorem every_merge_is_fragile [DecidableEq B] {E : Type v} (U : E → B → B) (O : B → V)
    {c₀ c₁ : B} (hc : O c₀ ≠ O c₁) {b₁ b₂ : B} (hb : b₁ ≠ b₂) :
    ∃ T : B → B, ¬ NerodeEq (extend U T) O b₁ b₂ := by
  refine ⟨fun b => if b = b₁ then c₀ else c₁, fun h => hc ?_⟩
  have := h [none]
  simp only [run, extend, ite_true, Ne.symm hb, ite_false] at this
  exact this

theorem extend_some {E : Type v} (U : E → B → B) (T : B → B) (e : E) (b : B) :
    extend U T (some e) b = U e b := rfl

end General

section Example
/-! Two-bit body. Readout: the first bit. Old operations touch only the first bit; the new
operation `copy` writes the second bit into the first (a new tool that makes a so-far idle
distinction consequential). -/

abbrev St := Bool × Bool

inductive OldOp | keep | flip
  deriving DecidableEq

inductive NewOp | old (o : OldOp) | copy
  deriving DecidableEq

def stepOld : OldOp → St → St
  | .keep, s => s
  | .flip, (a, b) => (!a, b)

def stepNew : NewOp → St → St
  | .old o, s => stepOld o s
  | .copy, (_, b) => (b, b)

def obs (s : St) : Bool := s.1

theorem stepNew_old (o : OldOp) (s : St) : stepNew (.old o) s = stepOld o s := rfl

/-- Under the old alphabet the first bit after any word depends only on the first bit before. -/
theorem run_old_fst (es : List OldOp) (s t : St) (h : s.1 = t.1) :
    (run stepOld es s).1 = (run stepOld es t).1 := by
  induction es generalizing s t with
  | nil => exact h
  | cons e es ih =>
    apply ih
    cases e
    · exact h
    · obtain ⟨a, b⟩ := s; obtain ⟨c, d⟩ := t
      show (!a) = (!c)
      simp only at h
      rw [h]

/-- Old quotient: exactly two classes, by the first bit. -/
theorem old_nerode_iff (s t : St) : NerodeEq stepOld obs s t ↔ s.1 = t.1 :=
  ⟨fun h => h [], fun h es => run_old_fst es s t h⟩

/-- New quotient: all four states are distinct. -/
theorem new_nerode_iff (s t : St) : NerodeEq stepNew obs s t ↔ s = t := by
  constructor
  · intro h
    have h0 := h []
    have h1 := h [.copy]
    obtain ⟨a, b⟩ := s; obtain ⟨c, d⟩ := t
    simp only [run, stepNew, obs] at h0 h1
    rw [h0, h1]
  · intro h; subst h; intro _; rfl

/-- The pair that growth splits. -/
theorem split_pair :
    NerodeEq stepOld obs (false, false) (false, true) ∧
    ¬ NerodeEq stepNew obs (false, false) (false, true) := by
  refine ⟨(old_nerode_iff _ _).2 rfl, fun h => ?_⟩
  have := (new_nerode_iff _ _).1 h
  exact absurd this (by decide)

/-- The old coarsest quotient, as a body that keeps only it. -/
def oldQ : Type := Quot (NerodeEq stepOld obs)
def oldR (s : St) : oldQ := Quot.mk _ s

theorem oldR_merges : oldR (false, false) = oldR (false, true) :=
  Quot.sound split_pair.1

/-- A body holding only the old quotient cannot give the readout after the new operation. -/
theorem old_quotient_cannot_answer_copy :
    ¬ ∃ f : oldQ → Bool, ∀ s, f (oldR s) = obs (stepNew .copy s) :=
  no_free_recovery oldR (fun s => obs (stepNew .copy s)) oldR_merges (by decide)

/-- The readout descends to the old quotient (it is part of what the old quotient keeps). -/
def oldObs : oldQ → Bool := Quot.lift obs (fun _ _ (h : NerodeEq stepOld obs _ _) => h [])

theorem oldObs_spec (s : St) : obs s = oldObs (oldR s) := rfl

/-- Nor can it carry the new operation forward on the compressed state. -/
theorem copy_does_not_descend :
    ¬ ∃ T : oldQ → oldQ, ∀ s, oldR (stepNew .copy s) = T (oldR s) := by
  rintro ⟨T, hT⟩
  apply old_quotient_cannot_answer_copy
  exact ⟨fun q => oldObs (T q), fun s => by show oldObs (T (oldR s)) = _; rw [← hT s]; rfl⟩

/-- The general theorem, instantiated: the old quotient is not a congruence for the grown alphabet. -/
theorem old_quotient_not_congruent :
    ¬ ∀ e, Congruent oldR (stepNew e) := by
  exact merged_body_cannot_follow_growth stepNew obs oldR oldObs oldObs_spec oldR_merges split_pair.2

/-- Paying one bit is enough here: the old class plus the re-acquired second bit answers `copy`. -/
theorem recovery_exists_with_lost_bit :
    ∃ f : oldQ → Bool → Bool, ∀ s, f (oldR s) s.2 = obs (stepNew .copy s) :=
  ⟨fun _ b => b, fun ⟨_, _⟩ => rfl⟩

end Example

#print axioms nerode_antitone
#print axioms nerode_antitone_alphabet
#print axioms nerode_antitone_readout
#print axioms merged_body_cannot_follow_growth
#print axioms recovery_needs_separating_side_information
#print axioms no_free_recovery
#print axioms old_nerode_iff
#print axioms new_nerode_iff
#print axioms split_pair
#print axioms old_quotient_cannot_answer_copy
#print axioms copy_does_not_descend
#print axioms old_quotient_not_congruent
#print axioms recovery_exists_with_lost_bit
#print axioms every_merge_is_fragile

end QuotientGrowth
