/-
经历索引容量（R007 校准 C1），12-23。只用 Lean 核心库。
出处：世界审阅 `world_fill.md` 第 1.2 节的三条命题；设计稿 fill.v1/v2 第 2.1 节。

背景：身体把每拍看到的公开字节按词切段，放进一个固定容量 C 的先进先出环。界膜每拍最多 B = 1600
字节；带标签的行写作 `【X】正文\n`，【 与 】 在 UTF-8 里各 3 字节，换行 1 字节（可缺）。

一、段数界（`Segments`）。
* 单位（字符）的类型 α 任意，`w : α → Nat` 是每个单位的字节数，只假设 `w a ≥ 1`；分隔符是任意谓词
  `sep : α → Bool`。“词”是不含分隔符的极大连续段，用 `wordsFrom` 逐单位计数（一个非分隔单位，若它
  在开头或前一个单位是分隔符，就开始一个新词）。
* `words_double_le`：2·词数 ≤ 长度 + 1，即词数 ≤ (长度 + 1)/2。`length_le_bytes`：长度 ≤ 字节数。
* 一行 `Line` = 标签 + 正文 + 是否有换行，字节数 `lineBytes = 3 + |X| + 3 + |正文| + [换行]`。
  `line_segments_double`：2·(1 + 标签词数 + 正文词数) ≤ 行字节数。它同时覆盖两种切法：
    - v1（标签整段算一段）：`segWhole = 1 + 正文词数`，`whole_le_half`；
    - v2（标签也按词切，设计稿 2.1）：`segSplit = 标签词数 + 正文词数`，`split_le_half`。
  两者都不需要 |X| ≥ 1，也不需要行末换行：两个括号的 6 字节已经够付。审阅稿里的前提
  “|X| ≥ 1、行 ≥ |X|+|正文|+7” 是充分的（`whole_le_half_of_bytes`），但不是必要的。
* 字符层（括号按 1 个单位计）上的界更紧：v2 照样成立（`char_split_double`），v1 必须 |X| ≥ 1
  （`char_whole_double`），否则 `【】x` 有 2 段、3 个字符，反例 `char_whole_needs_tag`。
  所以对按字节计数的界膜，空标签无害；若以后把容量改按字符计，v1 须保留非空标签前提。
* 一拍的所有行：若各行字节之和 ≤ B，则段数之和 ≤ B/2（`tick_segments_le_half`），
  B = 1600 时 ≤ 800（`tick_segments_le_800`，两种切法都给出）。

二、先进先出留存（`Fifo`）。
* `ins t` 是第 t 拍插入的条目（按插入次序）；`ring C ins t` 是处理完第 0..t−1 拍后的环：
  每拍先追加，再按插入次序淘汰最旧的，直到不超过 C 条（`push`）。
* `ring_eq_lastK`：环恰好是全部历史的最后 C 条。
* `fifo_retention`：若每拍插入 ≤ S 条、x 在第 t0 拍插入、S·(t − t0 + 1) ≤ C，则处理完第 t 拍后 x
  仍在环里；`fifo_retention_floor`：等价地，对所有 t ≤ t0 + ⌊C/S⌋ − 1（S > 0）成立；
  `fifo_retention_horizon`：C ≥ S·(D+1) 时，x 至少留到 t0 + D。
* 前提（写进模型）：环里只放非保留条目，保留集另行计容量、不占 C。若保留条目占用 C，有效容量变小，
  上述界不成立；本文件不建模保留集。

三、期限（`Deadline`）。
* 送达拍 d ≥ 创建拍 c、期限 = c + D，所以送达后最多需要留 D 拍（`deadline_within`）。
* `task_line_retained`：C ≥ S·(D+1) 时，送达拍插入的任何条目在 [d, c+D] 的每一拍都在环里。
* `task_line_retained_membrane`：把一、二、三接起来：每拍插入的段是该拍各行切出来的段、各行字节之和
  ≤ 1600，则 C ≥ 800·61 = 48,800（D = 60）、C ≥ 800·121 = 96,800（D = 120）时，
  任何任务行的段从送达到期限都在环里。

证明覆盖的只是这里的 Lean 定义。现役 Python 是否与它一致，另由测试核对
（`test_segment_bound.py`：梦漓-N `ways.py` 的 `TAGGED`、`WORD` 正则在随机字节与随机行上与
`wordsFrom` 逐例一致，段数 ≤ 字节数/2，含 `［］` 替换与行末无换行）。没有覆盖的：
* TAGGED 的各个匹配是观察里互不相交的子串、其字节和 ≤ 本拍字节，这里是前提（`tickBytes ≤ B`），
  由测试检查；`utf-8` 的 'replace' 解码中每个字符至少对应一个原始字节，也是前提（`w ≥ 1`）。
* 环的实现（是否真的按插入次序淘汰、是否把保留条目挤出 C）、身体是否只索引带标签的行
  （书页不进索引）、任务行是否在送达那一拍插入，都是实现层的事实，不在证明之内。
* 期限的世界规则（`deadline_tick = tick + deadline_ticks`、送达拍 ≥ 创建拍）取自世界审阅的核读，
  这里只作前提。
-/
namespace IndexCapacity

universe u v

section Segments
variable {α : Type u}

/-- Count maximal runs of non-separator units. `inW` says the previous unit was a word unit. -/
def wordsFrom (sep : α → Bool) : Bool → List α → Nat
  | _, [] => 0
  | inW, a :: as =>
      if sep a then wordsFrom sep false as
      else (if inW then 0 else 1) + wordsFrom sep true as

/-- Number of words (maximal separator-free runs) of a unit list. -/
def words (sep : α → Bool) (l : List α) : Nat := wordsFrom sep false l

/-- Byte size of a unit list. -/
def bytes (w : α → Nat) : List α → Nat
  | [] => 0
  | a :: as => w a + bytes w as

theorem wordsFrom_double (sep : α → Bool) :
    ∀ l : List α, 2 * wordsFrom sep false l ≤ l.length + 1 ∧ 2 * wordsFrom sep true l ≤ l.length
  | [] => by simp [wordsFrom]
  | a :: as => by
    have ih := wordsFrom_double sep as
    cases h : sep a <;> simp [wordsFrom, h] <;> omega

/-- Words ≤ (length + 1)/2, in multiplied form. -/
theorem words_double_le (sep : α → Bool) (l : List α) : 2 * words sep l ≤ l.length + 1 :=
  (wordsFrom_double sep l).1

theorem words_le (sep : α → Bool) (l : List α) : words sep l ≤ (l.length + 1) / 2 :=
  (Nat.le_div_iff_mul_le (by decide)).2 (by have := words_double_le sep l; omega)

theorem length_le_bytes (w : α → Nat) (hw : ∀ a, 1 ≤ w a) : ∀ l : List α, l.length ≤ bytes w l
  | [] => by simp [bytes]
  | a :: as => by
    have := length_le_bytes w hw as
    have := hw a
    simp [bytes]; omega

theorem words_double_le_bytes (sep : α → Bool) (w : α → Nat) (hw : ∀ a, 1 ≤ w a) (l : List α) :
    2 * words sep l ≤ bytes w l + 1 := by
  have := words_double_le sep l; have := length_le_bytes w hw l; omega

/-- A tagged line `【tag】body` with an optional trailing newline. -/
structure Line (α : Type u) where
  tag : List α
  body : List α
  newline : Bool

/-- UTF-8 bytes of a line: `【` and `】` are 3 bytes each, the newline 1. -/
def lineBytes (w : α → Nat) (ln : Line α) : Nat :=
  3 + bytes w ln.tag + 3 + bytes w ln.body + (if ln.newline then 1 else 0)

/-- v1: the tag is one segment, the body is cut into words. -/
def segWhole (sep : α → Bool) (ln : Line α) : Nat := 1 + words sep ln.body

/-- v2 (design 2.1): the tag is cut into words like the body. -/
def segSplit (sep : α → Bool) (ln : Line α) : Nat := words sep ln.tag + words sep ln.body

/-- Even counting the whole tag as one segment *and* its words, a line pays 2 bytes a segment. -/
theorem line_segments_double (sep : α → Bool) (w : α → Nat) (hw : ∀ a, 1 ≤ w a) (ln : Line α) :
    2 * (1 + words sep ln.tag + words sep ln.body) ≤ lineBytes w ln := by
  have ht := words_double_le_bytes sep w hw ln.tag
  have hb := words_double_le_bytes sep w hw ln.body
  unfold lineBytes
  split <;> omega

theorem whole_double (sep : α → Bool) (w : α → Nat) (hw : ∀ a, 1 ≤ w a) (ln : Line α) :
    2 * segWhole sep ln ≤ lineBytes w ln := by
  have := line_segments_double sep w hw ln; unfold segWhole; omega

theorem split_double (sep : α → Bool) (w : α → Nat) (hw : ∀ a, 1 ≤ w a) (ln : Line α) :
    2 * segSplit sep ln ≤ lineBytes w ln := by
  have := line_segments_double sep w hw ln; unfold segSplit; omega

theorem whole_le_half (sep : α → Bool) (w : α → Nat) (hw : ∀ a, 1 ≤ w a) (ln : Line α) :
    segWhole sep ln ≤ lineBytes w ln / 2 :=
  (Nat.le_div_iff_mul_le (by decide)).2 (by have := whole_double sep w hw ln; omega)

theorem split_le_half (sep : α → Bool) (w : α → Nat) (hw : ∀ a, 1 ≤ w a) (ln : Line α) :
    segSplit sep ln ≤ lineBytes w ln / 2 :=
  (Nat.le_div_iff_mul_le (by decide)).2 (by have := split_double sep w hw ln; omega)

/-- The review's own form: any line size `n ≥ |X| + |body| + 7` with `|X| ≥ 1` also works
(these premises are sufficient, not needed). -/
theorem whole_le_half_of_bytes (sep : α → Bool) (tag body : List α) (n : Nat)
    (htag : 1 ≤ tag.length) (hn : tag.length + body.length + 7 ≤ n) :
    1 + words sep body ≤ n / 2 :=
  (Nat.le_div_iff_mul_le (by decide)).2 (by have := words_double_le sep body; omega)

/-- Character level (each bracket one unit): the split cut still pays 2 units a segment. -/
theorem char_split_double (sep : α → Bool) (tag body : List α) :
    2 * (words sep tag + words sep body) ≤ tag.length + body.length + 2 := by
  have := words_double_le sep tag; have := words_double_le sep body; omega

/-- Character level, whole-tag cut: needs a non-empty tag. -/
theorem char_whole_double (sep : α → Bool) (tag body : List α) (htag : tag ≠ []) :
    2 * (1 + words sep body) ≤ tag.length + body.length + 2 := by
  have := words_double_le sep body
  have : 1 ≤ tag.length := by
    cases tag with
    | nil => exact absurd rfl htag
    | cons _ _ => simp
  omega

/-- Counterexample: `【】x` has 3 characters and 2 whole-tag segments. -/
theorem char_whole_needs_tag :
    ¬ (2 * (1 + words (fun _ : Unit => false) [()]) ≤ ([] : List Unit).length + [()].length + 2) := by
  decide

/-- Sum over the lines of one tick. -/
def sumOver (f : Line α → Nat) : List (Line α) → Nat
  | [] => 0
  | ln :: lns => f ln + sumOver f lns

theorem sumOver_double (f g : Line α → Nat) (h : ∀ ln, 2 * f ln ≤ g ln) :
    ∀ lns : List (Line α), 2 * sumOver f lns ≤ sumOver g lns
  | [] => by simp [sumOver]
  | ln :: lns => by
    have := sumOver_double f g h lns; have := h ln
    simp [sumOver]; omega

/-- One tick: if the lines' bytes sum to at most `B`, their segments sum to at most `B/2`. -/
theorem tick_segments_le_half (seg : Line α → Nat) (w : α → Nat)
    (hseg : ∀ ln, 2 * seg ln ≤ lineBytes w ln) (lns : List (Line α)) (B : Nat)
    (hB : sumOver (lineBytes w) lns ≤ B) : sumOver seg lns ≤ B / 2 :=
  (Nat.le_div_iff_mul_le (by decide)).2
    (by have := sumOver_double seg (lineBytes w) hseg lns; omega)

theorem tick_segments_le_800 (sep : α → Bool) (w : α → Nat) (hw : ∀ a, 1 ≤ w a)
    (lns : List (Line α)) (hB : sumOver (lineBytes w) lns ≤ 1600) :
    sumOver (segWhole sep) lns ≤ 800 ∧ sumOver (segSplit sep) lns ≤ 800 :=
  ⟨tick_segments_le_half _ w (whole_double sep w hw) lns 1600 hB,
   tick_segments_le_half _ w (split_double sep w hw) lns 1600 hB⟩

end Segments

section Fifo
variable {β : Type v}

/-- The last `C` elements. -/
def lastK (C : Nat) (l : List β) : List β := l.drop (l.length - C)

/-- One tick: append the new entries, then evict the oldest (in insertion order) until at most
`C` remain. The ring holds non-retained entries only; the retained set has its own capacity. -/
def push (C : Nat) (ring new : List β) : List β := lastK C (ring ++ new)

/-- Everything inserted during ticks `0 .. t-1`, in insertion order. -/
def hist (ins : Nat → List β) : Nat → List β
  | 0 => []
  | t + 1 => hist ins t ++ ins t

/-- The ring after ticks `0 .. t-1`. -/
def ring (C : Nat) (ins : Nat → List β) : Nat → List β
  | 0 => []
  | t + 1 => push C (ring C ins t) (ins t)

theorem lastK_append_lastK (C : Nat) (l m : List β) :
    lastK C (lastK C l ++ m) = lastK C (l ++ m) := by
  unfold lastK
  have hk : l.length - C ≤ l.length := Nat.sub_le _ _
  rw [← List.drop_append_of_le_length hk, List.drop_drop]
  congr 1
  simp only [List.length_append, List.length_drop]
  omega

theorem ring_eq_lastK (C : Nat) (ins : Nat → List β) : ∀ t, ring C ins t = lastK C (hist ins t)
  | 0 => by simp [ring, hist, lastK]
  | t + 1 => by
    simp only [ring, hist, push]
    rw [ring_eq_lastK C ins t, lastK_append_lastK]

theorem hist_extend (ins : Nat → List β) (S : Nat) (hS : ∀ t, (ins t).length ≤ S) (t0 : Nat) :
    ∀ k, ∃ R : List β, hist ins (t0 + k + 1) = hist ins t0 ++ ins t0 ++ R ∧ R.length ≤ S * k
  | 0 => ⟨[], by simp [hist]⟩
  | k + 1 => by
    obtain ⟨R, hR, hlen⟩ := hist_extend ins S hS t0 k
    refine ⟨R ++ ins (t0 + k + 1), ?_, ?_⟩
    · show hist ins (t0 + k + 1) ++ ins (t0 + k + 1) = _
      rw [hR]; simp
    · have := hS (t0 + k + 1)
      simp only [List.length_append, Nat.mul_succ]; omega

/-- (2) FIFO retention: an entry inserted at tick `t0` is still in the ring after tick `t`
whenever `S·(t − t0 + 1) ≤ C`. -/
theorem fifo_retention (C S : Nat) (ins : Nat → List β) (hS : ∀ t, (ins t).length ≤ S)
    {t0 : Nat} {x : β} (hx : x ∈ ins t0) {t : Nat} (ht : t0 ≤ t) (hC : S * (t - t0 + 1) ≤ C) :
    x ∈ ring C ins (t + 1) := by
  obtain ⟨R, hR, hlen⟩ := hist_extend ins S hS t0 (t - t0)
  have he : t0 + (t - t0) + 1 = t + 1 := by omega
  rw [he] at hR
  rw [ring_eq_lastK, hR, lastK]
  have hR' : S * (t - t0) + S = S * (t - t0 + 1) := by rw [Nat.mul_succ]
  have hk : (hist ins t0 ++ ins t0 ++ R).length - C ≤ (hist ins t0).length := by
    have := hS t0
    simp only [List.length_append]; omega
  rw [List.append_assoc, List.drop_append_of_le_length (by simpa using hk)]
  simp [hx]

/-- The same with the floor: for all `t ≤ t0 + ⌊C/S⌋ − 1`. -/
theorem fifo_retention_floor (C S : Nat) (hSpos : 0 < S) (ins : Nat → List β)
    (hS : ∀ t, (ins t).length ≤ S) {t0 : Nat} {x : β} (hx : x ∈ ins t0) {t : Nat} (ht : t0 ≤ t)
    (hfloor : t + 1 ≤ t0 + C / S) : x ∈ ring C ins (t + 1) := by
  apply fifo_retention C S ins hS hx ht
  have h1 : t - t0 + 1 ≤ C / S := by omega
  have h2 := (Nat.le_div_iff_mul_le hSpos).1 h1
  rw [Nat.mul_comm]; exact h2

/-- Corollary: with `C ≥ S·(D+1)` the entry stays through tick `t0 + D`. -/
theorem fifo_retention_horizon (C S D : Nat) (ins : Nat → List β) (hS : ∀ t, (ins t).length ≤ S)
    (hCap : S * (D + 1) ≤ C) {t0 : Nat} {x : β} (hx : x ∈ ins t0) {t : Nat} (ht : t0 ≤ t)
    (htD : t ≤ t0 + D) : x ∈ ring C ins (t + 1) := by
  apply fifo_retention C S ins hS hx ht
  exact Nat.le_trans (Nat.mul_le_mul_left S (by omega)) hCap

end Fifo

section Deadline
variable {α : Type u} {β : Type v}

/-- (3) Delivery `d ≥ c`, deadline `c + D`: after delivery at most `D` ticks are needed. -/
theorem deadline_within (c d D : Nat) (hd : c ≤ d) : c + D ≤ d + D := by omega

/-- A task-line entry inserted at its delivery tick stays in the ring at every tick of
`[d, c + D]` once `C ≥ S·(D+1)`. -/
theorem task_line_retained (C S D : Nat) (ins : Nat → List β) (hS : ∀ t, (ins t).length ≤ S)
    (hCap : S * (D + 1) ≤ C) {c d : Nat} (hd : c ≤ d) {x : β} (hx : x ∈ ins d) {t : Nat}
    (ht : d ≤ t) (htD : t ≤ c + D) : x ∈ ring C ins (t + 1) :=
  fifo_retention_horizon C S D ins hS hCap hx ht (by omega)

/-- Everything together under the membrane: each tick's inserted segments are the segments cut
from that tick's lines (any cut paying 2 bytes a segment, e.g. `segWhole` or `segSplit`), the
lines of a tick total at most 1600 bytes. Then `C ≥ 800·(D+1)` keeps every task-line segment from
delivery to deadline. -/
theorem task_line_retained_membrane (C D : Nat) (w : α → Nat) (seg : Line α → Nat)
    (hseg : ∀ ln, 2 * seg ln ≤ lineBytes w ln) (lines : Nat → List (Line α))
    (hbytes : ∀ t, sumOver (lineBytes w) (lines t) ≤ 1600) (ins : Nat → List β)
    (hcount : ∀ t, (ins t).length = sumOver seg (lines t)) (hCap : 800 * (D + 1) ≤ C)
    {c d : Nat} (hd : c ≤ d) {x : β} (hx : x ∈ ins d) {t : Nat} (ht : d ≤ t) (htD : t ≤ c + D) :
    x ∈ ring C ins (t + 1) := by
  have hS : ∀ t, (ins t).length ≤ 800 := fun t => by
    rw [hcount]
    exact tick_segments_le_half seg w hseg (lines t) 1600 (hbytes t)
  exact task_line_retained C 800 D ins hS hCap hd hx ht htD

theorem capacity_D60 : 800 * (60 + 1) = 48800 := by decide
theorem capacity_D120 : 800 * (120 + 1) = 96800 := by decide

end Deadline

#print axioms words_le
#print axioms length_le_bytes
#print axioms line_segments_double
#print axioms whole_le_half
#print axioms split_le_half
#print axioms whole_le_half_of_bytes
#print axioms char_split_double
#print axioms char_whole_double
#print axioms char_whole_needs_tag
#print axioms tick_segments_le_half
#print axioms tick_segments_le_800
#print axioms ring_eq_lastK
#print axioms fifo_retention
#print axioms fifo_retention_floor
#print axioms fifo_retention_horizon
#print axioms deadline_within
#print axioms task_line_retained
#print axioms task_line_retained_membrane

end IndexCapacity
