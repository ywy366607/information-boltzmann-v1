import CGBAxioms.GenerativeCausalDomain.V10_OpenRegistry

/-! Evidence supplies observations and outcomes, not a list of separating
pairs or programs. The compiler extracts contrasts, invents a type, and
emits a program with explicit zero weight outside known observations. -/
namespace CGB.GenerativeCausalDomain.V10
open V8Change

structure Row (Γ : List Ty) where
  world : Env Γ
  label : Int

def contrast (x y : Row Γ) : Contrast Γ := ⟨x.world,y.world,x.label,y.label⟩
def contrasts (rows : List (Row Γ)) : List (Contrast Γ) :=
  rows.flatMap (fun x => rows.map (contrast x))

def featuresAsTerms (a : Ty) (fs : List (Feature Γ)) : List (Unary (Layout a fs) .int) :=
  match fs with
  | [] => []
  | f :: fs =>
    inline f.probe (.snd (.var .here)) ::
      (featuresAsTerms a fs).map (fun p => inline p (.fst (.var .here)))

theorem run_featuresAsTerms (a : Ty) (fs : List (Feature Γ)) (v : Val (Layout a fs)) :
    (featuresAsTerms a fs).map (fun p => run p v) = fingerprints fs v := by
  induction fs with
  | nil => rfl
  | cons f fs ih =>
    simp only [featuresAsTerms,List.map_cons,List.map_map,Function.comp_def]
    change run (inline f.probe (.snd (.var .here))) v :: _ =
      observe f.probe v.2 :: fingerprints fs v.1
    have H (p : Unary (Layout a fs) .int) :
        run (inline p (.fst (.var .here))) v = run p v.1 := by
      exact eval_call _ _ _
    have J : run (inline f.probe (.snd (.var .here))) v = observe f.probe v.2 :=
      eval_call _ _ _
    rw [J]
    congr 1
    calc
      _ = (featuresAsTerms a fs).map (fun z => run z v.1) := by
        apply List.map_congr_left
        intro z _
        exact H z
      _ = _ := ih v.1

def observers (p : Unary a .int) (fs : List (Feature Γ)) : List (Unary (Layout a fs) .int) :=
  inline p (legacyPort a fs) :: featuresAsTerms a fs

def key (ps : List (Unary a .int)) (v : Val a) := ps.map (fun p => run p v)

theorem key_on_pack (base : Term Γ a) (p : Unary a .int) (fs : List (Feature Γ)) (ρ : Env Γ) :
    key (observers p fs) (eval (pack base fs) ρ) =
      observe p (eval base ρ) :: fingerprints fs (eval (pack base fs) ρ) := by
  unfold key observers
  rw [List.map_cons,run_featuresAsTerms a fs (eval (pack base fs) ρ)]
  congr 1
  change eval (inline p (legacyPort a fs)) _ = _
  rw [eval_call]
  change run p (run (legacyPort a fs) (eval (pack base fs) ρ)) = _
  rw [run_legacyPort]
  rfl

theorem invented_key_determines_labels {base : Term Γ a} {p : Unary a .int}
    {rows : List (Row Γ)} {catalogue fs : List (Feature Γ)}
    (h : invent base p (contrasts rows) catalogue = some fs)
    (x y : Row Γ) (hx : x ∈ rows) (hy : y ∈ rows)
    (eq : key (observers p fs) (eval (pack base fs) x.world) =
      key (observers p fs) (eval (pack base fs) y.world)) :
    x.label = y.label := by
  rw [key_on_pack,key_on_pack] at eq
  have obs := List.cons.inj eq
  by_contra hdiff
  let e := contrast x y
  have hin : e ∈ contrasts rows := List.mem_flatMap.mpr ⟨x,hx,List.mem_map.mpr ⟨y,hy,rfl⟩⟩
  have hm : mandatory base p e = true := by simp [mandatory,e,contrast,obs.1,hdiff]
  have cov := (invent_minimum h).2.1
  have H := List.all_eq_true.mp (show (contrasts rows).all _ = true from cov) e hin
  have hs : separates fs e = true := by simpa only [hm,Bool.not_true,Bool.false_or] using H
  exact separates_fingerprint (base := base) (e := e) hs obs.2

/-- A guard over any arity. A differing field takes the fallback. -/
def matchKey (ps : List (Unary a .int)) (ks : List Int)
    (yes no : Unary a b) : Unary a b :=
  match ps, ks with
  | [], [] => yes
  | p :: ps, k :: ks => .ifZero (.add p (.lit (-k))) (matchKey ps ks yes no) no
  | _, _ => no

theorem run_matchKey (ps : List (Unary a .int)) (ks : List Int)
    (yes no : Unary a b) (x : Val a) :
    run (matchKey ps ks yes no) x =
      if key ps x = ks then run yes x else run no x := by
  induction ps generalizing ks with
  | nil => cases ks <;> simp [matchKey,key]
  | cons p ps ih =>
    cases ks with
    | nil => simp [matchKey,key]
    | cons k ks =>
      change (if run p x + -k = 0 then run (matchKey ps ks yes no) x else run no x) = _
      rw [ih]
      have eq : run p x + -k = 0 ↔ run p x = k := by
        change run p x - k = 0 ↔ _
        exact sub_eq_zero
      by_cases h : run p x = k
      · rw [if_pos (eq.mpr h)]
        by_cases hk : (ps.map (fun p => run p x)) = ks <;> simp [key,h,hk]
      · rw [if_neg (fun z => h (eq.mp z))]
        simp [key,h]

abbrev Table := List (List Int × Int)

/-- Unknown keys produce weight zero. No invented default counts as evidence. -/
def compile (ps : List (Unary a .int)) : Table → Unary a (.weighted .int)
  | [] => .score 0 (.pure (.lit 0))
  | (ks,k) :: cases => matchKey ps ks (.pure (.lit k)) (compile ps cases)

def lookup (cases : Table) (k : List Int) : Option Int :=
  match cases with
  | [] => none
  | (ks,y) :: cs => if k = ks then some y else lookup cs k

def encodeResult : Option Int → Int × Nat
  | none => (0,0)
  | some k => (k,1)

theorem run_compile (ps : List (Unary a .int)) (cases : Table) (x : Val a) (s : Seed) :
    run (compile ps cases) x s = encodeResult (lookup cases (key ps x)) := by
  induction cases with
  | nil => rfl
  | cons p cases ih =>
    rcases p with ⟨ks,k⟩
    change run (matchKey ps ks (.pure (.lit k)) (compile ps cases)) x s = _
    rw [run_matchKey]
    by_cases h : key ps x = ks
    · simp [h,lookup,encodeResult,run,eval]
    · simpa only [h,ite_false,lookup] using ih

theorem lookup_consistent (cases : Table) (key : List Int) (label : Int)
    (mem : (key,label) ∈ cases)
    (unique : ∀ label', (key,label') ∈ cases → label' = label) :
    lookup cases key = some label := by
  induction cases with
  | nil => simp at mem
  | cons p cs ih =>
    rcases p with ⟨k,l⟩
    by_cases h : key = k
    · subst k
      simp [lookup,unique l List.mem_cons_self]
    · have ht : (key,label) ∈ cs := by
        rcases List.mem_cons.mp mem with eq | v
        · exact (h (congrArg Prod.fst eq)).elim
        · exact v
      simp only [lookup,h,ite_false]
      exact ih ht (fun l hl => unique l (List.mem_cons_of_mem _ hl))

def trainingTable (base : Term Γ a) (p : Unary a .int) (fs : List (Feature Γ))
    (rows : List (Row Γ)) : Table :=
  rows.map (fun r => (key (observers p fs) (eval (pack base fs) r.world),r.label))

def induce (base : Term Γ a) (p : Unary a .int) (fs : List (Feature Γ))
    (rows : List (Row Γ)) : Unary (Layout a fs) (.weighted .int) :=
  compile (observers p fs) (trainingTable base p fs rows)

theorem induced_fits {base : Term Γ a} {p : Unary a .int} {rows : List (Row Γ)}
    {catalogue fs : List (Feature Γ)}
    (h : invent base p (contrasts rows) catalogue = some fs)
    (r : Row Γ) (hr : r ∈ rows) (s : Seed) :
    run (induce base p fs rows) (eval (pack base fs) r.world) s = (r.label,1) := by
  unfold induce
  rw [run_compile]
  let k := key (observers p fs) (eval (pack base fs) r.world)
  have hm : (k,r.label) ∈ trainingTable base p fs rows := List.mem_map.mpr ⟨r,hr,rfl⟩
  have hu (y : Int) (hy : (k,y) ∈ trainingTable base p fs rows) : y = r.label := by
    rcases List.mem_map.mp hy with ⟨q,hq,eq⟩
    exact (congrArg Prod.snd eq).symm.trans
      (invented_key_determines_labels h q r hq hr (congrArg Prod.fst eq))
  rw [lookup_consistent _ k _ hm hu]
  rfl

end CGB.GenerativeCausalDomain.V10
