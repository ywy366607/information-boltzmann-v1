import CGBAxioms.GenerativeCausalDomain.V9_EvidenceEdit

/-! A finite contrastive question can break an observational tie if its
world-conditioned forecasts differ. This is conditional on a supplied
probe menu and calibrated forecasts, not unrestricted experiment design. -/
namespace CGB.GenerativeCausalDomain.V9.ActiveProbe

def chooseProbe {Q R : Type} [DecidableEq R]
    (forecast : Q → Bool → R) (menu : List Q) : Option Q :=
  menu.find? (fun q => decide (forecast q false ≠ forecast q true))

theorem no_separator_iff {Q R : Type} [DecidableEq R]
    (forecast : Q → Bool → R) (menu : List Q) :
    chooseProbe forecast menu = none ↔ ∀ q ∈ menu, forecast q false = forecast q true := by
  unfold chooseProbe
  rw [List.find?_eq_none]
  simp

theorem chosen_separates {Q R : Type} [DecidableEq R]
    (forecast : Q → Bool → R) (menu : List Q) (q : Q)
    (h : chooseProbe forecast menu = some q) :
    q ∈ menu ∧ forecast q false ≠ forecast q true := by
  refine ⟨List.mem_of_find?_eq_some h, ?_⟩
  have h' := List.find?_some h
  exact of_decide_eq_true h'

/-- On an inconsistent or noninformative answer, do not guess. -/
def resolveAnswer {Q R A : Type} [DecidableEq R]
    (forecast : Q → Bool → R) (act : Bool → A) (q : Q) (answer : R) : Option A :=
  if forecast q false = forecast q true then none
  else if answer = forecast q false then some (act false)
  else if answer = forecast q true then some (act true)
  else none

theorem execute_chosen_probe {Q R A : Type} [DecidableEq R]
    (forecast : Q → Bool → R) (act : Bool → A) (menu : List Q)
    (q : Q) (h : chooseProbe forecast menu = some q) (world : Bool) :
    resolveAnswer forecast act q (forecast q world) = some (act world) := by
  have hs := (chosen_separates forecast menu q h).2
  cases world <;> simp [resolveAnswer, hs, Ne.symm hs]

def toyForecast (probe : Bool) (world : Bool) : Nat :=
  if probe then if world then 7 else 3 else 0

theorem active_repair_recovers_both (world : Bool) :
    chooseProbe toyForecast [false,true] = some true ∧
    resolveAnswer toyForecast EvidenceEdit.ideal true (toyForecast true world) =
      some (EvidenceEdit.ideal world) := by
  exact ⟨by decide,execute_chosen_probe toyForecast EvidenceEdit.ideal [false,true] true (by decide) world⟩

end CGB.GenerativeCausalDomain.V9.ActiveProbe
