import Std

namespace MengLi.SettledCheckpoint

/-- With the same inert extension, the winning implementation can change.
    The household still needs the original unshared four-mask guard. -/
theorem shared_extension (single shared extra : Nat) :
    let fresh := min (3 * single) shared
    let prior := min (3 * (single + extra)) (shared + extra)
    fresh + extra ≤ prior ∧ prior ≤ fresh + 3 * extra ∧ prior ≤ 6 * (single + extra) := by
  dsimp
  omega

/-- A single future read cannot repay active recovery plus publication.
    Other settled effects can reverse the ordering under the same quote. -/
theorem paid_reversal (work archive quote others : Nat)
    (h : archive + quote < others) :
    2 * work ≤ 2 * work + archive + quote ∧
    2 * work + archive + quote < 2 * work + others := by
  omega

/-- body:53: different admission menus invalidate the common-effects premise. -/
example : 6 * (32 * 17) ≤ 4096 ∧ 4096 < 6 * (52 * 17) ∧ 1499 > 884 := by decide

end MengLi.SettledCheckpoint
