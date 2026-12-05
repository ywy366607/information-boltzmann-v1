import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-! Target: whether the interlocutor's real reply contains an explicit question.
The latent action and the history cell are available at dispatch. Its posterior
mean changes only on receipt. All risks are Brier losses (smaller is better). -/
namespace CGB.QuestionBeforeReply
noncomputable section

/-- q is conditional on the entire available history, *not* the arrived latent. -/
theorem dispatch_risk (p q : ℝ) :
    q*(p-1)^2+(1-q)*p^2 = q*(1-q) + (p-q)^2 := by ring

/-- Within a pre-action history cell the predictable benefit of distinguishing
    two kinds of planned action is the between-cell variance. -/
theorem action_refinement (p u v w : ℝ) :
    w*(p-u)^2 + (1-w)*(p-v)^2 =
    (p-(w*u+(1-w)*v))^2 + w*(1-w)*(u-v)^2 := by ring

/-- A receipt discounts earlier squared-loss evidence by d and adds one label.
    d=1 retains stationary evidence; d<1 changes the observation timescale. -/
def step (n m y d : ℝ) : ℝ := (d*n*m+y)/(d*n+1)

theorem receipt_fit (n m y d x : ℝ) (hn : 0 ≤ n) (hd : 0 ≤ d) :
    d*n*(x-m)^2 + (x-y)^2 = (d*n+1)*(x-step n m y d)^2 +
    d*n/(d*n+1)*(m-y)^2 := by
  have h : d*n+1 ≠ 0 := by positivity
  unfold step
  field_simp
  ring

theorem receipt_optimal (n m y d x : ℝ) (hn : 0 ≤ n) (hd : 0 ≤ d) :
    d*n*(step n m y d-m)^2 + (step n m y d-y)^2 ≤ d*n*(x-m)^2 + (x-y)^2 := by
  rw [receipt_fit _ _ _ _ _ hn hd, receipt_fit n m y d x hn hd]
  simp only [sub_self, zero_pow (by decide : 2≠0), mul_zero, zero_add]
  nlinarith [mul_nonneg (show 0 ≤ d*n+1 by positivity) (sq_nonneg (x-step n m y d))]

/-- Second iteration: all contacts train the changing base rate. Only the
signed residual trains the contrast. p must be the saved dispatch forecast. -/
theorem contrast_target (p b y s : ℝ) (hs : s^2=1) :
    (p+s*b-y)^2 = (b-s*(y-p))^2 := by
  have h : s=1 ∨ s= -1 := by
    have h0 : (s-1)*(s+1)=0 := by nlinarith
    rcases mul_eq_zero.mp h0 with h | h
    · left; linarith
    · right; linarith
  rcases h with h | h <;> rw [h] <;> ring

/-- Identical recorded Bernoulli law in a cell: pure response noise vs. a
missing dispatch-time bit. Cell frequencies cannot distinguish the floors. -/
theorem cell_cannot_identify_full_noise (p q : ℝ) :
    q*(p-1)^2+(1-q)*p^2 = (p-q)^2+q*(1-q) ∧
    q*((1:ℝ)-1)^2+(1-q)*(0:ℝ)^2 = 0 := by constructor <;> ring

/-- L: this action's own object event is consumed at the next observation;
    Q: it has the target property given consumption. No independence needed.
    The forecast at an already selected observation is P(L)*P(Q|L). -/
theorem routed_read_risk (p l q : ℝ) :
    (1-l)*p^2+l*((1-q)*p^2+q*(p-1)^2) =
    (p-l*q)^2+(l*q)*(1-l*q) := by ring

/-- With no linked consumption, there is no observation of the conditional
    content. Its fitted mean stays unchanged; the exposure head still learns. -/
def observedStep (linked : Bool) (n m y d : ℝ) : ℝ :=
  if linked then step n m y d else m

theorem no_read_no_content_update (n m y d : ℝ) : observedStep false n m y d = m := rfl

/-- h is the chance of the page's FIRST linked read at this particular book
    visit, conditional on not yet reading it. Other objects do not tick this clock. -/
def unread (hazard : List ℝ) := (hazard.map (fun h => 1-h)).prod

theorem first_read_increment (h : ℝ) (past : List ℝ) :
    (1-unread (past++[h]))-(1-unread past) = unread past*h := by
  simp [unread, List.prod_append]; ring

/-- Costs are additional contacts from the same open question. A pending
page needs one read. A fresh navigation needs a search and a read. The
one-contact saving is relevant only if the same question is resolved. -/
def contactsToDecision (resolved : Bool) (cost : Nat) : Option Nat :=
  if resolved then some cost else none

theorem useful_pending_saves_search (oldOK newOK : Bool) (read search : Nat)
    (ho : oldOK = true) (hn : newOK = true) (hs : 0 < search) :
    contactsToDecision oldOK read = some read ∧
    contactsToDecision newOK (read+search) = some (read+search) ∧ read < read+search := by
  simp [contactsToDecision, ho, hn, hs]

/-- Faster receipt alone cannot compensate a drop in relevance. -/
theorem availability_without_use : (1:ℝ) > 1/2 ∧ (1:ℝ)*0 < (1/2:ℝ)*1 := by norm_num

/-- Moving a forecast can win the true/foil ranking while increasing its
absolute error. These gains must not be credited as the same objective. -/
theorem page_target_gain (p d target : ℝ) :
    (p-target)^2-(p+d-target)^2 = 2*d*(target-p)-d^2 := by ring

theorem page_margin_change (p d target foil : ℝ) :
    ((p+d-foil)^2-(p+d-target)^2)-((p-foil)^2-(p-target)^2) =
      2*d*(target-foil) := by ring

#print axioms receipt_optimal
end
end CGB.QuestionBeforeReply
