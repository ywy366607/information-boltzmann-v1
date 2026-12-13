from scripts.witness.v_gob.production import choose
from scripts.witness.v_gob.receipt_path import CONTINUE, ENTRY, FEE, MATCH, UNIT, Stock, observe


def test_followup_requires_a_matching_receipt_and_its_own_cash():
    cash = FEE+UNIT
    assert ENTRY.holds(Stock(0,cash))
    assert not ENTRY.holds(Stock(0,cash-1))
    assert choose(CONTINUE,Stock(0,cash)) is None
    assert choose(CONTINUE,Stock(MATCH,cash-1)) is None
    assert choose(CONTINUE,Stock(MATCH,cash)) is not None
    assert observe(51,True) == 51
