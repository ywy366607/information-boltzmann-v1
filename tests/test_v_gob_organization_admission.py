from scripts.witness.v_gob.confluence import compile_cycle
from scripts.witness.v_gob.receipt_menu import MENU
from scripts.witness.v_gob.requirements import Stock


def test_credit_organization_distinguishes_domain_from_funds():
    route = compile_cycle()[1]
    assert route.admit(2, Stock(3, 99999)) == ('outside', None)
    assert route.admit(1, Stock(3, 4798)) == ('unfunded', None)
    state, plan = route.admit(1, Stock(3, 4799))
    assert state == 'ready' and plan.steps[0].name == 'reuse'


def test_action_menu_never_spends_another_organizations_entry():
    assert MENU[3].admit(2, Stock(0, 4000)) == ('outside', None)
    assert MENU[3].admit(3, Stock(0, 3999)) == ('unfunded', None)
    state, plan = MENU[2].admit(2, Stock(0, 3000))
    assert state == 'ready' and plan.run(Stock(0, 3000), {})[0][1] == 2
