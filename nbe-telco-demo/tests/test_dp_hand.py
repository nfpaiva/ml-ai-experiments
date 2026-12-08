"""Dynamic programming checked against values written out by hand, on small cases."""
import pytest

from nbe_demo import dp, generator as g

ANA = g.example_customers().loc["Ana"]


def test_one_decision_matches_the_formula_by_hand():
    """One decision left: Q(no_contact) = sum over classes of P(class) x
       [P(renew) x 243 + 0.95 x P(no answer) x end value of that class]   (churn is worth 0)."""
    V, Q = dp.solver(ANA, horizon=1)
    prior = g.class_prior(ANA)
    fee_value = 12 * 45.0 * 0.45                                          # 243 euros
    expected = 0.0
    for k, cls in enumerate(g.CLASSES):
        self_renew = g.SELF_RENEW[k]
        churn = g.p_churn(ANA, cls)
        stay_value = g.END_STAY[k] * fee_value                            # end value of that class
        expected += prior[cls] * (self_renew * fee_value + 0.95 * (1 - self_renew - churn) * stay_value)
    assert Q(dp.start_state(ANA))["no_contact"] == pytest.approx(expected)


def test_survey_with_known_answer_by_hand():
    """If the class is already known, the survey with one decision left only costs 0.10 and keeps the end value."""
    state = dp.State(belief=(1.0, 0.0, 0.0))                              # Ana known to be a promoter
    V, Q = dp.solver(ANA, horizon=1)
    churn = g.p_churn(ANA, "promoter")
    resp = g.p_respond(ANA, "app_survey", "promoter")
    stay_value = g.END_STAY[0] * 12 * 45.0 * 0.45
    expected = -0.1 + 0.95 * (resp + (1 - resp) * (1 - churn)) * stay_value
    assert Q(state)["app_survey"] == pytest.approx(expected)

