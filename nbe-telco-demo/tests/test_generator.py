import numpy as np
import pandas as pd
import pytest

from nbe_demo.generator import (
    ACTION_MESSAGES,
    ACTIONS,
    CLASSES,
    OUTCOMES,
    class_prior,
    example_customers,
    expected_euros,
    make_customers,
    outcome_probs,
    outcome_probs_seen,
    sample_class,
    simulate_contact,
)

CUSTOMERS = example_customers()


def test_every_action_has_a_message():
    assert set(ACTION_MESSAGES) == set(ACTIONS.index)


@pytest.mark.parametrize("name", CUSTOMERS.index)
def test_class_prior_is_a_distribution(name):
    p = class_prior(CUSTOMERS.loc[name])
    assert list(p.index) == CLASSES
    assert (p > 0).all() and p.sum() == pytest.approx(1.0)


@pytest.mark.parametrize("state", [dict(), dict(t=2, contacts=2, anchored=True)])
@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("action", ACTIONS.index)
def test_probabilities_are_valid(action, cls, state):
    for _, c in make_customers(20, seed=3).iterrows():
        p = outcome_probs(c, action, cls, **state)
        assert (p >= 0).all()
        assert p.sum() == pytest.approx(1.0)


def test_simulator_respects_probabilities():
    """Draw the hidden class, then the outcome; frequencies must match the class-averaged probabilities."""
    rng = np.random.default_rng(0)
    ana = CUSTOMERS.loc["Ana"]
    n = 20_000
    draws = pd.Series([simulate_contact(ana, "call_speed_up", sample_class(ana, rng), rng) for _ in range(n)])
    observed = draws.value_counts(normalize=True).reindex(OUTCOMES, fill_value=0)
    expected = outcome_probs_seen(ana, "call_speed_up")
    tol = 4 * np.sqrt(expected * (1 - expected) / n) + 1e-9   # 4 standard errors
    assert ((observed - expected).abs() <= tol).all()


def test_best_immediate_action_depends_on_hidden_class():
    ana = CUSTOMERS.loc["Ana"]
    best = {cls: max(ACTIONS.index, key=lambda a: expected_euros(ana, a, cls)) for cls in CLASSES}
    assert best["promoter"] == "call_speed_up"
    assert best["detractor"] == "call_discount_30"


def test_survey_has_no_immediate_value():
    for _, c in CUSTOMERS.iterrows():
        for cls in CLASSES:
            assert expected_euros(c, "app_survey", cls) == pytest.approx(-ACTIONS.loc["app_survey", "contact_cost"])
