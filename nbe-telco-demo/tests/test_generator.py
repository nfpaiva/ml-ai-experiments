import numpy as np
import pandas as pd
import pytest

from nbe_demo.generator import (
    ACTION_MESSAGES,
    ACTIONS,
    OUTCOMES,
    example_customers,
    expected_euros,
    outcome_probs,
    simulate_contact,
)

CUSTOMERS = example_customers()


def test_every_action_has_a_message():
    assert set(ACTION_MESSAGES) == set(ACTIONS.index)


@pytest.mark.parametrize("name", CUSTOMERS.index)
@pytest.mark.parametrize("action", ACTIONS.index)
def test_probabilities_are_valid(name, action):
    p = outcome_probs(CUSTOMERS.loc[name], action)
    assert (p >= 0).all()
    assert p.sum() == pytest.approx(1.0)


def test_simulator_respects_probabilities():
    rng = np.random.default_rng(0)
    ana = CUSTOMERS.loc["Ana"]
    n = 20_000
    draws = pd.Series([simulate_contact(ana, "call_speed_up", rng) for _ in range(n)])
    observed = draws.value_counts(normalize=True).reindex(OUTCOMES, fill_value=0)
    expected = outcome_probs(ana, "call_speed_up")
    # 4 standard errors of a proportion, at most ~0.014 here
    tol = 4 * np.sqrt(expected * (1 - expected) / n) + 1e-9
    assert ((observed - expected).abs() <= tol).all()


def test_best_immediate_action_depends_on_customer():
    best = {
        name: max(ACTIONS.index, key=lambda a: expected_euros(c, a))
        for name, c in CUSTOMERS.iterrows()
    }
    assert best["Ana"] == "call_speed_up"
    assert best["Carla"] == "call_discount_30"
