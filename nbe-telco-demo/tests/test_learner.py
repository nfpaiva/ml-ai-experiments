"""The shared learners: same code for both journeys, and a learned policy only picks allowed treatments."""
import numpy as np
import pandas as pd
import pytest

from nbe_demo import fault as f, learner, pursuit as p


@pytest.mark.parametrize("J, audience", [(f, f.make_at_risk_customers), (p, p.make_audience)])
def test_learned_policy_is_allowed_and_cache_follows_the_group(J, audience):
    train = audience(300, seed=1)
    log = J.simulate_journeys(train, J.experiment_policy, seed=2)
    policy = J.q_policy(J.fit_value_model(log, train, "immediate"))
    test = audience(40, seed=3)
    seen = []

    def spy(node, ctx, w):
        a = policy(node, ctx, w)
        assert set(np.unique(a)) <= set(J.allowed(node))
        seen.append(ctx)
        return a

    value = J.solve(test, spy, chunk=20)[0]
    assert value.shape == (40,) and np.isfinite(value).all()
    assert len({id(c) for c in seen}) == 2                      # two groups of 20 customers
    np.testing.assert_array_equal(value, J.solve(test, policy, chunk=40)[0])   # grouping does not change the answer


def test_return_to_go_matches_a_hand_sum():
    gamma = 0.9
    log = pd.DataFrame(dict(customer_id=[7, 7, 7, 8], t=[0, 1, 2, 0], action=["a", "b", "a", "b"],
                            euros=[1.0, 2.0, 3.0, 5.0], end_euros=[0.0, 0.0, 10.0, 4.0]))
    customers = pd.DataFrame(dict(x=[0.0, 1.0]), index=[7, 8])
    captured = {}

    class Fake:
        def fit(self, X, y):
            captured["y"] = y
            return self

    design = lambda cust, nodes, action: np.column_stack([cust["x"].to_numpy(), action])
    old, learner._model = learner._model, lambda seed: Fake()
    try:
        learner.fit_value_model(log, customers, design=design, idx={"a": 0, "b": 1}, gamma=gamma)
    finally:
        learner._model = old
    last = 3.0 + gamma * 10.0
    np.testing.assert_allclose(captured["y"], [1.0 + gamma * (2.0 + gamma * last), 2.0 + gamma * last, last, 5.0 + gamma * 4.0])
