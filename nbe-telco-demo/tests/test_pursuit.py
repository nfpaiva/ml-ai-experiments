"""Case 2, gentle pursuit journey: the model is consistent with itself."""
import numpy as np
import pandas as pd
import pytest

from nbe_demo import pursuit as p


@pytest.fixture(scope="module")
def customers():
    return p.make_audience(200, seed=4)


def test_beliefs_are_probabilities(customers):
    r = customers[["p_reads_app", "p_reads_email", "p_reads_none"]].to_numpy()
    assert np.allclose(r.sum(1), 1, atol=1e-3)
    assert customers["p_interest_high"].between(0, 1).all()


def test_channel_belief_is_calibrated():
    df = p.make_customers(20000, seed=5)
    hi = df["p_reads_app"] > 0.7
    share = (df.loc[hi, "hidden_reads"] == "app").mean()
    assert abs(share - df.loc[hi, "p_reads_app"].mean()) < 0.03


def test_branches_keep_the_mass(customers):
    ctx = p.Context(customers)
    for node in [p.Node(), p.Node(t=2, perm_email=False, commercial=2, warm=1, seen_app=True, silent=1)]:
        for a in p.allowed(node):
            total = sum(o[1].sum((1, 2)) for o in p.branches(node, a, ctx.start, ctx))
            assert np.allclose(total, ctx.start.sum((1, 2)))


def test_allowed_array_matches_allowed():
    nodes = [p.Node(), p.Node(t=1, perm_app=False, commercial=3, called=True),
             p.Node(t=3, perm_email=False, commercial=1, warm=2, seen_app=True)]
    m = p.allowed_array(pd.DataFrame([n.__dict__ for n in nodes]))
    for row, n in zip(m, nodes):
        assert set(np.flatnonzero(row)) == set(p.allowed(n))


def test_optimal_beats_every_policy(customers):
    V, _ = p.solve(customers, horizon=3)
    for pol in [p.today_policy, p.expert_policy, p.clv_policy, p.greedy_policy, p.never_policy]:
        v, _ = p.solve(customers, pol, horizon=3)
        assert (V >= v - 1e-9).all()


def test_simulator_matches_dp():
    cust = p.make_audience(3000, seed=6)
    for pol in [p.expert_policy, p.today_policy]:
        ret = p.simulate_journeys(cust, pol, seed=1).groupby("customer_id")["discounted"].sum()
        dp = p.solve(cust, pol)[0].mean()
        assert abs(ret.mean() - dp) < 3 * ret.std() / np.sqrt(len(ret))


def test_probability_policy_is_the_mixture(customers):
    """The DP value of a randomised policy at horizon 1 is the mixture of the one-action values."""
    v, _ = p.solve(customers, p.experiment_policy, horizon=1)
    _, q = p.solve(customers, horizon=1)
    probs = p.experiment_policy(p.Node(), p.Context(customers), None)
    assert np.allclose(v, (probs * np.where(np.isfinite(q), q, 0)).sum(1))
