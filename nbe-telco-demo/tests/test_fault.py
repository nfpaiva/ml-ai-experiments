"""Case 2, unresolved fault journey: the model is consistent with itself."""
import numpy as np
import pandas as pd
import pytest

from nbe_demo import fault as f


@pytest.fixture(scope="module")
def callers():
    return f.make_customers(300, seed=4)


def test_beliefs_are_probabilities(callers):
    p = callers[["p_promoter", "p_passive", "p_detractor"]].to_numpy()
    assert np.allclose(p.sum(1), 1, atol=1e-3)
    assert ((callers["p_major"] >= 0) & (callers["p_major"] <= 1)).all()


def test_transcript_belief_is_calibrated():
    """Among callers DemoTel believes are detractors with p, about p are detractors."""
    df = f.make_customers(20000, seed=5)
    hi = df["p_detractor"] > 0.7
    share = (df.loc[hi, "hidden_class"] == "detractor").mean()
    assert abs(share - df.loc[hi, "p_detractor"].mean()) < 0.03


def test_branches_keep_the_mass(callers):
    ctx = f.Context(callers)
    for node in [f.Node(), f.Node(t=2, open=False, remote_tried=True, severity="minor")]:
        for a in f.allowed(node):
            outs = f.branches(node, a, ctx.start, ctx)
            total = sum(o[1].sum((1, 2)) for o in outs)   # e.g. survey: every answer + no answer
            assert np.allclose(total, ctx.start.sum((1, 2)))


def test_allowed_array_matches_allowed():
    nodes = [f.Node(), f.Node(t=1, remote_tried=True, severity="major"),
             f.Node(t=3, open=False, surveyed=True, answer="promoter", checked=True, offers=2)]
    table = pd.DataFrame([n.__dict__ for n in nodes])
    m = f.allowed_array(table)
    for row, n in zip(m, nodes):
        assert set(np.flatnonzero(row)) == set(f.allowed(n))


def test_optimal_beats_every_policy(callers):
    V, _ = f.solve(callers, horizon=3)
    for pol in [f.today_policy, f.expert_policy, f.clv_policy, f.never_policy]:
        v, _ = f.solve(callers, pol, horizon=3)
        assert (V >= v - 1e-9).all()


def test_simulator_matches_dp():
    cust = f.make_customers(3000, seed=6)
    log = f.simulate_journeys(cust, f.expert_policy, seed=1)
    ret = log.groupby("customer_id")["discounted"].sum()
    dp = f.solve(cust, f.expert_policy)[0].mean()
    assert abs(ret.mean() - dp) < 3 * ret.std() / np.sqrt(len(ret))


def test_propensities_are_logged():
    cust = f.make_customers(200, seed=7)
    log = f.simulate_journeys(cust, f.experiment_policy, seed=2, epsilon=0.3)
    first = log[log["t"] == 0]
    tech = first.loc[first["action"] == "technician", "propensity"]
    assert np.allclose(tech, 0.7 * f.TECH_SHARE + 0.3 / 6)   # 6 treatments allowed in week 0
    assert (log["propensity"] > 0).all()
