import numpy as np
import pytest

from nbe_demo import dp, generator as g, history, policies as P


def test_vectorised_probabilities_match_readable_version():
    cu = g.make_customers(25, seed=5)
    for state in [dict(t=0, contacts=0, anchored=False), dict(t=2, contacts=2, anchored=True)]:
        arr = g.outcome_probs_array(cu, **state)
        for i in range(len(cu)):
            for a, action in enumerate(g.ACTIONS.index):
                for c, cls in enumerate(g.CLASSES):
                    expected = g.outcome_probs(cu.iloc[i], action, cls, **state).values
                    assert arr[i, a, c] == pytest.approx(expected)
    prior = np.stack([g.class_prior(c).values for _, c in cu.iterrows()])
    assert g.class_prior_array(cu) == pytest.approx(prior)


def test_vectorised_dp_matches_readable_dp():
    ex = g.example_customers()
    _, Q = dp.evaluate_population(ex)
    for i, (_, c) in enumerate(ex.iterrows()):
        assert Q[i] == pytest.approx(dp.action_values(c)["sequence"].values)


def test_optimal_is_at_least_as_good_as_any_policy():
    pop = g.make_customers(300, seed=2)
    v_opt, _ = dp.evaluate_population(pop)
    for policy in [P.rules_policy(), P.rules_policy(0.0), P.greedy_policy, P.never_policy]:
        v, _ = dp.evaluate_population(pop, policy)
        assert (v <= v_opt + 1e-9).all()


@pytest.mark.parametrize("pop_seed, sim_seed", [(11, 3), (7, 7)])   # equal seeds must not correlate the two
def test_logged_returns_match_dp_value_of_the_logging_policy(pop_seed, sim_seed):
    pop = g.make_customers(6000, seed=pop_seed)
    policy = P.rules_policy()
    _, truth = history.simulate_journeys(pop, policy, seed=sim_seed)
    v, _ = dp.evaluate_population(pop, policy)
    ret = truth["discounted_return"]
    assert abs(ret.mean() - v.mean()) < 4 * ret.std() / np.sqrt(len(ret))


def test_propensities_are_recorded_correctly():
    pop = g.make_customers(2000, seed=1)
    log, _ = history.simulate_journeys(pop, P.rules_policy(0.2), seed=0)
    eps, n_actions = 0.2, len(g.ACTIONS)
    assert set(np.round(log["propensity"], 6)) == {round(1 - eps + eps / n_actions, 6), round(eps / n_actions, 6)}
    assert log.groupby("customer_id")["t"].apply(lambda t: list(t) == list(range(len(t)))).all()
    # a journey stops at the first terminal outcome
    assert (log.groupby("customer_id")["done"].apply(lambda d: d.iloc[:-1].sum()) == 0).all()


def test_bandit_posterior_shrinks_and_learns_the_best_frequent_action():
    from nbe_demo import bandit as B
    customers = g.make_customers(1500, seed=77)
    run = B.run_online(customers, "thompson", seed=0, snapshots=(0,))
    x = B.contexts(g.example_customers().loc[["Ana"]])[0]
    _, sd_start = run.attrs["snapshots"][0].predict(x)
    mean_end, sd_end = run.attrs["model"].predict(x)
    a = B.ACTION_NAMES.index("call_speed_up")
    assert sd_end[a] < sd_start[a] / 3
    assert mean_end.argmax() == a     # Ana's true best immediate action
