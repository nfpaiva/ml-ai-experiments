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
    for policy in [P.logging_policy(), P.rules_policy(0.0), P.greedy_policy, P.never_policy]:
        v, _ = dp.evaluate_population(pop, policy)
        assert (v <= v_opt + 1e-9).all()


@pytest.mark.parametrize("pop_seed, sim_seed", [(11, 3), (7, 7)])   # equal seeds must not correlate the two
def test_logged_returns_match_dp_value_of_the_logging_policy(pop_seed, sim_seed):
    pop = g.make_customers(6000, seed=pop_seed)
    policy = P.logging_policy()
    _, truth = history.simulate_journeys(pop, policy, seed=sim_seed)
    v, _ = dp.evaluate_population(pop, policy)
    ret = truth["discounted_return"]
    assert abs(ret.mean() - v.mean()) < 4 * ret.std() / np.sqrt(len(ret))


def test_propensities_are_recorded_correctly():
    pop = g.make_customers(2000, seed=1)
    log, _ = history.simulate_journeys(pop, P.logging_policy(0.2, 0.2), seed=0)
    eps, s, n_actions = 0.2, 0.2, len(g.ACTIONS)
    rule, other = 1 - eps + eps / n_actions, eps / n_actions
    first = {round((1 - s) * rule, 6), round((1 - s) * other, 6), round(s + (1 - s) * other, 6)}
    assert set(np.round(log.loc[log.t == 0, "propensity"], 6)) == first
    assert set(np.round(log.loc[log.t > 0, "propensity"], 6)) == {round(rule, 6), round(other, 6)}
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


def test_fitted_q_recovers_action_order_in_a_tabular_case():
    """One customer type, many journeys: FQI's first-action values should rank the actions like the true values."""
    from nbe_demo import features as F, fitted_q as FQ
    diogo = g.example_customers().loc[["Diogo"]]
    pop = diogo.loc[diogo.index.repeat(6000)].reset_index(drop=True)
    pop.index.name = "customer_id"
    log, _ = history.simulate_journeys(pop, P.rules_policy(1.0), seed=0)        # uniform random actions
    models, _ = FQ.fit(log, rounds=3)
    start = F.node_state(1, dict(t=0, contacts=0, anchored=False, known_class="", last_action="", last_outcome=""))
    learned = F.predict_all_actions(models[-1], diogo.reset_index(drop=True), start)[0]
    true = dp.action_values(diogo.iloc[0])["sequence"].to_numpy()
    rank_corr = np.corrcoef(np.argsort(np.argsort(learned)), np.argsort(np.argsort(true)))[0, 1]
    assert rank_corr > 0.7
    assert true[learned.argmax()] >= true.max() - 10      # the chosen action is close to the best


def test_ope_with_the_logging_policy_as_target_reduces_to_the_average_return():
    from nbe_demo import ope
    pop = g.make_customers(1500, seed=4)
    log, _ = history.simulate_journeys(pop, P.logging_policy(), seed=4)
    rows = ope.prepare(log, P.logging_policy())
    assert np.allclose(rows["ratio"], 1.0)
    est = ope.per_customer(rows)
    assert est["IPS (whole journey)"].mean() == pytest.approx(est["logging policy (average return)"].mean())
    assert est["per-decision IPS"].mean() == pytest.approx(est["logging policy (average return)"].mean())


def test_ips_is_unbiased_on_average_over_logs():
    """Over many logs, IPS for a moderately different policy averages close to the exact value."""
    from nbe_demo import ope
    pop = g.make_customers(4000, seed=5)
    target = P.rules_policy(0.5)
    truth = dp.policy_values(pop, target).mean()
    estimates = [ope.per_customer(ope.prepare(history.simulate_journeys(pop, P.logging_policy(), seed=s)[0], target))
                 ["per-decision IPS"].mean() for s in range(8)]
    assert abs(np.mean(estimates) - truth) < 0.06 * truth
