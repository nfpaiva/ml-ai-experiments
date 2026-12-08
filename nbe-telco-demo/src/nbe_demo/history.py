"""Simulate journeys under a policy and write them as a log: one row per decision.

The log contains only what DemoTel would really record. The hidden class is returned
separately ("truth"), for checking methods, never for training them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import generator as g
from .dp import GAMMA, HORIZON
from .policies import ACTION_NAMES

CUSTOMER_COLUMNS = ["segment", "monthly_fee", "tenure_months", "n_services", "data_gb",
                    "device_age_months", "complaints_90d", "app_active",
                    "needs_speed", "needs_device", "price_sensitivity"]
SURVEY_SCORES = {"promoter": (9, 10), "passive": (7, 8), "detractor": (0, 6)}


def simulate_journeys(customers: pd.DataFrame, policy, seed: int = 0, horizon: int = HORIZON,
                      gamma: float = GAMMA):
    """Run one journey per customer. Returns (log, truth).

    log: one row per decision, with the state DemoTel saw, the action, the probability with which the policy
         chose it (`propensity`), the outcome and the euros. On the last row of a journey that ends undecided,
         `end_euros` holds what the customer brought by staying (or 0 if they left later).
    truth: per customer, the hidden class and the discounted return of the journey.
    """
    rng = np.random.default_rng([1, seed])   # own stream: never collides with make_customers
    n = len(customers)
    ids = customers.index.to_numpy()
    prior = g.class_prior_array(customers)
    cls = (rng.random(n)[:, None] > prior.cumsum(axis=1)).sum(axis=1)        # hidden class index
    vals = g.outcome_values_array(customers)

    active = np.ones(n, bool)
    contacts = np.zeros(n, int)
    anchored = np.zeros(n, bool)
    known = np.full(n, "", dtype=object)
    last_action = np.full(n, "", dtype=object)
    last_outcome = np.full(n, "", dtype=object)
    ret = np.zeros(n)
    rows = []

    for t in range(horizon):
        idx = np.flatnonzero(active)
        if len(idx) == 0:
            break
        sub = customers.iloc[idx]
        node = dict(t=t, contacts=contacts[idx], anchored=anchored[idx], known_class=known[idx],
                    last_action=last_action[idx], last_outcome=last_outcome[idx])
        pi = policy(sub, node, None, None)                                    # (n, A)
        a = (rng.random(len(idx))[:, None] > pi.cumsum(axis=1)).sum(axis=1)
        a = np.minimum(a, len(ACTION_NAMES) - 1)
        p_out = g.outcome_probs_array(sub, t, contacts[idx], anchored[idx])[np.arange(len(idx)), a, cls[idx]]
        o = (rng.random(len(idx))[:, None] > p_out.cumsum(axis=1)).sum(axis=1)
        o = np.minimum(o, len(g.OUTCOMES) - 1)
        euros = vals[idx, a, o]
        ret[idx] += gamma ** t * euros

        action = np.array(ACTION_NAMES, dtype=object)[a]
        outcome = np.array(g.OUTCOMES, dtype=object)[o]
        is_survey_answer = (action == "app_survey") & (outcome == "responded")
        score = np.full(len(idx), np.nan)
        for j in np.flatnonzero(is_survey_answer):
            lo, hi = SURVEY_SCORES[g.CLASSES[cls[idx[j]]]]
            score[j] = rng.integers(lo, hi + 1)

        step = customers.iloc[idx][CUSTOMER_COLUMNS].copy()
        step.insert(0, "customer_id", ids[idx])
        step.insert(1, "t", t)
        step["contacts"] = contacts[idx]
        step["anchored"] = anchored[idx]
        step["survey_class"] = known[idx]
        step["last_action"] = last_action[idx]
        step["last_outcome"] = last_outcome[idx]
        step["action"] = action
        step["propensity"] = pi[np.arange(len(idx)), a]
        step["outcome"] = outcome
        step["survey_score"] = score
        step["euros"] = euros
        step["done"] = np.isin(outcome, ["upgrade", "renew", "churn"])
        step["end_euros"] = 0.0
        rows.append(step)

        # update what DemoTel knows
        sales = ~np.isin(action, ["no_contact", "app_survey"])
        contacts[idx] += sales
        anchored[idx] |= (g.ACTIONS.loc[action, "offer"].to_numpy() == "discount") & (outcome == "responded")
        known[idx] = np.where(is_survey_answer, np.array(g.CLASSES, dtype=object)[cls[idx]], known[idx])
        last_action[idx], last_outcome[idx] = action, outcome
        active[idx] = ~step["done"].to_numpy()

    log = pd.concat(rows, ignore_index=True)

    # journeys still undecided after the last decision: does the customer stay month-to-month?
    undecided = np.flatnonzero(active)
    stays = rng.random(len(undecided)) < g.END_STAY[cls[undecided]]
    end_euros = stays * g.MONTHS * customers["monthly_fee"].to_numpy(float)[undecided] * g.MARGIN
    ret[undecided] += gamma ** horizon * end_euros
    last_rows = log[log.t == horizon - 1].set_index("customer_id").index
    pos = pd.Series(log.index[log.t == horizon - 1], index=last_rows)
    log.loc[pos.loc[ids[undecided]].to_numpy(), "end_euros"] = end_euros

    log = log.sort_values(["customer_id", "t"]).reset_index(drop=True)
    truth = pd.DataFrame({"true_class": np.array(g.CLASSES)[cls], "discounted_return": ret},
                         index=customers.index)
    return log, truth
