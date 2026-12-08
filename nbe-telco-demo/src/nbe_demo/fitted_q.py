"""Fitted Q iteration (FQI): learn the value of sequences from the historical log alone.

Round k trains a model Q_k on the same rows, with a new target y for each row:

    y = euros of the step + GAMMA * max over next actions of Q_{k-1}(next state, next action)

- If the step ended the journey (renewal, upgrade, churn): no next value.
- If it was the last decision and the customer stayed undecided: the next value is what they brought by staying
  (`end_euros` in the log), observed, not predicted.
- Q_0 = 0, so round 1 is exactly the greedy model of part 4 (plus the end value on last rows).

Q_{k-1} is frozen during round k: it only provides targets. With 3 decisions per journey,
3 rounds are enough to carry value from the end of a journey back to its start.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from . import features as F
from .dp import GAMMA


def default_model(seed: int = 0):
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=40, random_state=seed)


def next_states(log: pd.DataFrame):
    """For each row: whether a next decision exists, and the state at that next decision."""
    log = log.sort_values(["customer_id", "t"]).reset_index(drop=True)
    nxt = log.groupby("customer_id")[F.STATE_COLUMNS].shift(-1)
    has_next = nxt["t"].notna().to_numpy()
    return log, has_next, nxt[has_next].reset_index(drop=True)


def fit(log: pd.DataFrame, rounds: int = 4, gamma: float = GAMMA, model_factory=default_model, policy=None):
    """Run FQI. Returns (models, history): one model per round, and per round the target pieces for every row.

    policy=None: the next value is the best next action (fitted Q iteration, learns the optimal policy).
    policy given: the next value is the action that `policy` would take (fitted Q *evaluation*, FQE:
    learns the value of following that policy). Used by the doubly robust estimator in ope.py.
    """
    log, has_next, nxt_state = next_states(log)
    X = F.from_log(log)
    nxt_customers = log.loc[has_next].reset_index(drop=True)
    step = log["euros"].to_numpy() + gamma * log["end_euros"].to_numpy()   # end_euros only on last undecided rows
    nxt_pi = None if policy is None else F.policy_probs(policy, nxt_customers, nxt_state)

    models, history = [], []
    next_value = np.zeros(len(log))                                       # Q_0 = 0
    for k in range(1, rounds + 1):
        y = step + gamma * next_value
        model = model_factory(k).fit(X, y)
        history.append(pd.DataFrame({"round": k, "customer_id": log["customer_id"], "t": log["t"],
                                     "action": log["action"], "outcome": log["outcome"],
                                     "euros": log["euros"], "end_euros": log["end_euros"],
                                     "next_value": next_value, "y": y}))
        next_value = np.zeros(len(log))
        q_next = F.predict_all_actions(model, nxt_customers, nxt_state)
        next_value[has_next] = q_next.max(axis=1) if nxt_pi is None else (nxt_pi * q_next).sum(axis=1)
        models.append(model)
    return models, pd.concat(history, ignore_index=True)
