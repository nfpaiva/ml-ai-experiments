"""Learning a journey policy from a log: the part that is the same for every journey.

A journey module (fault, pursuit) describes its own world: the treatments, what is allowed in a
node, and how a customer and a node become a row of features. Given those pieces, the learners
here do not depend on the journey:

* fit_q: fitted Q iteration, the sequence learner;
* fit_value_model: a one-step model, as a team would build it without sequence learning;
* q_policy: turn either model into a policy the exact solver can grade.

Each journey module wraps these with its own pieces, so notebooks call f.fit_q(log, customers).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _model(seed: int):
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=40, random_state=seed)


def _rewards(log: pd.DataFrame, gamma: float) -> np.ndarray:
    """This week's euros, plus the discounted value after the journey if it ended on this row."""
    return log["euros"].to_numpy() + gamma * log["end_euros"].to_numpy()


def _features(log, customers, design, idx):
    log = log.reset_index(drop=True)
    cust = customers.loc[log["customer_id"]].reset_index(drop=True)
    return log, design(cust, log, log["action"].map(idx).to_numpy())


def fit_q(log, customers, *, design, allowed_array, idx, rounds, gamma, verbose=False):
    """Fitted Q iteration. Round k's targets use round k-1's model (frozen). Returns the model.

    log: one row per customer and week, in week order within a customer.
    design(customer_rows, node_rows, action_indices) -> feature matrix.
    allowed_array(node_rows) -> (rows, actions) True where the treatment is allowed."""
    n_actions = len(idx)
    log, X = _features(log, customers, design, idx)
    has_next = (log["customer_id"].shift(-1) == log["customer_id"]).to_numpy()
    nxt = log.iloc[np.where(has_next, np.arange(len(log)) + 1, 0)].reset_index(drop=True)
    cnext = customers.loc[nxt["customer_id"]].reset_index(drop=True)
    mask = allowed_array(nxt)
    r = _rewards(log, gamma)
    model = None
    for k in range(rounds):
        y = r.copy()
        if model is not None:
            qn = np.column_stack([model.predict(design(cnext, nxt, np.full(len(nxt), a))) for a in range(n_actions)])
            y += gamma * np.where(has_next, np.where(mask, qn, -np.inf).max(1), 0.0)
        model = _model(k).fit(X, y)
        if verbose:
            print("round", k + 1, "done", flush=True)
    return model


def fit_value_model(log, customers, *, design, idx, target="return", gamma):
    """A one-step model learned from the log.

    target="immediate": this week's euros (a greedy response model).
    target="return": the euros observed from this week to the end of the journey and beyond, under
    the policy that wrote the log (a lifetime-value model conditioned on this week's treatment).
    Choosing the best treatment with it is one step of policy improvement on the logging policy;
    fitted Q iteration keeps improving until the end of the journey."""
    log, X = _features(log, customers, design, idx)
    if target == "immediate":
        y = log["euros"].to_numpy()
    else:
        # return-to-go: y_i = r_i + gamma * y_(i+1) within a journey (rows are in week order)
        t = log["t"].to_numpy()
        discounted = pd.Series(gamma ** t * _rewards(log, gamma))
        later = discounted[::-1].groupby(log["customer_id"].to_numpy()[::-1], sort=False).cumsum()[::-1]
        y = later.to_numpy() / gamma ** t
    return _model(0).fit(X, y)


def q_policy(model, *, design, allowed, n_actions):
    """Choose the allowed treatment with the highest predicted value.

    The choice depends on the node, not on the path that led to it, so it is computed once per node
    for the group of customers being solved. The cache is dropped when the solver moves to the next
    group, so it never holds more than one group's nodes."""
    cache, current = {}, [None]

    def policy(node, ctx, w):
        if current[0] is not ctx:
            cache.clear()
            current[0] = ctx
        if node not in cache:
            nodes = pd.DataFrame([node.__dict__] * ctx.n)
            cust = ctx.customers.reset_index(drop=True)
            q = np.full((ctx.n, n_actions), -np.inf)
            for a in allowed(node):
                q[:, a] = model.predict(design(cust, nodes, np.full(ctx.n, a)))
            cache[node] = q.argmax(1)
        return cache[node]

    return policy
