"""True value of each action in a journey, by dynamic programming (backward induction).

DemoTel does not know the customer's class. Its knowledge is a *belief*: a probability for each class.
It starts at the prior, changes with every outcome (Bayes' rule), and becomes certain if the
customer answers the survey. The journey state is (step t, sales contacts so far, refused a discount, belief).

The value of an action is the expected euros now plus the discounted value of acting optimally afterwards:

    Q(state, action) = sum over outcomes of P(outcome) * (euros(outcome) + GAMMA * V(next state))
    V(state)         = max over actions of Q(state, action)

After the last decision, an undecided customer is worth their end value (see generator.end_value).
This is a readable, per-customer implementation: fine for a few customers, not for thousands.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
import pandas as pd

from . import generator as g

HORIZON = 3     # decisions per customer
GAMMA = 0.95    # a euro one step later is worth 0.95 euros now


@dataclass(frozen=True)
class State:
    t: int = 0
    contacts: int = 0
    anchored: bool = False
    belief: tuple = (1 / 3, 1 / 3, 1 / 3)

    @property
    def known_class(self):
        b = np.array(self.belief)
        return g.CLASSES[int(b.argmax())] if b.max() > 0.999 else None


def start_state(customer) -> State:
    return State(belief=tuple(g.class_prior(customer).values))


def _bayes(belief, likelihood):
    w = np.array(belief) * np.array(likelihood)
    return tuple(w / w.sum()) if w.sum() > 0 else tuple(belief)


def transitions(customer, state: State, action: str):
    """Every branch after `action`: list of (label, probability, euros now, next state or None if the journey ends)."""
    offer = g.ACTIONS.loc[action, "offer"]
    is_sales_contact = g.ACTIONS.loc[action, "channel"] != "none" and offer != "survey"
    kw = dict(t=state.t, contacts=state.contacts, anchored=state.anchored)
    per_class = [g.outcome_probs(customer, action, c, **kw) for c in g.CLASSES]   # truth, per class
    belief = np.array(state.belief)
    euros = g.outcome_values(customer, action)
    moved = replace(state, t=state.t + 1, contacts=state.contacts + int(is_sales_contact))

    branches = []
    for outcome in g.OUTCOMES:
        lik = np.array([p[outcome] for p in per_class])
        prob = float(belief @ lik)
        if prob <= 0:
            continue
        if outcome in ("upgrade", "renew", "churn"):
            branches.append((outcome, prob, euros[outcome], None))
        elif outcome == "responded" and offer == "survey":
            # the answer reveals the class: one branch per class
            for k, cls in enumerate(g.CLASSES):
                if belief[k] * lik[k] > 0:
                    onehot = tuple(float(i == k) for i in range(len(g.CLASSES)))
                    branches.append((f"answers: {cls}", float(belief[k] * lik[k]), euros[outcome],
                                     replace(moved, belief=onehot)))
        else:
            refused_discount = outcome == "responded" and offer == "discount"
            nxt = replace(moved, belief=_bayes(state.belief, lik), anchored=state.anchored or refused_discount)
            branches.append((outcome, prob, euros[outcome], nxt))
    return branches


def end_value(customer, state: State) -> float:
    return float(sum(b * g.end_value(customer, c) for b, c in zip(state.belief, g.CLASSES)))


def solver(customer, horizon: int = HORIZON, gamma: float = GAMMA):
    """Return (V, Q) functions for one customer, with memoisation (cached per customer)."""
    key = tuple(sorted((k, v.item() if hasattr(v, "item") else v) for k, v in customer.items()))
    return _solver(key, horizon, gamma)


@lru_cache(maxsize=64)
def _solver(key, horizon, gamma):
    customer = pd.Series(dict(key))

    @lru_cache(maxsize=None)
    def V(state: State) -> float:
        if state.t >= horizon:
            return end_value(customer, state)
        return float(Q(state).max())

    @lru_cache(maxsize=None)
    def _Q(state: State) -> tuple:
        out = []
        for a in g.ACTIONS.index:
            q = sum(p * (euros + (gamma * V(nxt) if nxt is not None else 0.0))
                    for _, p, euros, nxt in transitions(customer, state, a))
            out.append(q)
        return tuple(out)

    def Q(state: State) -> pd.Series:
        return pd.Series(_Q(state), index=g.ACTIONS.index)

    return V, Q


def action_values(customer, horizon: int = HORIZON, gamma: float = GAMMA) -> pd.DataFrame:
    """For the start of the journey: immediate euros (what a greedy model sees) and true sequence value Q*."""
    s0 = start_state(customer)
    _, Q = solver(customer, horizon, gamma)
    return pd.DataFrame({
        "immediate": [g.expected_euros(customer, a, belief=pd.Series(s0.belief, index=g.CLASSES))
                      for a in g.ACTIONS.index],
        "sequence": Q(s0).values,
    }, index=g.ACTIONS.index)


def plan_after(customer, first_action: str, horizon: int = HORIZON, gamma: float = GAMMA) -> pd.DataFrame:
    """What happens after `first_action`: each branch, its probability, euros now, and the best next action."""
    V, Q = solver(customer, horizon, gamma)
    rows = []
    for label, p, euros, nxt in transitions(customer, start_state(customer), first_action):
        if nxt is None:
            rows.append(dict(branch=label, probability=p, euros_now=euros, next_action="(journey ends)",
                             value_after=0.0))
        else:
            q = Q(nxt) if nxt.t < horizon else None
            rows.append(dict(branch=label, probability=p, euros_now=euros,
                             next_action=q.idxmax() if q is not None else "(end)",
                             value_after=V(nxt)))
    df = pd.DataFrame(rows).set_index("branch")
    df["contribution"] = df.probability * (df.euros_now + gamma * df.value_after)
    return df


# --- vectorised version: many customers at once --------------------------------------------
def evaluate_population(customers: pd.DataFrame, policy=None, horizon: int = HORIZON, gamma: float = GAMMA):
    """True value from the start of the journey, for every customer at once.

    policy=None: the optimal value V*. Otherwise the value of following `policy` (see policies.py).
    Returns (V, Q0): V is (N,), Q0 is (N, actions) = value of each first action, then following
    the optimal policy (if policy is None) or `policy`.
    Same recursion as `solver`, over the tree of outcomes; at each node the belief is an (N, classes) array.
    """
    n = len(customers)
    vals = g.outcome_values_array(customers)
    endv = g.end_value_array(customers)
    cache = {}
    root = {}

    def probs(t, k, an):
        if (t, k, an) not in cache:
            cache[(t, k, an)] = g.outcome_probs_array(customers, t, k, an)
        return cache[(t, k, an)]

    def node(t, k, an, belief, known, last_a, last_o):
        if t >= horizon:
            return (belief * endv).sum(axis=1)
        p = probs(t, k, an)
        r = (np.einsum("nc,naco->nao", belief, p) * vals).sum(axis=-1)          # (N, A)
        Q = r.copy()
        for a, (name, row) in enumerate(g.ACTIONS.iterrows()):
            sales = row.channel != "none" and row.offer != "survey"
            k2 = k + int(sales)
            w = belief * p[:, a, :, 3]                                          # no_response
            pr = w.sum(axis=1)
            b2 = w / np.maximum(pr, 1e-300)[:, None]
            Q[:, a] += gamma * pr * node(t + 1, k2, an, b2, known, name, "no_response")
            w = belief * p[:, a, :, 2]                                          # responded
            if row.offer == "survey":
                for c, cls in enumerate(g.CLASSES):
                    onehot = np.zeros_like(belief)
                    onehot[:, c] = 1.0
                    Q[:, a] += gamma * w[:, c] * node(t + 1, k2, an, onehot, cls, name, "responded")
            else:
                pr = w.sum(axis=1)
                b2 = w / np.maximum(pr, 1e-300)[:, None]
                an2 = an or row.offer == "discount"
                Q[:, a] += gamma * pr * node(t + 1, k2, an2, b2, known, name, "responded")
        if t == 0:
            root["Q"] = Q
        if policy is None:
            return Q.max(axis=1)
        info = dict(t=t, contacts=k, anchored=an, known_class=known, last_action=last_a, last_outcome=last_o)
        return (policy(customers, info, belief, r) * Q).sum(axis=1)

    V = node(0, 0, False, g.class_prior_array(customers), "", "", "")
    return V, root["Q"]


def policy_values(customers: pd.DataFrame, policy=None, chunk: int = 1000, **kwargs) -> np.ndarray:
    """Same as evaluate_population(...)[0], computed in chunks of customers to keep memory low."""
    import gc
    out = []
    for start in range(0, len(customers), chunk):
        out.append(evaluate_population(customers.iloc[start:start + chunk], policy, **kwargs)[0])
        gc.collect()
    return np.concatenate(out)
