"""Model inputs: one row per (customer, journey state, action).

Actions enter the model through their variables (channel, offer, discount, cost), not just their name.
That is what lets a model say something about an action it has rarely or never seen.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import generator as g

ACTION_NAMES = list(g.ACTIONS.index)
CHANNELS = ["none", "app", "email", "sms", "call"]
OFFERS = ["none", "survey", "discount", "speed", "device"]
SURVEY_CLASSES = ["", *g.CLASSES]
LAST_OUTCOMES = ["", "responded", "no_response"]

CUSTOMER_COLUMNS = ["monthly_fee", "tenure_months", "n_services", "data_gb", "device_age_months",
                    "complaints_90d", "app_active", "needs_speed", "needs_device", "price_sensitivity"]
STATE_COLUMNS = ["t", "contacts", "anchored", "survey_class", "last_action", "last_outcome"]


def _one_hot(values, categories, prefix):
    values = np.asarray(values, dtype=object)
    return pd.DataFrame({f"{prefix}={c if c != '' else 'none'}": (values == c).astype(float) for c in categories})


def build(customers: pd.DataFrame, state: pd.DataFrame, actions) -> pd.DataFrame:
    """customers, state and actions are aligned row by row (same length)."""
    actions = np.asarray(actions, dtype=object)
    a = g.ACTIONS.loc[actions]
    parts = [
        customers[CUSTOMER_COLUMNS].reset_index(drop=True).astype(float),
        _one_hot(customers["segment"], ["low", "mid", "high"], "segment"),
        state[["t", "contacts"]].reset_index(drop=True).astype(float),
        pd.DataFrame({"anchored": state["anchored"].to_numpy(float)}),
        _one_hot(state["survey_class"], SURVEY_CLASSES, "survey"),
        _one_hot(state["last_action"], ["", *ACTION_NAMES], "last_action"),
        _one_hot(state["last_outcome"], LAST_OUTCOMES, "last_outcome"),
        _one_hot(a["channel"], CHANNELS, "channel"),
        _one_hot(a["offer"], OFFERS, "offer"),
        pd.DataFrame({"discount": a["discount"].to_numpy(float), "contact_cost": a["contact_cost"].to_numpy(float)}),
    ]
    return pd.concat(parts, axis=1)


def from_log(log: pd.DataFrame) -> pd.DataFrame:
    """Model inputs for the rows of a log (the action actually taken)."""
    return build(log, log[STATE_COLUMNS], log["action"])


def node_state(n: int, node: dict) -> pd.DataFrame:
    """Turn a dp/simulator node (scalars or arrays) into a state DataFrame with n rows."""
    return pd.DataFrame({c: np.broadcast_to(np.asarray(node[k], dtype=object), (n,))
                         for c, k in [("t", "t"), ("contacts", "contacts"), ("anchored", "anchored"),
                                      ("survey_class", "known_class"), ("last_action", "last_action"),
                                      ("last_outcome", "last_outcome")]})


def predict_all_actions(model, customers: pd.DataFrame, state: pd.DataFrame) -> np.ndarray:
    """Model prediction for every action, for each row: (N, actions)."""
    n = len(customers)
    reps = len(ACTION_NAMES)
    X = build(customers.loc[customers.index.repeat(reps)],
              state.loc[state.index.repeat(reps)].reset_index(drop=True),
              np.tile(ACTION_NAMES, n))
    return np.asarray(model.predict(X)).reshape(n, reps)


def model_policy(model, name: str = "model"):
    """Pick the action with the highest model prediction (see policies.py for the interface)."""
    def policy(customers, node, belief=None, r=None):
        n = len(customers)
        pred = predict_all_actions(model, customers.reset_index(drop=True), node_state(n, node))
        out = np.zeros_like(pred)
        out[np.arange(n), pred.argmax(axis=1)] = 1.0
        return out
    policy.__name__ = name
    return policy


def policy_probs(policy, customers: pd.DataFrame, state: pd.DataFrame) -> np.ndarray:
    """P(action | state) under `policy`, for rows that may be at different steps t. (N, actions)"""
    customers = customers.reset_index(drop=True)
    state = state.reset_index(drop=True)
    out = np.zeros((len(state), len(ACTION_NAMES)))
    for t in sorted(state["t"].astype(int).unique()):
        idx = np.flatnonzero(state["t"].astype(int).to_numpy() == t)
        st = state.iloc[idx]
        node = dict(t=t, contacts=st["contacts"].to_numpy(), anchored=st["anchored"].to_numpy(),
                    known_class=st["survey_class"].to_numpy(), last_action=st["last_action"].to_numpy(),
                    last_outcome=st["last_outcome"].to_numpy())
        out[idx] = policy(customers.iloc[idx].reset_index(drop=True), node)
    return out
