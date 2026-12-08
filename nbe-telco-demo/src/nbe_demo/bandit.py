"""Contextual bandit for the first contact: learn online, one customer at a time.

Each action has its own Bayesian linear model of the euros of one contact, given the customer's variables:

    euros ≈ w_action · x_customer + noise,      w_action ~ Normal(mean, covariance)

The model keeps a distribution over the weights, not just one value: it knows how unsure it is.

- Thompson sampling: draw one plausible set of weights per action from that distribution, pick the action whose
  draw predicts the most euros. Unsure actions sometimes get lucky draws, so they get tried: exploration in
  proportion to uncertainty.
- epsilon-greedy: use the average weights, but pick a random action a fixed share of the time.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from . import generator as g

ACTION_NAMES = list(g.ACTIONS.index)
CONTEXT_COLUMNS = ["monthly_fee", "tenure_months", "data_gb", "device_age_months", "complaints_90d",
                   "app_active", "needs_speed", "needs_device", "price_sensitivity"]


@lru_cache(maxsize=1)
def _scaling():
    ref = g.make_customers(20_000, seed=999)[CONTEXT_COLUMNS].astype(float)
    return ref.mean().to_numpy(), ref.std().to_numpy()


def contexts(customers: pd.DataFrame) -> np.ndarray:
    """Standardised customer variables, plus a constant 1 (the intercept). (N, d)"""
    mean, sd = _scaling()
    x = (customers[CONTEXT_COLUMNS].astype(float).to_numpy() - mean) / sd
    return np.hstack([np.ones((len(x), 1)), x])


class LinearBandit:
    """One Bayesian linear regression per action, updated after every observation."""

    def __init__(self, d: int, n_actions: int = len(ACTION_NAMES), prior_sd: float = 20.0, noise_sd: float = 60.0):
        self.noise_var = noise_sd ** 2
        self.precision = np.stack([np.eye(d) / prior_sd ** 2 for _ in range(n_actions)])   # A = inverse covariance
        self.b = np.zeros((n_actions, d))

    def mean(self) -> np.ndarray:
        return np.stack([np.linalg.solve(A, b) for A, b in zip(self.precision, self.b)])   # (actions, d)

    def sample(self, rng) -> np.ndarray:
        out = []
        for A, b in zip(self.precision, self.b):
            cov = np.linalg.inv(A)
            out.append(rng.multivariate_normal(cov @ b, cov, method="cholesky"))
        return np.stack(out)

    def predict(self, x: np.ndarray):
        """Mean and standard deviation of the predicted euros of each action, for one customer x."""
        means, sds = [], []
        for A, b in zip(self.precision, self.b):
            cov = np.linalg.inv(A)
            means.append(x @ cov @ b)
            sds.append(np.sqrt(x @ cov @ x))
        return np.array(means), np.array(sds)

    def copy(self):
        new = LinearBandit.__new__(LinearBandit)
        new.noise_var, new.precision, new.b = self.noise_var, self.precision.copy(), self.b.copy()
        return new

    def update(self, a: int, x: np.ndarray, reward: float):
        self.precision[a] += np.outer(x, x) / self.noise_var
        self.b[a] += x * reward / self.noise_var


def run_online(customers: pd.DataFrame, method: str, seed: int = 0, epsilon: float = 0.1,
               snapshots=()) -> pd.DataFrame:
    """Customers arrive one by one; the bandit picks their first contact and sees its euros.

    method: 'thompson', 'epsilon-greedy' or 'greedy' (no exploration).
    Returns one row per customer with the action, whether it was exploration (not the action the model currently
    thinks best), the euros observed, and the regret: true expected euros of the best action minus those of the
    chosen one. out.attrs['model'] is the final model; out.attrs['snapshots'] the model after the given rounds.
    """
    rng = np.random.default_rng([2, seed])
    n = len(customers)
    x = contexts(customers)
    # the truth, used only to simulate outcomes and to measure regret
    prior = g.class_prior_array(customers)
    probs = g.outcome_probs_array(customers)                                   # (N, A, C, O)
    values = g.outcome_values_array(customers)                                 # (N, A, O)
    true_r = (np.einsum("nc,naco->nao", prior, probs) * values).sum(-1)       # (N, A)
    cls = (rng.random(n)[:, None] > prior.cumsum(axis=1)).sum(axis=1)

    model = LinearBandit(x.shape[1])
    rows, saved = [], {}
    for i in range(n):
        if i in snapshots:
            saved[i] = model.copy()
        mean_pred = model.mean() @ x[i]
        if method == "thompson":
            a = int((model.sample(rng) @ x[i]).argmax())
        elif method == "epsilon-greedy" and rng.random() < epsilon:
            a = int(rng.integers(len(ACTION_NAMES)))
        else:
            a = int(mean_pred.argmax())
        p = probs[i, a, cls[i]]
        o = min(int((rng.random() > p.cumsum()).sum()), len(p) - 1)
        reward = values[i, a, o]
        model.update(a, x[i], reward)
        rows.append(dict(customer=i, action=ACTION_NAMES[a], explored=a != int(mean_pred.argmax()),
                         euros=reward, regret=true_r[i].max() - true_r[i, a],
                         best_action=ACTION_NAMES[int(true_r[i].argmax())]))
    out = pd.DataFrame(rows)
    saved[n] = model.copy()
    out.attrs["model"] = model
    out.attrs["snapshots"] = saved
    return out


def first_choice(model: LinearBandit, customers: pd.DataFrame) -> np.ndarray:
    """The action a trained bandit would pick (its average prediction), for each customer."""
    return np.array(ACTION_NAMES)[(contexts(customers) @ model.mean().T).argmax(axis=1)]
