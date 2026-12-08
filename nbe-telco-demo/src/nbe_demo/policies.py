"""Policies: who gets which action.

A policy is a function   policy(customers, node, belief, r) -> (N, actions) array of probabilities.

- customers: the customers being decided for (DataFrame)
- node: what DemoTel knows about the journey, a dict with
    t, contacts, anchored, known_class ('' if unknown), last_action, last_outcome ('' at the start)
  (scalars, or arrays with one value per customer)
- belief: (N, classes) current belief over the hidden class, or None if the caller does not track it
- r: (N, actions) expected euros now of each action, or None
"""
from __future__ import annotations

import numpy as np

from . import generator as g

ACTION_NAMES = list(g.ACTIONS.index)
EPSILON = 0.2        # share of decisions the rules leave to chance in the historical data
SURVEY_SHARE = 0.2   # share of customers who get the routine satisfaction survey as first contact


def _per_customer(value, n):
    return np.broadcast_to(np.asarray(value), (n,))


def rules_choice(customers, node) -> np.ndarray:
    """DemoTel's current business rules. Only uses what DemoTel can see. Returns one action name per customer."""
    n = len(customers)
    t = node["t"]
    complaints = customers["complaints_90d"].to_numpy()
    needs_speed = customers["needs_speed"].to_numpy(bool)
    needs_device = customers["needs_device"].to_numpy(bool)
    known = _per_customer(node["known_class"], n)
    last = _per_customer(node["last_outcome"], n)
    if t == 0:
        return np.select(
            [complaints >= 2, needs_speed, needs_device],
            ["call_discount_30", "email_speed_up", "call_device"],
            "email_renewal",
        )
    return np.select(
        [known == "detractor",
         (known == "promoter") & needs_speed,
         known == "promoter",
         last == "responded",
         t == 1],
        ["call_discount_30", "call_speed_up", "email_renewal", "sms_discount_10", "sms_discount_10"],
        "no_contact",   # no answer to two contacts: stop
    )


RULES_TABLE = [
    ("first contact", "2 or more complaints", "call_discount_30"),
    ("first contact", "uses more than 40 GB", "email_speed_up"),
    ("first contact", "phone older than 30 months", "call_device"),
    ("first contact", "anyone else", "email_renewal"),
    ("later contacts", "survey answered: detractor", "call_discount_30"),
    ("later contacts", "survey answered: promoter, uses more than 40 GB", "call_speed_up"),
    ("later contacts", "survey answered: promoter", "email_renewal"),
    ("later contacts", "answered the last contact but did not decide", "sms_discount_10"),
    ("later contacts", "no answer, second contact", "sms_discount_10"),
    ("later contacts", "no answer to two contacts", "no_contact (stop)"),
]


def one_hot(action_names) -> np.ndarray:
    idx = np.array([ACTION_NAMES.index(a) for a in action_names])
    out = np.zeros((len(idx), len(ACTION_NAMES)))
    out[np.arange(len(idx)), idx] = 1.0
    return out


def rules_policy(epsilon: float = EPSILON):
    """The rules, but with probability epsilon a random action instead (any of the 8, equally likely).

    P(action) = (1 - epsilon) * [action is the rule's choice] + epsilon / 8
    """
    def policy(customers, node, belief=None, r=None):
        return (1 - epsilon) * one_hot(rules_choice(customers, node)) + epsilon / len(ACTION_NAMES)
    policy.__name__ = f"rules (epsilon={epsilon})"
    return policy


def logging_policy(epsilon: float = EPSILON, survey_share: float = SURVEY_SHARE):
    """The policy that generated DemoTel's historical log.

    First contact: a random `survey_share` of customers get the routine satisfaction survey;
    the others get the rules with `epsilon` chance. Later contacts: the rules with `epsilon` chance.

    First contact:  P(action) = survey_share * [action is the survey] + (1 - survey_share) * P_rules(action)
    """
    rules = rules_policy(epsilon)
    survey = ACTION_NAMES.index("app_survey")

    def policy(customers, node, belief=None, r=None):
        p = rules(customers, node)
        if node["t"] == 0:
            p = (1 - survey_share) * p
            p[:, survey] += survey_share
        return p
    policy.__name__ = f"logging policy (survey {survey_share}, epsilon {epsilon})"
    return policy


def greedy_policy(customers, node, belief, r):
    """Pick the action with the highest expected euros now. Needs r (only available inside dp)."""
    out = np.zeros_like(r)
    out[np.arange(len(r)), r.argmax(axis=1)] = 1.0
    return out


def never_policy(customers, node, belief=None, r=None):
    return one_hot(["no_contact"] * len(customers))
