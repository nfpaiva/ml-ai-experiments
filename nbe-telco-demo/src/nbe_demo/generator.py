"""DemoTel generator: customers, actions, outcome probabilities and euros of one contact.

DemoTel is a fictional operator. Every parameter below is invented for teaching.
This module covers a single contact; the journey state (contacts so far, qualified,
anchored) is added in the next step.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

OUTCOMES = ["upgrade", "renew", "responded", "no_response", "churn"]

# Each action is described by variables, not just a name.
ACTIONS = pd.DataFrame(
    [
        ("no_contact", "none", "none", 0.00, 0.0),
        ("app_needs_check", "app", "none", 0.00, 0.1),
        ("email_renewal", "email", "none", 0.00, 0.1),
        ("sms_discount_10", "sms", "discount", 0.10, 0.2),
        ("email_speed_up", "email", "speed", 0.00, 0.1),
        ("call_speed_up", "call", "speed", 0.00, 4.0),
        ("call_device", "call", "device", 0.00, 4.0),
        ("call_discount_30", "call", "discount", 0.30, 4.0),
    ],
    columns=["action", "channel", "offer", "discount", "contact_cost"],
).set_index("action")

# What the customer receives: one example message per action (for display only).
ACTION_MESSAGES = {
    "no_contact": "Nothing. DemoTel waits.",
    "app_needs_check": "App notification: 'Your contract ends soon. Tell us in 30 seconds what matters "
                       "most to you: more speed, a new phone, or a lower price.'",
    "email_renewal": "Email: 'Your DemoTel contract ends soon. Renew in one click and keep your current plan.'",
    "sms_discount_10": "SMS: 'DemoTel: renew now and get 10% off your monthly fee for 12 months. "
                       "Reply YES to accept.'",
    "email_speed_up": "Email: 'Renew with a faster plan: twice the speed for only 8 EUR more per month.'",
    "call_speed_up": "Call: 'I see you use a lot of data. If you renew today, I can move you to a faster "
                     "plan for 8 EUR more per month.'",
    "call_device": "Call: 'If you renew today, you get a new smartphone for 10 EUR more per month.'",
    "call_discount_30": "Call: 'We would like to keep you. Renew today and pay 30% less every month for a year.'",
}

BASE_RESPONSE = {"none": 0.0, "app": 0.35, "email": 0.12, "sms": 0.18, "call": 0.55}
APP_ACTIVE_FACTOR, APP_INACTIVE_FACTOR = 1.6, 0.3
MARGIN, MONTHS = 0.45, 12
UPGRADE_FEE = {"speed": 8.0, "device": 10.0}
UPGRADE_COST = {"speed": 15.0, "device": 120.0}
SELF_RENEW_NO_CONTACT = 0.02


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def add_derived(customers: pd.DataFrame) -> pd.DataFrame:
    """Add the derived variables that drive behaviour."""
    out = customers.copy()
    out["needs_speed"] = out["data_gb"] > 40
    out["needs_device"] = out["device_age_months"] > 30
    out["price_sensitivity"] = (
        0.9 * (out["segment"] == "low")
        + 0.5 * out["complaints_90d"].clip(upper=3)
        - 0.4 * (out["segment"] == "high")
    )
    return out


def example_customers() -> pd.DataFrame:
    """Three hand-made customers used throughout the notebooks."""
    df = pd.DataFrame(
        [
            dict(name="Ana", segment="mid", monthly_fee=45.0, tenure_months=40, n_services=3,
                 data_gb=60.0, device_age_months=12, complaints_90d=0, app_active=True),
            dict(name="Bruno", segment="mid", monthly_fee=45.0, tenure_months=40, n_services=3,
                 data_gb=60.0, device_age_months=12, complaints_90d=0, app_active=False),
            dict(name="Carla", segment="low", monthly_fee=25.0, tenure_months=20, n_services=1,
                 data_gb=10.0, device_age_months=20, complaints_90d=2, app_active=True),
        ]
    ).set_index("name")
    return add_derived(df)


def p_respond(customer, action: str) -> float:
    channel = ACTIONS.loc[action, "channel"]
    p = BASE_RESPONSE[channel]
    if channel == "app":
        p *= APP_ACTIVE_FACTOR if customer["app_active"] else APP_INACTIVE_FACTOR
    return min(p, 0.95)


def p_accept(customer, action: str) -> float:
    offer = ACTIONS.loc[action, "offer"]
    discount = ACTIONS.loc[action, "discount"]
    ps = customer["price_sensitivity"]
    if offer == "none":
        return 0.08 if action == "email_renewal" else 0.04
    if offer == "discount":
        return float(sigmoid(-0.4 + 4.0 * discount + 0.9 * ps))
    need = customer["needs_speed"] if offer == "speed" else customer["needs_device"]
    return float(sigmoid(-2.6 + 1.6 * need - 0.8 * ps))


def p_churn_base(customer) -> float:
    return float(sigmoid(-3.4 + 0.6 * min(customer["complaints_90d"], 3) - 0.01 * customer["tenure_months"]))


def outcome_probs(customer, action: str) -> pd.Series:
    """Probability of each outcome after one contact. Sums to 1."""
    offer = ACTIONS.loc[action, "offer"]
    p_c = p_churn_base(customer)
    if ACTIONS.loc[action, "channel"] == "none":
        s = SELF_RENEW_NO_CONTACT
        return pd.Series([0.0, s, 0.0, 1 - s - p_c, p_c], index=OUTCOMES)
    p_r, p_a = p_respond(customer, action), p_accept(customer, action)
    accepted = p_r * p_a
    is_upgrade = offer in UPGRADE_FEE
    return pd.Series(
        {
            "upgrade": accepted if is_upgrade else 0.0,
            "renew": 0.0 if is_upgrade else accepted,
            "responded": p_r * (1 - p_a),
            "no_response": (1 - p_r) * (1 - p_c),
            "churn": (1 - p_r) * p_c,
        }
    )


def outcome_values(customer, action: str) -> pd.Series:
    """Euros of each outcome, net of the contact cost."""
    offer, discount, cost = ACTIONS.loc[action, ["offer", "discount", "contact_cost"]]
    fee = customer["monthly_fee"]
    renew = MONTHS * fee * MARGIN - MONTHS * fee * discount
    upgrade = (
        MONTHS * (fee + UPGRADE_FEE[offer]) * MARGIN - UPGRADE_COST[offer]
        if offer in UPGRADE_FEE
        else 0.0
    )
    return pd.Series([upgrade, renew, 0.0, 0.0, 0.0], index=OUTCOMES) - cost


def expected_euros(customer, action: str) -> float:
    """Immediate effect of one contact: sum of probability x euros."""
    return float(outcome_probs(customer, action) @ outcome_values(customer, action))


def simulate_contact(customer, action: str, rng: np.random.Generator) -> str:
    p = outcome_probs(customer, action)
    return str(rng.choice(OUTCOMES, p=p.values))
