"""DemoTel generator: customers, hidden satisfaction class, actions, outcomes and euros.

DemoTel is a fictional operator. Every parameter below is invented for teaching.

Each customer has a hidden satisfaction class (promoter, passive, detractor) that DemoTel
does not observe. It changes how the customer reacts to each action. A 0-10 survey reveals it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CLASSES = ["promoter", "passive", "detractor"]
OUTCOMES = ["upgrade", "renew", "responded", "no_response", "churn"]

# Each action is described by variables, not just a name.
ACTIONS = pd.DataFrame(
    [
        ("no_contact", "none", "none", 0.00, 0.0),
        ("app_survey", "app", "survey", 0.00, 0.1),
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
    "app_survey": "App notification: 'How likely are you to recommend DemoTel to a friend? "
                  "Answer from 0 to 10.' No offer, just the question.",
    "email_renewal": "Email: 'Your DemoTel contract ends soon. Renew in one click and keep your current plan.'",
    "sms_discount_10": "SMS: 'DemoTel: renew now and get 10% off your monthly fee for 12 months. "
                       "Reply YES to accept.'",
    "email_speed_up": "Email: 'Renew with a faster plan for only 8 EUR more per month.'",
    "call_speed_up": "Call: 'If you renew today, I can move you to a faster plan for 8 EUR more per month.'",
    "call_device": "Call: 'If you renew today, you get a new smartphone for 10 EUR more per month.'",
    "call_discount_30": "Call: 'We would like to keep you. Renew today and pay 30% less every month for a year.'",
}

# --- money -------------------------------------------------------------------------------
MARGIN, MONTHS = 0.45, 12
UPGRADE_FEE = {"speed": 8.0, "device": 10.0}
UPGRADE_COST = {"speed": 15.0, "device": 120.0}

# --- behaviour; arrays are per class, in the order of CLASSES ------------------------------
BASE_RESPONSE = {"none": 0.0, "app": 0.35, "email": 0.12, "sms": 0.18, "call": 0.55}
APP_ACTIVE_FACTOR, APP_INACTIVE_FACTOR = 1.6, 0.3
FATIGUE = 0.80                                     # response x 0.8 per previous sales contact
CLASS_RESPONSE = np.array([1.3, 1.0, 0.6])        # promoters answer more, detractors less
CLASS_CHURN = np.array([-1.0, 0.0, 1.2])          # added to the churn score
CLASS_RENEW = np.array([2.5, 0.0, -2.0])          # added to the plain-renewal score
CLASS_DISCOUNT = np.array([0.8, 0.0, -0.4])       # added to the discount score
CLASS_UPGRADE = np.array([1.8, 0.0, -2.5])        # added to the upgrade score
BACKFIRE = np.array([0.0, 0.05, 0.33])            # P(leaves) after an upsell they refuse
SELF_RENEW = np.array([0.05, 0.02, 0.0])          # P(renews) with no contact
CHURN_PER_CONTACT, CHURN_PER_STEP = 0.25, 0.35
# after the journey, an undecided customer stays month-to-month at full price with this probability
END_STAY = np.array([0.85, 0.50, 0.10])


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


# --- customers ---------------------------------------------------------------------------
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
    """Four hand-made customers used throughout the notebooks."""
    df = pd.DataFrame(
        [
            dict(name="Ana", segment="mid", monthly_fee=45.0, tenure_months=40, n_services=3,
                 data_gb=60.0, device_age_months=12, complaints_90d=0, app_active=True),
            dict(name="Bruno", segment="mid", monthly_fee=45.0, tenure_months=40, n_services=3,
                 data_gb=60.0, device_age_months=12, complaints_90d=0, app_active=False),
            dict(name="Carla", segment="low", monthly_fee=25.0, tenure_months=20, n_services=1,
                 data_gb=10.0, device_age_months=20, complaints_90d=2, app_active=True),
            dict(name="Diogo", segment="mid", monthly_fee=45.0, tenure_months=30, n_services=2,
                 data_gb=20.0, device_age_months=40, complaints_90d=1, app_active=True),
        ]
    ).set_index("name")
    return add_derived(df)


def make_customers(n: int, seed: int = 0) -> pd.DataFrame:
    """A random population of n customers."""
    rng = np.random.default_rng([0, seed])   # own stream: never collides with the journey simulator
    segment = rng.choice(["low", "mid", "high"], n, p=[0.35, 0.45, 0.20])
    base_fee = np.select([segment == "low", segment == "mid"], [25.0, 45.0], 75.0)
    df = pd.DataFrame(
        dict(
            segment=segment,
            monthly_fee=(base_fee + rng.normal(0, 5, n)).round(2),
            tenure_months=rng.integers(12, 120, n),
            n_services=rng.integers(1, 5, n),
            data_gb=rng.gamma(2.0, 15.0, n).round(1),
            device_age_months=rng.integers(3, 60, n),
            complaints_90d=rng.poisson(0.5, n),
            app_active=rng.random(n) < 0.65,
        )
    )
    df.index.name = "customer_id"
    return add_derived(df)


def class_prior(customer) -> pd.Series:
    """P(class | what DemoTel can see). Complaints make 'detractor' more likely, tenure 'promoter'."""
    c = min(customer["complaints_90d"], 3)
    tenure = customer["tenure_months"]
    score = np.array([
        0.2 + 0.004 * tenure - 0.4 * c + 0.3 * (customer["segment"] == "high"),  # promoter
        0.0,                                                                      # passive
        -0.6 + 0.5 * c - 0.003 * tenure,                                          # detractor
    ])
    p = np.exp(score - score.max())
    return pd.Series(p / p.sum(), index=CLASSES)


def sample_class(customer, rng: np.random.Generator) -> str:
    return str(rng.choice(CLASSES, p=class_prior(customer).values))


# --- one contact -------------------------------------------------------------------------
def p_respond(customer, action: str, cls: str, contacts: int = 0) -> float:
    channel = ACTIONS.loc[action, "channel"]
    p = BASE_RESPONSE[channel]
    if channel == "app":
        p *= APP_ACTIVE_FACTOR if customer["app_active"] else APP_INACTIVE_FACTOR
    p *= FATIGUE ** contacts * CLASS_RESPONSE[CLASSES.index(cls)]
    return min(p, 0.95)


def p_accept(customer, action: str, cls: str, anchored: bool = False) -> float:
    """P(accepts the offer | responded)."""
    k = CLASSES.index(cls)
    offer, discount = ACTIONS.loc[action, ["offer", "discount"]]
    ps = customer["price_sensitivity"]
    if offer == "survey":
        return 0.0
    if offer == "none":
        return float(sigmoid(-2.4 + CLASS_RENEW[k] - 0.3 * ps))
    if offer == "discount":
        return float(sigmoid(-0.8 + 5.0 * discount + 0.9 * ps + CLASS_DISCOUNT[k]))
    need = customer["needs_speed"] if offer == "speed" else customer["needs_device"]
    return float(sigmoid(-2.2 + 1.8 * need - 0.8 * ps + CLASS_UPGRADE[k] - 1.5 * anchored))


def p_churn(customer, cls: str, contacts: int = 0, t: int = 0) -> float:
    """P(leaves | did not respond). Grows with contacts and as the contract end gets closer."""
    score = (-3.4 + 0.6 * min(customer["complaints_90d"], 3) - 0.01 * customer["tenure_months"]
             + CLASS_CHURN[CLASSES.index(cls)] + CHURN_PER_CONTACT * contacts + CHURN_PER_STEP * t)
    return float(sigmoid(score))


def outcome_probs(customer, action: str, cls: str, t: int = 0, contacts: int = 0,
                  anchored: bool = False) -> pd.Series:
    """P(outcome) after one contact, for a customer of a known class. Sums to 1."""
    k = CLASSES.index(cls)
    offer = ACTIONS.loc[action, "offer"]
    churn = p_churn(customer, cls, contacts, t)
    if ACTIONS.loc[action, "channel"] == "none":
        s = SELF_RENEW[k]
        return pd.Series([0.0, s, 0.0, 1 - s - churn, churn], index=OUTCOMES)
    resp = p_respond(customer, action, cls, contacts)
    acc = p_accept(customer, action, cls, anchored)
    is_upgrade = offer in UPGRADE_FEE
    backfire = BACKFIRE[k] if is_upgrade else 0.0
    churn_eff = 1 - (1 - churn) * (1 - backfire)
    return pd.Series({
        "upgrade": resp * acc if is_upgrade else 0.0,
        "renew": 0.0 if is_upgrade else resp * acc,
        "responded": resp * (1 - acc) * (1 - backfire),
        "no_response": (1 - resp) * (1 - churn_eff),
        "churn": (1 - resp) * churn_eff + resp * (1 - acc) * backfire,
    })


def outcome_probs_seen(customer, action: str, belief: pd.Series | None = None, **state) -> pd.Series:
    """What DemoTel expects without knowing the class: the average over classes, weighted by belief."""
    belief = class_prior(customer) if belief is None else belief
    return sum(belief[c] * outcome_probs(customer, action, c, **state) for c in CLASSES)


def outcome_values(customer, action: str) -> pd.Series:
    """Euros of each outcome, net of the contact cost."""
    offer, discount, cost = ACTIONS.loc[action, ["offer", "discount", "contact_cost"]]
    fee = customer["monthly_fee"]
    renew = MONTHS * fee * MARGIN - MONTHS * fee * discount
    upgrade = (MONTHS * (fee + UPGRADE_FEE[offer]) * MARGIN - UPGRADE_COST[offer]
               if offer in UPGRADE_FEE else 0.0)
    return pd.Series([upgrade, renew, 0.0, 0.0, 0.0], index=OUTCOMES) - cost


def expected_euros(customer, action: str, cls: str | None = None, **state) -> float:
    """Immediate effect of one contact. cls=None: as DemoTel sees it, without knowing the class."""
    p = (outcome_probs_seen(customer, action, **state) if cls is None
         else outcome_probs(customer, action, cls, **state))
    return float(p @ outcome_values(customer, action))


def end_value(customer, cls: str) -> float:
    """Value of a customer still undecided after the journey: may stay month-to-month at full price."""
    return float(END_STAY[CLASSES.index(cls)] * MONTHS * customer["monthly_fee"] * MARGIN)


def simulate_contact(customer, action: str, cls: str, rng: np.random.Generator, **state) -> str:
    p = outcome_probs(customer, action, cls, **state)
    return str(rng.choice(OUTCOMES, p=p.values))


# --- vectorised versions (many customers at once) -----------------------------------------
# Same formulas as above, on whole DataFrames. tests/test_generator.py checks they agree.
def class_prior_array(customers: pd.DataFrame) -> np.ndarray:
    """(N, classes)"""
    c = customers["complaints_90d"].clip(upper=3).to_numpy(float)
    tenure = customers["tenure_months"].to_numpy(float)
    high = (customers["segment"] == "high").to_numpy(float)
    score = np.stack([0.2 + 0.004 * tenure - 0.4 * c + 0.3 * high,
                      np.zeros_like(c),
                      -0.6 + 0.5 * c - 0.003 * tenure], axis=1)
    p = np.exp(score - score.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)


def outcome_probs_array(customers: pd.DataFrame, t: int = 0, contacts=0, anchored=False) -> np.ndarray:
    """(N, actions, classes, outcomes). contacts and anchored may be scalars or arrays of length N."""
    n = len(customers)
    compl = customers["complaints_90d"].clip(upper=3).to_numpy(float)[:, None]
    tenure = customers["tenure_months"].to_numpy(float)[:, None]
    ps = customers["price_sensitivity"].to_numpy(float)[:, None]
    contacts = np.broadcast_to(np.asarray(contacts, float), (n,))[:, None]
    anchored = np.broadcast_to(np.asarray(anchored, float), (n,))[:, None]
    churn = sigmoid(-3.4 + 0.6 * compl - 0.01 * tenure + CLASS_CHURN[None]
                    + CHURN_PER_CONTACT * contacts + CHURN_PER_STEP * t)            # (N, C)
    out = np.zeros((n, len(ACTIONS), len(CLASSES), len(OUTCOMES)))
    for i, (action, a) in enumerate(ACTIONS.iterrows()):
        if a.channel == "none":
            out[:, i, :, 1] = SELF_RENEW[None]
            out[:, i, :, 3] = 1 - SELF_RENEW[None] - churn
            out[:, i, :, 4] = churn
            continue
        resp = np.full((n, 1), BASE_RESPONSE[a.channel])
        if a.channel == "app":
            resp = resp * np.where(customers["app_active"].to_numpy(bool), APP_ACTIVE_FACTOR, APP_INACTIVE_FACTOR)[:, None]
        resp = np.minimum(resp * FATIGUE ** contacts * CLASS_RESPONSE[None], 0.95)  # (N, C)
        if a.offer == "survey":
            acc = np.zeros((n, len(CLASSES)))
        elif a.offer == "none":
            acc = sigmoid(-2.4 + CLASS_RENEW[None] - 0.3 * ps)
        elif a.offer == "discount":
            acc = sigmoid(-0.8 + 5.0 * a.discount + 0.9 * ps + CLASS_DISCOUNT[None])
        else:
            need = customers["needs_speed" if a.offer == "speed" else "needs_device"].to_numpy(float)[:, None]
            acc = sigmoid(-2.2 + 1.8 * need - 0.8 * ps + CLASS_UPGRADE[None] - 1.5 * anchored)
        acc = np.broadcast_to(acc, (n, len(CLASSES)))
        is_upgrade = a.offer in UPGRADE_FEE
        backfire = BACKFIRE[None] if is_upgrade else 0.0
        churn_eff = 1 - (1 - churn) * (1 - backfire)
        out[:, i, :, 0 if is_upgrade else 1] = resp * acc
        out[:, i, :, 2] = resp * (1 - acc) * (1 - backfire)
        out[:, i, :, 3] = (1 - resp) * (1 - churn_eff)
        out[:, i, :, 4] = (1 - resp) * churn_eff + resp * (1 - acc) * backfire
    return out


def outcome_values_array(customers: pd.DataFrame) -> np.ndarray:
    """(N, actions, outcomes): euros net of the contact cost."""
    fee = customers["monthly_fee"].to_numpy(float)
    out = np.zeros((len(customers), len(ACTIONS), len(OUTCOMES)))
    for i, (action, a) in enumerate(ACTIONS.iterrows()):
        out[:, i, 1] = MONTHS * fee * MARGIN - MONTHS * fee * a.discount
        if a.offer in UPGRADE_FEE:
            out[:, i, 0] = MONTHS * (fee + UPGRADE_FEE[a.offer]) * MARGIN - UPGRADE_COST[a.offer]
        out[:, i, :] -= a.contact_cost
    return out


def end_value_array(customers: pd.DataFrame) -> np.ndarray:
    """(N, classes)"""
    return END_STAY[None] * MONTHS * customers["monthly_fee"].to_numpy(float)[:, None] * MARGIN
