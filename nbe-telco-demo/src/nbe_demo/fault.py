"""Case 2, journey 1: an unresolved fault.

A DemoTel customer calls care about a technical fault (slow or dropping internet). From that call
DemoTel has three noisy transcript signals. For the next six weeks DemoTel chooses one treatment per
week: try a remote fix, send a technician, ask the 0-10 survey, call to check in, give a goodwill
credit, offer an upgrade, or wait.

Hidden from DemoTel:
* the satisfaction class (promoter, passive, detractor). It now moves: while the fault is open it
  drifts down each week, and care treatments can lift it back up;
* the severity of the fault (minor: a remote fix works; major: only a technician fixes it).

The transcript signals and the customer's data give a prior over both. Every parameter is invented.

Each week, in this order: the treatment and its outcome; if the fault is still open, satisfaction
drifts down and the customer may call care again; the customer may call to cancel (the retention
desk tries to save them with a discount); a customer who stays pays this week's margin.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from . import generator as g

CLASSES = g.CLASSES
SEVERITIES = ["minor", "major"]
HORIZON, GAMMA = 6, 0.99           # six weekly decisions
WEEKS_PER_MONTH = 4.33

ACTIONS = pd.DataFrame(
    [
        ("wait", "none", "none", 0.0),
        ("remote_fix", "app", "service", 2.0),
        ("technician", "visit", "service", 50.0),
        ("survey", "app", "listening", 0.1),
        ("check_in", "call", "service", 4.0),
        ("goodwill_credit", "sms", "service", 10.0),
        ("upgrade_offer", "email", "commercial", 0.1),
    ],
    columns=["action", "channel", "content", "cost"],
).set_index("action")
A = len(ACTIONS)
IDX = {a: i for i, a in enumerate(ACTIONS.index)}

ACTION_MESSAGES = {
    "wait": "Nothing this week.",
    "remote_fix": "App notification: 'We found a problem on your line. Tap here to run a guided "
                  "reset; we will test the line remotely afterwards.'",
    "technician": "SMS: 'A DemoTel technician will visit you on Thursday between 9:00 and 13:00 to "
                  "fix your connection.'",
    "survey": "App notification: 'How likely are you to recommend DemoTel to a friend? "
              "Answer from 0 to 10.'",
    "check_in": "Call: 'We fixed your connection last week. Is everything working well now?'",
    "goodwill_credit": "SMS: 'Sorry for the trouble with your connection. We have added a 10 EUR "
                       "credit to your next invoice.'",
    "upgrade_offer": "Email: 'Get a faster plan for 10 EUR more per month.'",
}

# --- money ---------------------------------------------------------------------------------
UPGRADE_VALUE = 12 * 10.0 * g.MARGIN - 15.0      # 12 months of +10 EUR at 45% margin, minus set-up
CARE_CALL_COST = 6.0                             # each repeat call to care costs DemoTel
SAVE_COST = 60.0                                 # margin given away when the desk saves a customer
END_MONTHS = 12                                  # value after the journey: up to 12 more months

# --- behaviour; arrays are per class (promoter, passive, detractor) --------------------------
DRIFT_OPEN = np.array([0.20, 0.25])              # per open week: promoter->passive, passive->detractor
CALL_PROB = {True: np.array([0.15, 0.30, 0.50]),     # repeat care call per week, fault open
             False: np.array([0.02, 0.05, 0.10])}    # fault fixed
CANCEL_PROB = {True: np.array([0.01, 0.04, 0.12]),   # calls to cancel, per week
               False: np.array([0.005, 0.01, 0.04])}
SAVE_RATE = np.array([0.70, 0.50, 0.30])             # retention desk saves this share
SURVEY_RESPONSE = np.array([0.70, 0.55, 0.45])
CHECK_IN_LIFT = np.array([0.0, 0.35, 0.30])          # passive->promoter, detractor->passive
CREDIT_LIFT = np.array([0.0, 0.30, 0.40])            # halved while the fault is open
OFFER_ACCEPT = np.array([0.20, 0.07, 0.01])          # times the need factor; x0.25 while open
OFFER_FATIGUE = 0.8
OFFER_BACKFIRE = {True: np.array([0.15, 0.25, 0.0]),  # a refused offer drops the class one level
                  False: np.array([0.0, 0.03, 0.0])}
END_STAY = {True: np.array([0.70, 0.45, 0.15]),       # P(stays 12 more months), fault still open
            False: np.array([0.92, 0.75, 0.35])}      # fault fixed

# --- transcript signals of the care call (noisy views of the hidden state) --------------------
FRUSTRATION_MEAN, FRUSTRATION_SD = np.array([0.30, 0.50, 0.70]), 0.15
COMPLEXITY_MEAN, COMPLEXITY_SD = np.array([0.35, 0.65]), 0.18
CANCEL_MENTION = np.array([0.02, 0.06, 0.25])

TRANSCRIPT_COLUMNS = ["frustration", "complexity", "cancel_mention"]
OBSERVED_COLUMNS = ["monthly_fee", "tenure_months", "data_gb", "device_age_months",
                    "complaints_90d", "app_active", *TRANSCRIPT_COLUMNS]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def severity_prior_array(customers: pd.DataFrame) -> np.ndarray:
    """P(major | customer data, before the call). Older equipment fails more seriously."""
    return sigmoid(-0.9 + 0.03 * (customers["device_age_months"].to_numpy(float) - 30))


def need_factor(customers: pd.DataFrame) -> np.ndarray:
    """Heavy data users are more interested in a faster plan."""
    return np.where(customers["data_gb"].to_numpy(float) > 40, 1.5, 0.6)


def make_customers(n: int, seed: int = 0) -> pd.DataFrame:
    """Customers calling care about a fault, with their hidden state and the call's signals.

    hidden_class and severity are the truth: only the simulator may read them."""
    df = g.make_customers(n, seed)
    rng = np.random.default_rng([3, seed])
    prior = g.class_prior_array(df)
    cls = (rng.random(n)[:, None] > np.cumsum(prior, 1)).sum(1)
    major = rng.random(n) < severity_prior_array(df)
    df["hidden_class"] = np.array(CLASSES)[cls]
    df["severity"] = np.where(major, "major", "minor")
    df["frustration"] = (FRUSTRATION_MEAN[cls] + rng.normal(0, FRUSTRATION_SD, n)).clip(0, 1).round(2)
    df["complexity"] = (COMPLEXITY_MEAN[major.astype(int)]
                        + rng.normal(0, COMPLEXITY_SD, n)).clip(0, 1).round(2)
    df["cancel_mention"] = rng.random(n) < CANCEL_MENTION[cls]
    return add_beliefs(df)


def _normal(x, mean, sd):
    return np.exp(-0.5 * ((x - mean) / sd) ** 2)


def add_beliefs(df: pd.DataFrame, transcript: bool = True) -> pd.DataFrame:
    """DemoTel's belief after the call: Bayes' rule on the customer data and transcript signals.

    transcript=False: the belief a team has if it does not read the call (data only)."""
    df = df.copy()
    prior = g.class_prior_array(df)
    p_major = severity_prior_array(df)
    if transcript:
        f = df["frustration"].to_numpy(float)[:, None]
        m = df["cancel_mention"].to_numpy(bool)[:, None]
        like = _normal(f, FRUSTRATION_MEAN, FRUSTRATION_SD) * np.where(m, CANCEL_MENTION, 1 - CANCEL_MENTION)
        prior = prior * like
        c = df["complexity"].to_numpy(float)
        lmaj, lmin = _normal(c, COMPLEXITY_MEAN[1], COMPLEXITY_SD), _normal(c, COMPLEXITY_MEAN[0], COMPLEXITY_SD)
        p_major = p_major * lmaj / (p_major * lmaj + (1 - p_major) * lmin)
    prior = prior / prior.sum(1, keepdims=True)
    for k, c in enumerate(CLASSES):
        df[f"p_{c}"] = prior[:, k].round(4)
    df["p_major"] = p_major.round(4)
    return df


def example_customers() -> pd.DataFrame:
    """Four named customers who all called about slow internet this week."""
    df = pd.DataFrame(
        [
            # name,  segment, fee, tenure, svc, data, dev_age, compl, app, frustr, complex, cancel
            ("Eva",   "mid",  45.0,  80, 2, 55.0, 10, 0, True,  0.25, 0.20, False),
            ("Filipe", "high", 75.0, 30, 3, 30.0, 50, 1, True,  0.75, 0.80, True),
            ("Gloria", "low",  25.0, 15, 1, 20.0, 45, 2, False, 0.60, 0.75, False),
            ("Hugo",  "mid",  45.0,  60, 2, 70.0, 20, 0, True,  0.45, 0.50, False),
        ],
        columns=["name", "segment", "monthly_fee", "tenure_months", "n_services", "data_gb",
                 "device_age_months", "complaints_90d", "app_active", "frustration", "complexity",
                 "cancel_mention"],
    ).set_index("name")
    return add_beliefs(g.add_derived(df))


# --- what DemoTel knows during the journey ----------------------------------------------------
@dataclass(frozen=True)
class Node:
    t: int = 0
    open: bool = True
    severity: str = "unknown"     # unknown, minor, major (learned from the remote fix)
    remote_tried: bool = False
    surveyed: bool = False
    answer: str = ""              # "", a class, or "none" (did not answer)
    checked: bool = False
    credited: bool = False
    sold: bool = False
    offers: int = 0


def allowed(node: Node) -> list[int]:
    acts = [IDX["wait"]]
    if node.open and not node.remote_tried:
        acts.append(IDX["remote_fix"])
    if node.open:
        acts.append(IDX["technician"])
    if not node.surveyed:
        acts.append(IDX["survey"])
    if not node.open and not node.checked:
        acts.append(IDX["check_in"])
    if not node.credited:
        acts.append(IDX["goodwill_credit"])
    if not node.sold and node.offers < 2:
        acts.append(IDX["upgrade_offer"])
    return acts


class Context:
    """Per-customer numbers the model needs, as arrays."""

    def __init__(self, customers: pd.DataFrame):
        self.customers = customers
        self.n = len(customers)
        fee = customers["monthly_fee"].to_numpy(float)
        self.week_margin = fee * g.MARGIN / WEEKS_PER_MONTH
        self.end_base = END_MONTHS * fee * g.MARGIN
        self.need = need_factor(customers)
        belief = customers[[f"p_{c}" for c in CLASSES]].to_numpy(float)
        p_major = customers["p_major"].to_numpy(float)
        # joint mass over (class, severity): independent at the start
        self.start = belief[:, :, None] * np.stack([1 - p_major, p_major], 1)[:, None, :]

    def subset(self, mask):
        return Context(self.customers[mask])


def _lift(w, lift):
    """Move mass one class up (passive->promoter, detractor->passive) with probability lift."""
    out = w * (1 - lift)[None, :, None]
    out[:, 0] += w[:, 1] * lift[1]
    out[:, 1] += w[:, 2] * lift[2]
    return out


def _drop(w, drop):
    """Move mass one class down with probability drop (promoter, passive)."""
    out = w.copy()
    out[:, 0] -= w[:, 0] * drop[0]
    out[:, 1] += w[:, 0] * drop[0] - w[:, 1] * drop[1]
    out[:, 2] += w[:, 1] * drop[1]
    return out


def branches(node: Node, a: int, w: np.ndarray, ctx: Context):
    """Outcomes of treatment a: list of (next_node, mass, euros). Mass is (N, class, severity)."""
    name = ACTIONS.index[a]
    cost = ACTIONS["cost"].iloc[a] * w.sum((1, 2))
    if name == "wait":
        return [(node, w, -cost)]
    if name == "remote_fix":
        if node.severity == "unknown":
            fixed, failed = w.copy(), w.copy()
            fixed[:, :, 1] = 0
            failed[:, :, 0] = 0
            return [(replace(node, remote_tried=True, open=False, severity="minor"), fixed, -cost),
                    (replace(node, remote_tried=True, severity="major"), failed, -cost)]
        return [(replace(node, remote_tried=True, open=node.severity == "major"), w, -cost)]
    if name == "technician":
        return [(replace(node, open=False), w, -cost)]
    if name == "survey":
        out = []
        for k, c in enumerate(CLASSES):
            wk = np.zeros_like(w)
            wk[:, k] = w[:, k] * SURVEY_RESPONSE[k]
            out.append((replace(node, surveyed=True, answer=c), wk, 0.0 * cost))
        out.append((replace(node, surveyed=True, answer="none"),
                    w * (1 - SURVEY_RESPONSE)[None, :, None], 0.0 * cost))
        out[0] = (out[0][0], out[0][1], -cost)   # charge the cost once, summed over the answers
        return out
    if name == "check_in":
        return [(replace(node, checked=True), _lift(w, CHECK_IN_LIFT), -cost)]
    if name == "goodwill_credit":
        lift = CREDIT_LIFT * (0.5 if node.open else 1.0)
        return [(replace(node, credited=True), _lift(w, lift), -cost)]
    if name == "upgrade_offer":
        acc = (OFFER_ACCEPT[None, :] * ctx.need[:, None] * (0.25 if node.open else 1.0)
               * OFFER_FATIGUE ** node.offers)
        yes = w * acc[:, :, None]
        no = _drop(w * (1 - acc)[:, :, None], OFFER_BACKFIRE[node.open])
        return [(replace(node, sold=True, offers=node.offers + 1), yes,
                 UPGRADE_VALUE * yes.sum((1, 2)) - cost),
                (replace(node, offers=node.offers + 1), no, -cost)]
    raise ValueError(name)


def week(node: Node, w: np.ndarray, ctx: Context):
    """The rest of the week after the treatment: drift, care calls, cancellations, margin."""
    if node.open:
        w = _drop(w, DRIFT_OPEN)
    by_class = w.sum(2)
    euros = -CARE_CALL_COST * by_class @ CALL_PROB[node.open]
    cancel = CANCEL_PROB[node.open]
    euros -= SAVE_COST * by_class @ (cancel * SAVE_RATE)
    w = w * (1 - cancel * (1 - SAVE_RATE))[None, :, None]
    euros += ctx.week_margin * w.sum((1, 2))
    return w, euros


def end_value(node: Node, w: np.ndarray, ctx: Context):
    return ctx.end_base * (w.sum(2) @ END_STAY[node.open])


# --- exact dynamic programming over the belief tree -----------------------------------------
def _value(node, w, ctx, policy, horizon, gamma, root_q=None):
    if node.t == horizon:
        return end_value(node, w, ctx)
    acts = allowed(node)
    q = np.full((ctx.n, A), -np.inf)
    if policy is None:
        todo = {a: None for a in acts}
    else:
        choice = policy(node, ctx, w)
        todo = {a: choice == a for a in acts if (choice == a).any()}
    for a, mask in todo.items():
        wa = w if mask is None else w * mask[:, None, None]
        total = np.zeros(ctx.n)
        for nxt, wb, euros in branches(node, a, wa, ctx):
            wb, week_euros = week(nxt, wb, ctx)
            total += euros + week_euros
            total += gamma * _value(replace(nxt, t=node.t + 1), wb, ctx, policy, horizon, gamma)
        q[:, a] = total
    if root_q is not None:
        root_q[:] = q
    if policy is None:
        return q.max(1)
    return np.where(np.isfinite(q), q, 0).sum(1)


def solve(customers: pd.DataFrame, policy=None, horizon=HORIZON, gamma=GAMMA, chunk=2000):
    """Exact expected euros per customer: of the optimal policy (policy=None) or of a given policy.

    Returns (V, Q0): V is (N,), Q0 is (N, A) at the first week (-inf for treatments not taken)."""
    V, Q0 = [], []
    for s in range(0, len(customers), chunk):
        ctx = Context(customers.iloc[s:s + chunk])
        q0 = np.zeros((ctx.n, A))
        V.append(_value(Node(), ctx.start, ctx, policy, horizon, gamma, root_q=q0))
        Q0.append(q0)
    return np.concatenate(V), np.concatenate(Q0)


def belief(w: np.ndarray):
    """Normalised (class) belief and P(major) from a mass array."""
    tot = w.sum((1, 2))[:, None]
    tot = np.where(tot > 0, tot, 1)
    return w.sum(2) / tot, w[:, :, 1].sum(1) / tot[:, 0]


def optimal_policy(node, ctx, w):
    """Choose the optimal treatment at this node by solving the rest of the journey from here."""
    q = np.full((ctx.n, A), -np.inf)
    for a in allowed(node):
        total = np.zeros(ctx.n)
        for nxt, wb, euros in branches(node, a, w, ctx):
            wb, week_euros = week(nxt, wb, ctx)
            total += euros + week_euros + GAMMA * _value(replace(nxt, t=node.t + 1), wb, ctx,
                                                         None, HORIZON, GAMMA)
        q[:, a] = total
    return q.argmax(1)


# --- policies: (node, ctx, mass) -> chosen treatment per customer ------------------------------
def _const(ctx, name):
    return np.full(ctx.n, IDX[name])


def today_policy(node, ctx, w):
    """Today's process: care and sales do not talk to each other.

    Care: a guided reset at the call; a technician two weeks later if the fault is still open.
    Sales: the weekly campaign sends the upgrade email in weeks 1 and 3 to everyone."""
    if node.open and not node.remote_tried:
        return _const(ctx, "remote_fix")
    if node.open and node.t >= 2:
        return _const(ctx, "technician")
    if node.t in (1, 3) and not node.sold and node.offers < 2:
        return _const(ctx, "upgrade_offer")
    return _const(ctx, "wait")


def expert_policy(node, ctx, w):
    """Good hand-written rules: fix first, never sell while the fault is open, close the loop."""
    if node.open:
        return _const(ctx, "technician" if node.remote_tried else "remote_fix")
    if not node.surveyed:
        return _const(ctx, "survey")
    if node.answer == "detractor" and not node.credited:
        return _const(ctx, "goodwill_credit")
    if node.answer == "passive" and not node.checked:
        return _const(ctx, "check_in")
    if node.answer == "promoter" and not node.sold and node.offers < 1:
        return _const(ctx, "upgrade_offer")
    return _const(ctx, "wait")


def never_policy(node, ctx, w):
    return _const(ctx, "wait")


def greedy_policy(node, ctx, w):
    """The best treatment for this week's euros alone (what a one-step model would choose)."""
    q = np.full((ctx.n, A), -np.inf)
    for a in allowed(node):
        total = np.zeros(ctx.n)
        for nxt, wb, euros in branches(node, a, w, ctx):
            total += euros + week(nxt, wb, ctx)[1]
        q[:, a] = total
    return q.argmax(1)


# --- a readable simulator, one customer at a time -------------------------------------------
def simulate_journeys(customers: pd.DataFrame, policy, seed: int = 0, epsilon: float = 0.0,
                      horizon: int = HORIZON, gamma: float = GAMMA) -> pd.DataFrame:
    """One row per week and customer. The policy sees only what DemoTel knows; with probability
    epsilon the treatment is drawn uniformly from the allowed ones (propensity recorded)."""
    rng = np.random.default_rng([4, seed])
    rows = []
    for i in range(len(customers)):
        one = customers.iloc[[i]]
        ctx = Context(one)
        cls = CLASSES.index(one["hidden_class"].iloc[0])
        major = one["severity"].iloc[0] == "major"
        node, w = Node(), ctx.start.copy()
        for t in range(horizon):
            acts = allowed(node)
            out = np.asarray(policy(node, ctx, w))
            probs = np.zeros(A)
            probs[acts] = epsilon / len(acts)
            if out.ndim == 2:
                probs += (1 - epsilon) * out[0]
            else:
                probs[int(out[0])] += 1 - epsilon
            a = int(rng.choice(A, p=probs))
            # what DemoTel observes follows the same branches as the DP: draw one by its true chance
            truth = np.zeros((1, 3, 2))
            truth[0, cls, int(major)] = 1.0
            outs = branches(node, a, truth, ctx)
            p = np.array([o[1].sum() for o in outs])
            b = int(rng.choice(len(outs), p=p / p.sum()))
            nxt, tw, euros = outs[b]
            # bring the belief along the same branch
            wb = branches(node, a, w, ctx)[b][1]
            cls = int(np.argmax(rng.multinomial(1, tw[0].sum(1) / tw[0].sum())))
            euros = -ACTIONS["cost"].iloc[a] + UPGRADE_VALUE * (nxt.sold and not node.sold)
            # the rest of the week, sampled for the true class
            if nxt.open:
                move = DRIFT_OPEN[cls] if cls < 2 else 0.0
                cls += int(rng.random() < move)
            calls = rng.random() < CALL_PROB[nxt.open][cls]
            cancel = rng.random() < CANCEL_PROB[nxt.open][cls]
            saved = cancel and rng.random() < SAVE_RATE[cls]
            churn = cancel and not saved
            euros += -CARE_CALL_COST * calls - SAVE_COST * saved + (0 if churn else ctx.week_margin[0])
            wb, _ = week(nxt, wb, ctx)
            rows.append(dict(customer_id=one.index[0], t=t, open=node.open, severity=node.severity,
                             remote_tried=node.remote_tried, surveyed=node.surveyed,
                             answer=node.answer, checked=node.checked, credited=node.credited,
                             sold=node.sold, offers=node.offers, action=ACTIONS.index[a],
                             propensity=probs[a], outcome=_label(node, nxt, a),
                             care_call=calls, cancel_call=cancel, churn=churn, euros=euros,
                             true_class=CLASSES[cls]))
            if churn:
                break
            node, w = replace(nxt, t=t + 1), wb
        else:
            rows[-1]["end_euros"] = float(ctx.end_base[0] * END_STAY[node.open][cls])
    log = pd.DataFrame(rows)
    log["end_euros"] = log.get("end_euros", np.nan)
    log["end_euros"] = log["end_euros"].fillna(0.0)
    disc = gamma ** log["t"]
    log["discounted"] = disc * log["euros"] + gamma ** horizon * log["end_euros"]
    return log


def _label(node, nxt, a):
    name = ACTIONS.index[a]
    if name == "remote_fix":
        return "fixed" if not nxt.open else "not fixed"
    if name == "survey":
        return f"answered: {nxt.answer}" if nxt.answer != "none" else "no answer"
    if name == "upgrade_offer":
        return "accepted" if nxt.sold else "refused"
    if name == "technician":
        return "fixed"
    return ""


def clv_policy(node, ctx, w):
    """Next best action with a lifetime-value score: this week's euros plus the customer's value
    if the journey ended after this week. It sees churn risk, but not what a treatment sets up."""
    q = np.full((ctx.n, A), -np.inf)
    for a in allowed(node):
        total = np.zeros(ctx.n)
        for nxt, wb, euros in branches(node, a, w, ctx):
            wb, week_euros = week(nxt, wb, ctx)
            total += euros + week_euros + GAMMA * end_value(nxt, wb, ctx)
        q[:, a] = total
    return q.argmax(1)


# --- the family of rules a team could write by hand ------------------------------------------
FIX_PLANS = ["tech_now", "remote_then_tech_1", "remote_then_tech_2", "remote_then_tech_3", "remote_only"]
FOLLOW_UPS = ["none", "check_in", "goodwill_credit", "survey"]
SELL_PLANS = ["never", "calendar", "after_fix"]
ANSWER_KEYS = ["promoter", "passive", "detractor", "none"]
ANSWER_ACTIONS = ["wait", "check_in", "goodwill_credit", "upgrade_offer"]


def plan_policy(fix: str, follow: str, sell: str, answer_map: dict | None = None):
    """A hand-written plan: how to fix, how to follow up after the fix, and when to sell.

    With follow='survey', answer_map says what to do after each answer (one treatment)."""

    def policy(node, ctx, w):
        if node.open:
            if fix == "tech_now" or (node.remote_tried and fix != "remote_only"
                                     and node.t >= int(fix[-1])):
                return _const(ctx, "technician")
            if not node.remote_tried:
                return _const(ctx, "remote_fix")
        can_sell = not node.sold and node.offers < 2
        if sell == "calendar" and node.t in (1, 3) and can_sell:
            return _const(ctx, "upgrade_offer")
        if not node.open:
            if follow == "check_in" and not node.checked:
                return _const(ctx, "check_in")
            if follow == "goodwill_credit" and not node.credited:
                return _const(ctx, "goodwill_credit")
            if follow == "survey":
                if not node.surveyed:
                    return _const(ctx, "survey")
                todo = answer_map[node.answer]
                done = {"wait": True, "check_in": node.checked, "goodwill_credit": node.credited,
                        "upgrade_offer": not can_sell or node.offers > (sell == "calendar") * 2}
                if not done[todo]:
                    return _const(ctx, todo)
            if sell == "after_fix" and can_sell and node.offers == 0:
                return _const(ctx, "upgrade_offer")
        return _const(ctx, "wait")

    return policy


def rule_family():
    """Every plan in the family: (label, policy)."""
    import itertools
    out = []
    for fix, sell in itertools.product(FIX_PLANS, SELL_PLANS):
        for follow in FOLLOW_UPS[:3]:
            out.append(((fix, follow, sell, None), plan_policy(fix, follow, sell)))
        for acts in itertools.product(ANSWER_ACTIONS, repeat=len(ANSWER_KEYS)):
            amap = dict(zip(ANSWER_KEYS, acts))
            out.append(((fix, "survey", sell, acts), plan_policy(fix, "survey", sell, amap)))
    return out


# --- the journey's population and the log DemoTel learns from -----------------------------------
def at_risk(customers: pd.DataFrame) -> np.ndarray:
    """Callers the journey is about: likely detractors, or they mentioned cancelling."""
    return ((customers["p_detractor"] > 0.4) | customers["cancel_mention"]).to_numpy()


def make_at_risk_customers(n: int, seed: int = 0) -> pd.DataFrame:
    """n fault callers who are at risk (drawn from a larger population of callers)."""
    df = make_customers(6 * n, seed)
    df = df[at_risk(df)].iloc[:n]
    assert len(df) == n, "population too small"
    return df


TECH_SHARE = 0.5


def experiment_policy(node, ctx, w):
    """The good hand-written rules, plus a small experiment in the first week: half of the callers
    get a technician straight away instead of the remote fix. Returns probabilities."""
    probs = np.eye(A)[expert_policy(node, ctx, w)]
    if node.t == 0:
        probs[:] = 0
        probs[:, IDX["technician"]] = TECH_SHARE
        probs[:, IDX["remote_fix"]] = 1 - TECH_SHARE
    return probs


# --- fitted Q iteration on the log -------------------------------------------------------------
CUSTOMER_FEATURES = ["monthly_fee", "tenure_months", "data_gb", "device_age_months",
                     "complaints_90d", "app_active", *TRANSCRIPT_COLUMNS,
                     "p_promoter", "p_passive", "p_detractor", "p_major"]   # DemoTel's risk scores
NODE_FEATURES = ["t", "open", "sev_major", "sev_unknown", "remote_tried", "surveyed",
                 "ans_promoter", "ans_passive", "ans_detractor", "ans_none", "checked",
                 "credited", "sold", "offers"]


def node_features(df: pd.DataFrame) -> np.ndarray:
    out = [df[c].astype(float).to_numpy() for c in ["t", "open"]]
    out += [(df["severity"] == "major").to_numpy(float), (df["severity"] == "unknown").to_numpy(float)]
    out += [df[c].astype(float).to_numpy() for c in ["remote_tried", "surveyed"]]
    out += [(df["answer"] == a).to_numpy(float) for a in ["promoter", "passive", "detractor", "none"]]
    out += [df[c].astype(float).to_numpy() for c in ["checked", "credited", "sold", "offers"]]
    return np.column_stack(out)


def allowed_array(df: pd.DataFrame) -> np.ndarray:
    """(rows, A) True where the treatment is allowed: allowed() for a table of nodes."""
    m = np.zeros((len(df), A), bool)
    op, rt = df["open"].to_numpy(bool), df["remote_tried"].to_numpy(bool)
    m[:, IDX["wait"]] = True
    m[:, IDX["remote_fix"]] = op & ~rt
    m[:, IDX["technician"]] = op
    m[:, IDX["survey"]] = ~df["surveyed"].to_numpy(bool)
    m[:, IDX["check_in"]] = ~op & ~df["checked"].to_numpy(bool)
    m[:, IDX["goodwill_credit"]] = ~df["credited"].to_numpy(bool)
    m[:, IDX["upgrade_offer"]] = ~df["sold"].to_numpy(bool) & (df["offers"].to_numpy() < 2)
    return m


def design(cust_rows: pd.DataFrame, nodes: pd.DataFrame, action: np.ndarray) -> np.ndarray:
    return np.column_stack([cust_rows[CUSTOMER_FEATURES].to_numpy(float), node_features(nodes),
                            np.eye(A)[action]])


def fit_q(log: pd.DataFrame, customers: pd.DataFrame, rounds: int = HORIZON, gamma: float = GAMMA,
          verbose: bool = False):
    """Fitted Q iteration. Round k's targets use round k-1's model (frozen). Returns the model."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    log = log.reset_index(drop=True)
    cust = customers.loc[log["customer_id"]].reset_index(drop=True)
    X = design(cust, log, log["action"].map(IDX).to_numpy())
    has_next = (log["customer_id"].shift(-1) == log["customer_id"]).to_numpy()
    nxt = log.iloc[np.where(has_next, np.arange(len(log)) + 1, 0)].reset_index(drop=True)
    cnext = customers.loc[nxt["customer_id"]].reset_index(drop=True)
    mask = allowed_array(nxt)
    r = log["euros"].to_numpy() + gamma * log["end_euros"].to_numpy()
    model = None
    for k in range(rounds):
        y = r.copy()
        if model is not None:
            qn = np.column_stack([model.predict(design(cnext, nxt, np.full(len(nxt), a)))
                                  for a in range(A)])
            y += gamma * np.where(has_next, np.where(mask, qn, -np.inf).max(1), 0.0)
        model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=40,
                                              random_state=k).fit(X, y)
        if verbose:
            print("round", k + 1, "done", flush=True)
    return model


def fit_value_model(log: pd.DataFrame, customers: pd.DataFrame, target: str = "return",
                    gamma: float = GAMMA):
    """A one-step model learned from the log, as a team would build it without sequence learning.

    target="immediate": this week's euros (a greedy response model).
    target="return": the euros observed from this week to the end of the journey and beyond, under
    the policy that wrote the log (a lifetime-value model conditioned on this week's treatment).
    Choosing the best treatment with it is one step of policy improvement on today's policy;
    fitted Q iteration keeps improving until the end of the journey."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    log = log.reset_index(drop=True)
    cust = customers.loc[log["customer_id"]].reset_index(drop=True)
    X = design(cust, log, log["action"].map(IDX).to_numpy())
    r = log["euros"].to_numpy() + gamma * log["end_euros"].to_numpy()
    if target == "immediate":
        y = log["euros"].to_numpy()
    else:
        # return-to-go: y_i = r_i + gamma * y_(i+1) within a journey (rows are in week order)
        t = log["t"].to_numpy()
        discounted = pd.Series(gamma ** t * r)
        later = discounted[::-1].groupby(log["customer_id"].to_numpy()[::-1], sort=False).cumsum()[::-1]
        y = later.to_numpy() / gamma ** t
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=40,
                                         random_state=0).fit(X, y)


def q_policy(model):
    """Choose the allowed treatment with the highest predicted value. Cached per node and group of
    customers: the choice depends on the node, not on the path that led to it."""
    cache = {}

    def policy(node, ctx, w):
        key = (node, id(ctx))
        if key not in cache:
            nodes = pd.DataFrame([node.__dict__] * ctx.n)
            cust = ctx.customers.reset_index(drop=True)
            q = np.full((ctx.n, A), -np.inf)
            for a in allowed(node):
                q[:, a] = model.predict(design(cust, nodes, np.full(ctx.n, a)))
            cache[key] = (q.argmax(1), ctx)   # keep ctx alive so its id is not reused
        return cache[key][0]

    return policy


# --- reading a policy: the journeys it produces for one customer --------------------------------
def journey_paths(customer: pd.DataFrame, policy, min_prob: float = 0.03,
                  horizon: int = HORIZON) -> pd.DataFrame:
    """The journeys a policy produces for one customer (a one-row DataFrame), most likely first.

    One row per path: the treatment of each week with what DemoTel observed, the chance of that
    path if the customer stays, and the chance the customer is still with DemoTel at its end.
    The mass w carries P(path and still a customer); prob carries P(path | still a customer)."""
    ctx = Context(customer)
    rows = []

    def walk(node, w, steps, prob):
        if node.t == horizon:
            rows.append(dict(zip([f"week {i}" for i in range(horizon)], steps),
                             probability=prob, still_customer=float(w.sum()) / prob))
            return
        a = int(policy(node, ctx, w)[0])
        outs = branches(node, a, w, ctx)
        for nxt, wb, _ in outs:
            p_branch = float(wb.sum()) / float(w.sum()) * prob if w.sum() > 0 else 0.0
            if p_branch < min_prob:
                continue
            label = ACTIONS.index[a] + (f" ({_label(node, nxt, a)})" if _label(node, nxt, a)
                                        and ACTIONS.index[a] != "technician" else "")
            wn, _ = week(nxt, wb, ctx)
            walk(replace(nxt, t=node.t + 1), wn, steps + [label], p_branch)

    walk(Node(), ctx.start, [], 1.0)
    df = pd.DataFrame(rows).sort_values("probability", ascending=False).reset_index(drop=True)
    return df


def best_rule(customers: pd.DataFrame, values: np.ndarray | None = None, family=None):
    """The best rule a team could write: a plan from the family, possibly different in each of up to
    four segments (two splits at the median of a risk score, the fee or data use). Chosen with
    knowledge of every plan's true value, so it flatters the rules. Returns (value per customer
    on average, description)."""
    import itertools
    family = family or rule_family()
    if values is None:
        values = np.column_stack([solve(customers, pol)[0] for _, pol in family])
    feats = {"P(major)": customers["p_major"].to_numpy(), "P(detractor)": customers["p_detractor"].to_numpy(),
             "fee": customers["monthly_fee"].to_numpy(), "data use": customers["data_gb"].to_numpy()}
    splits = {k: v > np.median(v) for k, v in feats.items()}

    def leaf(m):
        return (values[m].sum(0).max(), family[values[m].sum(0).argmax()][0]) if m.any() else (0.0, None)

    best = (-np.inf, None)
    for root in splits:
        for left, right in itertools.product([None, *splits], repeat=2):
            total, desc = 0.0, []
            for side, child, name in [(splits[root], right, f"{root} high"), (~splits[root], left, f"{root} low")]:
                parts = [(side, name)] if child is None else [
                    (side & splits[child], f"{name}, {child} high"), (side & ~splits[child], f"{name}, {child} low")]
                for m, label in parts:
                    v, plan = leaf(m)
                    total += v
                    desc.append((label, plan))
            if total > best[0]:
                best = (total, desc)
    return best[0] / len(customers), best[1], values
