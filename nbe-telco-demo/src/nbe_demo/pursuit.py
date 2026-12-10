"""Case 2, journey 2: gentle pursuit with a reach budget.

A digital DemoTel customer rarely talks to the company. DemoTel would like to sell them a faster
plan, but every message spends some of the customer's attention: tired customers open less, and a
customer annoyed by an offer they did not want may switch the channel off for good. Reach is a
stock: spend it, protect it, or grow it.

Hidden from DemoTel:
* interest in the upgrade (high, low);
* the channel the customer actually reads (app, email, or none of them).
DemoTel sees two noisy signals of the second: app sessions in the last 30 days and opens of the
last 10 emails. Every parameter is invented.

Each week DemoTel chooses one treatment: wait, useful content by app or email (a usage insight, a
tip), an upgrade offer by app or email, or a call. What DemoTel observes: whether a message was
opened, whether an offer was accepted, whether the customer opted out of a channel.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from . import generator as g

INTEREST = ["high", "low"]
READS = ["app", "email", "none"]
CHANNELS = ["app", "email"]
HORIZON, GAMMA = 5, 0.99

ACTIONS = pd.DataFrame(
    [
        ("wait", "none", "none", 0.0),
        ("content_app", "app", "value", 0.05),
        ("content_email", "email", "value", 0.05),
        ("offer_app", "app", "commercial", 0.05),
        ("offer_email", "email", "commercial", 0.05),
        ("call", "call", "commercial", 4.0),
    ],
    columns=["action", "channel", "content", "cost"],
).set_index("action")
A = len(ACTIONS)
IDX = {a: i for i, a in enumerate(ACTIONS.index)}

ACTION_MESSAGES = {
    "wait": "Nothing this week.",
    "content_app": "App notification: 'You used 38 GB this month, more than 9 in 10 customers. "
                   "Here is how to see which apps use the most.'",
    "content_email": "Email: 'Three settings that make your home Wi-Fi faster, in two minutes.'",
    "offer_app": "App notification: 'Get a faster plan for 10 EUR more per month. Tap to switch.'",
    "offer_email": "Email: 'Upgrade to a faster plan for 10 EUR more per month.'",
    "call": "Call: 'We noticed you use a lot of data. Would a faster plan for 10 EUR more help?'",
}

# --- money -----------------------------------------------------------------------------------
UPGRADE_VALUE = 12 * 10.0 * g.MARGIN - 15.0      # 39 EUR, as in journey 1
REACH_VALUE = 15.0          # value of an open channel the customer reads, over the next year
REACH_OTHER = 2.0           # an open channel they do not read
FUTURE_SALE = 0.5           # share of the upgrade still won later from an interested, reachable customer

# --- behaviour ---------------------------------------------------------------------------------
OPEN = {"app": np.array([0.55, 0.06, 0.03]),     # P(open) by the channel the customer reads
        "email": np.array([0.08, 0.45, 0.03])}
FATIGUE = 0.75              # opens x 0.75 per commercial contact already made
ACCEPT = np.array([0.30, 0.03])                  # accepts an opened offer, by interest
WARM_BOOST = 0.6            # acceptance x (1 + 0.6 per useful message opened, up to 2)
OPT_OUT = np.array([0.02, 0.12])                 # opts out after refusing an opened offer
OPT_OUT_GROWTH = 0.5        # x (1 + 0.5 per commercial contact already made)
ANSWER = 0.6                # answers a call
CALL_ACCEPT = np.array([0.40, 0.04])
CAP = 3                     # at most 3 commercial contacts (offers and calls) in the journey

# --- signals of the channel the customer reads ---------------------------------------------------
READS_PRIOR = np.array([0.45, 0.30, 0.25])
APP_SESSIONS = np.array([9.0, 2.0, 1.0])         # Poisson mean, last 30 days
EMAIL_OPEN_RATE = np.array([0.10, 0.50, 0.04])   # of the last 10 emails


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def interest_prior(customers: pd.DataFrame) -> np.ndarray:
    """P(high interest): heavy data users want a faster plan."""
    return sigmoid(-1.0 + 0.05 * (customers["data_gb"].to_numpy(float) - 30))


def make_customers(n: int, seed: int = 0) -> pd.DataFrame:
    """Digital customers with their hidden interest and channel; only the simulator reads them."""
    df = g.make_customers(n, seed)
    rng = np.random.default_rng([5, seed])
    high = rng.random(n) < interest_prior(df)
    reads = (rng.random(n)[:, None] > np.cumsum(READS_PRIOR)[None, :]).sum(1)
    df["hidden_interest"] = np.where(high, "high", "low")
    df["hidden_reads"] = np.array(READS)[reads]
    df["app_sessions_30d"] = rng.poisson(APP_SESSIONS[reads])
    df["email_opens_10"] = rng.binomial(10, EMAIL_OPEN_RATE[reads])
    return add_beliefs(df)


def add_beliefs(df: pd.DataFrame) -> pd.DataFrame:
    """DemoTel's belief: Bayes' rule on data use, app sessions and email opens."""
    from scipy.stats import binom, poisson
    df = df.copy()
    s = df["app_sessions_30d"].to_numpy()[:, None]
    e = df["email_opens_10"].to_numpy()[:, None]
    like = poisson.pmf(s, APP_SESSIONS[None, :]) * binom.pmf(e, 10, EMAIL_OPEN_RATE[None, :])
    post = READS_PRIOR[None, :] * like
    post /= post.sum(1, keepdims=True)
    for k, r in enumerate(READS):
        df[f"p_reads_{r}"] = post[:, k].round(4)
    df["p_interest_high"] = interest_prior(df).round(4)
    return df


def example_customers() -> pd.DataFrame:
    """Four digital customers DemoTel would like to upgrade."""
    df = pd.DataFrame(
        [
            # name,   segment, fee, tenure, svc, data, dev, compl, app, sessions, email opens
            ("Ines",   "mid",  45.0, 40, 2, 70.0, 20, 0, True, 12, 1),
            ("Joao",   "mid",  45.0, 70, 2, 60.0, 30, 0, False, 1, 6),
            ("Lara",   "high", 75.0, 25, 3, 55.0, 15, 0, True, 2, 1),
            ("Marco",  "low",  25.0, 90, 1, 20.0, 40, 1, True, 4, 3),
        ],
        columns=["name", "segment", "monthly_fee", "tenure_months", "n_services", "data_gb",
                 "device_age_months", "complaints_90d", "app_active", "app_sessions_30d", "email_opens_10"],
    ).set_index("name")
    return add_beliefs(g.add_derived(df))


# --- what DemoTel knows ------------------------------------------------------------------------
@dataclass(frozen=True)
class Node:
    t: int = 0
    perm_app: bool = True
    perm_email: bool = True
    commercial: int = 0           # offers and calls made
    warm: int = 0                 # useful messages opened (up to 2)
    seen_app: bool = False        # an app message was opened
    seen_email: bool = False
    silent: int = 0               # messages sent and not opened
    called: bool = False
    sold: bool = False


def perm(node, c):
    return node.perm_app if c == "app" else node.perm_email


def allowed(node: Node) -> list[int]:
    acts = [IDX["wait"]]
    for c in CHANNELS:
        if perm(node, c):
            acts.append(IDX[f"content_{c}"])
            if node.commercial < CAP:
                acts.append(IDX[f"offer_{c}"])
    if not node.called and node.commercial < CAP:
        acts.append(IDX["call"])
    return acts


class Context:
    def __init__(self, customers: pd.DataFrame):
        self.customers = customers
        self.n = len(customers)
        reads = customers[[f"p_reads_{r}" for r in READS]].to_numpy(float)
        reads = reads / reads.sum(1, keepdims=True)
        hi = customers["p_interest_high"].to_numpy(float)
        # mass over (interest, reads)
        self.start = np.stack([hi, 1 - hi], 1)[:, :, None] * reads[:, None, :]


def _open_prob(node, c):
    return OPEN[c] * FATIGUE ** node.commercial          # (reads,)


def branches(node: Node, a: int, w: np.ndarray, ctx: Context):
    """Outcomes of treatment a: list of (next_node, mass, euros). Mass is (N, interest, reads)."""
    name = ACTIONS.index[a]
    cost = ACTIONS["cost"].iloc[a] * w.sum((1, 2))
    if name == "wait":
        return [(node, w, -cost)]
    if name.startswith("content_"):
        c = name.split("_")[1]
        po = _open_prob(node, c)[None, None, :]
        seen = {"seen_app": True} if c == "app" else {"seen_email": True}
        return [(replace(node, warm=min(node.warm + 1, 2), **seen), w * po, -cost),
                (replace(node, silent=node.silent + 1), w * (1 - po), 0 * cost)]
    if name.startswith("offer_"):
        c = name.split("_")[1]
        po = _open_prob(node, c)[None, None, :]
        acc = (ACCEPT * (1 + WARM_BOOST * node.warm))[None, :, None]
        opt = (OPT_OUT * (1 + OPT_OUT_GROWTH * node.commercial))[None, :, None]
        seen = {"seen_app": True} if c == "app" else {"seen_email": True}
        nxt = replace(node, commercial=node.commercial + 1)
        yes = w * po * acc
        refused = w * po * (1 - acc)
        out = [(replace(nxt, sold=True, **seen), yes, UPGRADE_VALUE * yes.sum((1, 2)) - cost),
               (replace(nxt, **seen), refused * (1 - opt), 0 * cost),
               (replace(nxt, **seen, **{f"perm_{c}": False}), refused * opt, 0 * cost),
               (replace(nxt, silent=node.silent + 1), w * (1 - po), 0 * cost)]
        return out
    if name == "call":
        acc = CALL_ACCEPT[None, :, None]
        nxt = replace(node, commercial=node.commercial + 1, called=True)
        yes = w * ANSWER * acc
        return [(replace(nxt, sold=True), yes, UPGRADE_VALUE * yes.sum((1, 2)) - cost),
                (nxt, w * ANSWER * (1 - acc), 0 * cost),
                (replace(nxt, silent=node.silent + 1), w * (1 - ANSWER), 0 * cost)]
    raise ValueError(name)


def end_value(node: Node, w: np.ndarray, ctx: Context):
    """Value after the journey: open channels the customer reads, and a later sale to an
    interested customer DemoTel can still reach."""
    reads = w.sum(1)                                   # (N, reads)
    reach = np.zeros(ctx.n)
    for k, c in enumerate(CHANNELS):
        if perm(node, c):
            v = np.full(3, REACH_OTHER)
            v[k] = REACH_VALUE
            reach += reads @ v
    later = 0.0
    if not node.sold:
        reachable = np.array([node.perm_app, node.perm_email, False], float)
        later = FUTURE_SALE * UPGRADE_VALUE * (w[:, 0, :] @ reachable)
    return reach + later


# --- exact dynamic programming over the belief tree ---------------------------------------------
def _value(node, w, ctx, policy, horizon, gamma, root_q=None):
    if node.t == horizon or node.sold:
        return end_value(node, w, ctx)
    acts = allowed(node)
    q = np.full((ctx.n, A), -np.inf)
    if policy is None:
        todo = {a: None for a in acts}
    else:
        choice = np.asarray(policy(node, ctx, w))
        if choice.ndim == 2:                       # a policy that returns probabilities
            todo = {a: choice[:, a] for a in acts if choice[:, a].any()}
        else:
            todo = {a: choice == a for a in acts if (choice == a).any()}
    for a, mask in todo.items():
        wa = w if mask is None else w * mask[:, None, None]
        total = np.zeros(ctx.n)
        for nxt, wb, euros in branches(node, a, wa, ctx):
            total += euros
            if not wb.any():
                continue
            total += gamma * _value(replace(nxt, t=node.t + 1), wb, ctx, policy, horizon, gamma)
        q[:, a] = total
    if root_q is not None:
        root_q[:] = q
    if policy is None:
        return q.max(1)
    return np.where(np.isfinite(q), q, 0).sum(1)


def solve(customers: pd.DataFrame, policy=None, horizon=HORIZON, gamma=GAMMA, chunk=2000):
    """Exact expected euros per customer of the optimal policy (policy=None) or of a policy."""
    V, Q0 = [], []
    for s in range(0, len(customers), chunk):
        ctx = Context(customers.iloc[s:s + chunk])
        q0 = np.zeros((ctx.n, A))
        V.append(_value(Node(), ctx.start, ctx, policy, horizon, gamma, root_q=q0))
        Q0.append(q0)
    return np.concatenate(V), np.concatenate(Q0)


def optimal_policy(node, ctx, w):
    q = np.full((ctx.n, A), -np.inf)
    for a in allowed(node):
        total = np.zeros(ctx.n)
        for nxt, wb, euros in branches(node, a, w, ctx):
            total += euros
            total += GAMMA * _value(replace(nxt, t=node.t + 1), wb, ctx, None, HORIZON, GAMMA)
        q[:, a] = total
    return q.argmax(1)


# --- policies ----------------------------------------------------------------------------------
def _const(ctx, name):
    return np.full(ctx.n, IDX[name])


def _signal_channel(ctx):
    """The channel a simple rule would pick from the signals: app if 5+ sessions, else email."""
    return np.where(ctx.customers["app_sessions_30d"].to_numpy() >= 5, "app", "email")


def today_policy(node, ctx, w):
    """Calendar campaign: offer by email, then by app push, then email again; a telesales call
    for customers who have not bought by week 3."""
    plan = {0: "offer_email", 1: "offer_app", 2: "offer_email", 3: "call"}
    name = plan.get(node.t, "wait")
    if name in [ACTIONS.index[a] for a in allowed(node)]:
        return _const(ctx, name)
    return _const(ctx, "wait")


def expert_policy(node, ctx, w):
    """Good hand-written rules: one useful message first, in the channel the app-session signal
    suggests (app if 4+ sessions); after two unopened messages try the other channel; once the
    customer opens something, offer in that channel (at most two offers); one call if nothing was
    ever opened."""
    return _EXPERT(node, ctx, w)


def never_policy(node, ctx, w):
    return _const(ctx, "wait")


def _one_step(node, ctx, w, with_end):
    q = np.full((ctx.n, A), -np.inf)
    for a in allowed(node):
        total = np.zeros(ctx.n)
        for nxt, wb, euros in branches(node, a, w, ctx):
            total += euros
            if with_end:
                total += GAMMA * end_value(nxt, wb, ctx)
        q[:, a] = total
    return q.argmax(1)


def greedy_policy(node, ctx, w):
    """This week's euros only."""
    return _one_step(node, ctx, w, with_end=False)


def clv_policy(node, ctx, w):
    """This week's euros plus the customer's value (reach and later sale) if the journey ended now."""
    return _one_step(node, ctx, w, with_end=True)


# --- a family of hand-written plans ------------------------------------------------------------
CHANNEL_RULES = ["app", "email", 2, 4, 6, 9]    # always app, always email, or app if sessions >= k
FIRSTS = [("offer", 0), ("content", 1), ("content", 2)]   # open with an offer, or with 1-2 useful messages
SWITCHES = [1, 2, None]     # move to the other channel after 1 or 2 unopened messages, or never
CALLS = ["never", "after_silence", "week_3"]
MAX_OFFERS = [1, 2, 3]


def plan_policy(channel_rule, first, warm_needed, switch, call, max_offers):
    """A hand-written plan. The primary channel comes from the app-session signal; once the customer
    opens something, stay in that channel."""

    def policy(node, ctx, w):
        if channel_rule in CHANNELS:
            primary = np.full(ctx.n, channel_rule)
        else:
            primary = np.where(ctx.customers["app_sessions_30d"].to_numpy() >= channel_rule, "app", "email")
        offers = node.commercial - node.called
        can_offer = offers < max_offers and node.commercial < CAP
        out = np.full(ctx.n, IDX["wait"])
        for c in CHANNELS:
            m = primary == c
            if not m.any():
                continue
            other = "email" if c == "app" else "app"
            if node.seen_app or node.seen_email:
                ch = c if (node.seen_app if c == "app" else node.seen_email) else other
                if not perm(node, ch):
                    ch = other if perm(node, other) else None
                if ch is None:
                    pick = "wait"
                elif node.warm < warm_needed:
                    pick = f"content_{ch}"
                else:
                    pick = f"offer_{ch}" if can_offer else "wait"
            else:
                silent_call = call == "after_silence" and node.silent >= 2
                if (silent_call or (call == "week_3" and node.t == 3)) and not node.called and node.commercial < CAP:
                    pick = "call"
                else:
                    ch = c if switch is None or node.silent < switch else other
                    if not perm(node, ch):
                        ch = other if perm(node, other) else None
                    if ch is None:
                        pick = "wait"
                    elif first == "content":
                        pick = f"content_{ch}"
                    else:
                        pick = f"offer_{ch}" if can_offer else "wait"
            out[m] = IDX[pick]
        ok = set(allowed(node))
        return np.where(np.isin(out, list(ok)), out, IDX["wait"])

    return policy


def rule_family():
    import itertools
    out = []
    for ch, (first, warm), sw, call, mo in itertools.product(CHANNEL_RULES, FIRSTS, SWITCHES, CALLS, MAX_OFFERS):
        out.append(((ch, first, warm, sw, call, mo), plan_policy(ch, first, warm, sw, call, mo)))
    return out


def upgrade_audience(customers: pd.DataFrame) -> np.ndarray:
    """Who the campaign is for: heavy data users (40 GB or more a month)."""
    return (customers["data_gb"] >= 40).to_numpy()


def make_audience(n: int, seed: int = 0) -> pd.DataFrame:
    df = make_customers(5 * n, seed)
    df = df[upgrade_audience(df)].iloc[:n]
    assert len(df) == n, "population too small"
    return df


def best_rule(customers: pd.DataFrame, values: np.ndarray | None = None, family=None, baseline=None):
    """The best plan a team could write, possibly different in each of up to four segments (two
    splits at the median of a signal). Chosen knowing every plan's true value, so it flatters rules."""
    import itertools
    family = family or rule_family()
    if values is None:
        values = np.column_stack([solve(customers, pol)[0] for _, pol in family])
    feats = {"P(high interest)": customers["p_interest_high"].to_numpy(),
             "P(reads app)": customers["p_reads_app"].to_numpy(),
             "P(reads email)": customers["p_reads_email"].to_numpy(),
             "fee": customers["monthly_fee"].to_numpy()}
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


_EXPERT = plan_policy(4, "content", 1, 2, "after_silence", 2)


# --- the log DemoTel learns from ---------------------------------------------------------------
def experiment_policy(node, ctx, w, epsilon=0.3):
    """The good rules, with 30% of the weekly treatments drawn at random among the allowed ones.
    Returns probabilities, so the log records propensities."""
    probs = np.zeros((ctx.n, A))
    acts = allowed(node)
    probs[:, acts] = epsilon / len(acts)
    probs[np.arange(ctx.n), expert_policy(node, ctx, w)] += 1 - epsilon
    return probs


def _label(node, nxt, a):
    name = ACTIONS.index[a]
    if name == "wait":
        return ""
    if name == "call":
        return "bought" if nxt.sold else ("no answer" if nxt.silent > node.silent else "declined")
    if nxt.silent > node.silent:
        return "not opened"
    if name.startswith("content"):
        return "opened"
    if nxt.sold:
        return "bought"
    c = name.split("_")[1]
    return "opted out" if perm(node, c) and not perm(nxt, c) else "refused"


def simulate_journeys(customers: pd.DataFrame, policy, seed: int = 0, horizon: int = HORIZON,
                      gamma: float = GAMMA) -> pd.DataFrame:
    """One row per week and customer. The policy sees only what DemoTel knows. The last row of each
    customer carries end_euros, the value after the journey (reach, later sale).

    Vectorised: each week, customers in the same journey state are treated as one group, so the
    policy and the outcome model run once per state, not once per customer.
    """
    rng = np.random.default_rng([6, seed])
    n = len(customers)
    truth = np.zeros((n, 2, 3))
    truth[np.arange(n), (customers["hidden_interest"] == "low").to_numpy().astype(int),
          customers["hidden_reads"].map(READS.index).to_numpy()] = 1
    w = Context(customers).start.copy()
    nodes = [Node()] * n
    active = np.ones(n, bool)
    cost = ACTIONS["cost"].to_numpy()
    parts = []
    for t in range(horizon):
        groups: dict[Node, list[int]] = {}
        for i in np.flatnonzero(active):
            groups.setdefault(nodes[i], []).append(i)
        for node, ids in groups.items():
            ids = np.array(ids)
            ctx = Context(customers.iloc[ids])
            out = np.asarray(policy(node, ctx, w[ids]))
            probs = out.astype(float) if out.ndim == 2 else np.eye(A)[out.astype(int)]
            probs = probs / probs.sum(1, keepdims=True)
            a = np.minimum((rng.random(len(ids))[:, None] > np.cumsum(probs, 1)).sum(1), A - 1)
            for act in np.unique(a):
                pos = np.flatnonzero(a == act)
                m = ids[pos]
                sub = Context(customers.iloc[m])
                outs = branches(node, act, truth[m], sub)
                pb = np.stack([o[1].sum((1, 2)) for o in outs], 1)
                pb = pb / pb.sum(1, keepdims=True)
                b = np.minimum((rng.random(len(m))[:, None] > np.cumsum(pb, 1)).sum(1), len(outs) - 1)
                outs_w = branches(node, act, w[m], sub)
                for k, (nxt, _, _) in enumerate(outs):
                    sel = b == k
                    if not sel.any():
                        continue
                    who = m[sel]
                    w[who] = outs_w[k][1][sel]
                    parts.append(pd.DataFrame({
                        "pos": who, "customer_id": customers.index[who], **{f: getattr(node, f) for f in NODE_FIELDS},
                        "action": ACTIONS.index[act], "propensity": probs[pos[sel], act],
                        "outcome": _label(node, nxt, act), "euros": -cost[act] + UPGRADE_VALUE * nxt.sold}))
                    nxt_t = replace(nxt, t=t + 1)
                    for i in who:
                        nodes[i] = nxt_t
                    if nxt.sold:
                        active[who] = False
    log = pd.concat(parts, ignore_index=True).sort_values(["pos", "t"], kind="stable").reset_index(drop=True)
    # the value after the journey, on each customer's last row
    end = np.zeros(n)
    finals: dict[Node, list[int]] = {}
    for i, nd in enumerate(nodes):
        finals.setdefault(nd, []).append(i)
    for nd, ids in finals.items():
        ids = np.array(ids)
        end[ids] = end_value(nd, truth[ids], Context(customers.iloc[ids]))
    last = ~log["pos"].duplicated(keep="last")
    log["end_euros"] = 0.0
    log.loc[last, "end_euros"] = end[log.loc[last, "pos"].to_numpy()]
    log = log.drop(columns="pos")
    log["discounted"] = gamma ** log["t"] * log["euros"] + gamma ** (log["t"] + 1) * log["end_euros"]
    return log


NODE_FIELDS = list(Node.__dataclass_fields__)


# --- learning from the log ---------------------------------------------------------------------
CUSTOMER_FEATURES = ["monthly_fee", "tenure_months", "data_gb", "device_age_months", "app_active",
                     "app_sessions_30d", "email_opens_10",
                     "p_reads_app", "p_reads_email", "p_reads_none", "p_interest_high"]
NODE_FEATURES = ["t", "perm_app", "perm_email", "commercial", "warm", "seen_app", "seen_email",
                 "silent", "called", "sold"]


def allowed_array(df: pd.DataFrame) -> np.ndarray:
    m = np.zeros((len(df), A), bool)
    room = df["commercial"].to_numpy() < CAP
    m[:, IDX["wait"]] = True
    for c in CHANNELS:
        p = df[f"perm_{c}"].to_numpy(bool)
        m[:, IDX[f"content_{c}"]] = p
        m[:, IDX[f"offer_{c}"]] = p & room
    m[:, IDX["call"]] = ~df["called"].to_numpy(bool) & room
    return m


def design(cust_rows: pd.DataFrame, nodes: pd.DataFrame, action: np.ndarray) -> np.ndarray:
    return np.column_stack([cust_rows[CUSTOMER_FEATURES].to_numpy(float),
                            nodes[NODE_FEATURES].to_numpy(float), np.eye(A)[action]])


def _returns(log, gamma):
    """r: this week's euros plus the discounted value after the journey if it ended here."""
    return log["euros"].to_numpy() + gamma * log["end_euros"].to_numpy()


def fit_q(log: pd.DataFrame, customers: pd.DataFrame, rounds: int = HORIZON, gamma: float = GAMMA):
    """Fitted Q iteration, as in journey 1."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    log = log.reset_index(drop=True)
    cust = customers.loc[log["customer_id"]].reset_index(drop=True)
    X = design(cust, log, log["action"].map(IDX).to_numpy())
    has_next = (log["customer_id"].shift(-1) == log["customer_id"]).to_numpy()
    nxt = log.iloc[np.where(has_next, np.arange(len(log)) + 1, 0)].reset_index(drop=True)
    cnext = customers.loc[nxt["customer_id"]].reset_index(drop=True)
    mask = allowed_array(nxt)
    r = _returns(log, gamma)
    model = None
    for k in range(rounds):
        y = r.copy()
        if model is not None:
            qn = np.column_stack([model.predict(design(cnext, nxt, np.full(len(nxt), a))) for a in range(A)])
            y += gamma * np.where(has_next, np.where(mask, qn, -np.inf).max(1), 0.0)
        model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=40,
                                              random_state=k).fit(X, y)
    return model


def fit_value_model(log: pd.DataFrame, customers: pd.DataFrame, target: str = "return",
                    gamma: float = GAMMA):
    """A one-step model learned from the log, as in journey 1: this week's euros ("immediate"), or
    the return from this week on under the policy that wrote the log ("return")."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    log = log.reset_index(drop=True)
    cust = customers.loc[log["customer_id"]].reset_index(drop=True)
    X = design(cust, log, log["action"].map(IDX).to_numpy())
    r = _returns(log, gamma)
    if target == "immediate":
        y = log["euros"].to_numpy()
    else:
        # y_i = euros_i + gamma * y_(i+1) within a journey, ending with r on its last row; the
        # log's "discounted" column holds the same sum, discounted to week 0
        later = log["discounted"][::-1].groupby(log["customer_id"][::-1], sort=False).cumsum()[::-1]
        y = later.to_numpy() / gamma ** log["t"].to_numpy()
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=40,
                                         random_state=0).fit(X, y)


def q_policy(model):
    """The allowed treatment with the highest predicted value, cached per node."""
    cache = {}

    def policy(node, ctx, w):
        key = (node, id(ctx))
        if key not in cache:
            nodes = pd.DataFrame([node.__dict__] * ctx.n)
            cust = ctx.customers.reset_index(drop=True)
            q = np.full((ctx.n, A), -np.inf)
            for a in allowed(node):
                q[:, a] = model.predict(design(cust, nodes, np.full(ctx.n, a)))
            cache[key] = (q.argmax(1), ctx)
        return cache[key][0]

    return policy


def learning_curve(test: pd.DataFrame, sizes, seeds: int = 3, policy=None, verbose: bool = True):
    """Learn from logs of several sizes, several times each, and grade every learned policy exactly.

    Each run draws its own training customers and its own log under the logging policy (default:
    experiment_policy), fits fitted Q and the learned one-step model, and computes the exact value
    added on the test customers. Returns one row per (size, seed, method), plus the models and the
    log of the first run of the largest size, for diagnostics."""
    import time
    policy = policy or experiment_policy
    never = solve(test, never_policy)[0]
    rows, keep = [], {}
    for k, n in enumerate(sizes):
        for s in range(seeds):
            t0 = time.time()
            train = make_audience(n, seed=100 + k + 1000 * s)
            train.index = train.index + 10_000_000 * (1 + k + 100 * s)      # distinct customer ids per log
            log = simulate_journeys(train, policy, seed=200 + k + 1000 * s)
            fits = {"fitted Q": fit_q(log, train), "learned one-step + value": fit_value_model(log, train, "return")}
            for name, model in fits.items():
                added = (solve(test, q_policy(model))[0] - never).mean()
                rows.append(dict(journeys=n, seed=s, method=name, added=added))
            if s == 0 and n == max(sizes):
                keep = dict(models=fits, log=log)
            if verbose:
                print(f"{n:>9,} journeys, run {s + 1} of {seeds}: {time.time() - t0:.0f}s")
    return pd.DataFrame(rows), keep


# --- what a policy does to reach --------------------------------------------------------------
METRICS = ["bought", "opted_out", "keeps_read_channel", "engaged", "contacts", "commercial_contacts"]


def _terminal_metrics(node, w):
    m = np.zeros((w.shape[0], len(METRICS)))
    mass = w.sum((1, 2))
    reads = w.sum(1)
    m[:, 0] = mass * node.sold
    m[:, 1] = mass * (not (node.perm_app and node.perm_email))
    m[:, 2] = reads[:, 0] * node.perm_app + reads[:, 1] * node.perm_email
    m[:, 3] = mass * (node.seen_app or node.seen_email)
    return m


def _walk(node, w, ctx, policy, horizon, gamma):
    if node.t == horizon or node.sold:
        return end_value(node, w, ctx), _terminal_metrics(node, w)
    acts = allowed(node)
    if policy is None:
        todo = {a: None for a in acts}
    else:
        choice = np.asarray(policy(node, ctx, w))
        todo = ({a: choice[:, a] for a in acts if choice[:, a].any()} if choice.ndim == 2
                else {a: choice == a for a in acts if (choice == a).any()})
    q = np.full((ctx.n, A), -np.inf)
    M = np.zeros((ctx.n, A, len(METRICS)))
    for a, mask in todo.items():
        wa = w if mask is None else w * (mask[:, None, None] if mask.dtype != bool else mask[:, None, None])
        total, met = np.zeros(ctx.n), np.zeros((ctx.n, len(METRICS)))
        if a != IDX["wait"]:
            met[:, 4] += wa.sum((1, 2))
            met[:, 5] += wa.sum((1, 2)) * (ACTIONS["content"].iloc[a] == "commercial")
        for nxt, wb, euros in branches(node, a, wa, ctx):
            total += euros
            if not wb.any():
                continue
            v, mm = _walk(replace(nxt, t=node.t + 1), wb, ctx, policy, horizon, gamma)
            total += gamma * v
            met += mm
        q[:, a], M[:, a] = total, met
    if policy is None:
        best = q.argmax(1)
        return q[np.arange(ctx.n), best], M[np.arange(ctx.n), best]
    return np.where(np.isfinite(q), q, 0).sum(1), M.sum(1)


def journey_metrics(customers: pd.DataFrame, policy=None, horizon=HORIZON, gamma=GAMMA) -> pd.Series:
    """Exact averages per customer for a policy (or the optimum): value, P(bought), P(opted out of
    a channel), P(the channel they read is still open), P(opened something), contacts made."""
    ctx = Context(customers)
    v, m = _walk(Node(), ctx.start, ctx, policy, horizon, gamma)
    reads_any = ctx.start[:, :, :2].sum((1, 2))
    out = dict(value=v.mean(), **{k: m[:, i].mean() for i, k in enumerate(METRICS)})
    out["keeps_read_channel"] = m[:, 2].sum() / reads_any.sum()
    return pd.Series(out)
