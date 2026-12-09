"""Case 2: the event log of the customers' lived journeys.

DemoTel's systems each record their own events: care calls, store visits, field service, logistics,
the NBE campaign engine, retention. Nobody records the customer's journey: it has to be mined from
these events (see journeys.py).

This module simulates six months of events for a population of customers. Four flaws are
**planted** in DemoTel's processes and in its NBE, with known effects, so that the journeys mined
from the log can be checked against the truth:

* ``no_stock_check``: care sends a customer with a broken router to a store without checking the
  store's stock. Without stock, the customer comes back to care and the router is shipped.
* ``no_proactive_rebooking``: when a technician misses a visit, nobody tells the customer; the
  customer has to call to book again.
* ``sell_during_fault``: NBE keeps selling while a fault is open. Its propensity score reads a care
  call about the internet as interest in a faster plan, and sends an upgrade offer the next day; the
  calendar campaign does not pause either. Few are accepted, and a refused offer can turn into a complaint.
  Fixed, NBE holds sales while a fault is open and sends one offer a week after the fix.
* ``ignore_coverage_signal``: customers who say on the call that their Wi-Fi does not reach some rooms
  get advice, not a solution. NBE could offer a mesh extender, but it does not read the call.

Switch a flaw off and run the same seed again to get the true effect of fixing it.

One more setting is not a flaw: ``drift_retention_call`` (off by default) makes NBE call customers whose
usage drops and offer them a discount. It looks like an obvious fix for a real pattern; whether it
pays is for an experiment to say (part 10).

Settings can differ by customer (``overrides``), so an experiment can give a change to a random half.
Every parameter is invented for teaching.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import generator as g

DAYS = 182
START = pd.Timestamp("2026-01-05")
FLAWS = {"no_stock_check": True, "no_proactive_rebooking": True,
         "sell_during_fault": True, "ignore_coverage_signal": True}
OPTIONS = {"drift_retention_call": False}

# which system writes each activity (the analyst sees this, as a column of the log)
SYSTEM = {
    "care_call": "care", "remote_reset": "care", "care_advice": "care", "store_referral": "care",
    "bill_explained": "care", "complaint": "care",
    "store_visit": "store", "store_no_stock": "store", "router_swap": "store",
    "router_shipped": "logistics", "router_delivered": "logistics",
    "technician_booked": "field", "technician_visit": "field", "technician_no_show": "field",
    "visit_rebooked": "field",
    "offer_sent": "nbe", "offer_opened": "nbe", "offer_accepted": "nbe",
    "mesh_offer": "nbe", "mesh_accepted": "nbe", "apology_sent": "nbe",
    "mesh_installed": "field", "fault_fixed": "network", "usage_drop": "network",
    "retention_call": "nbe", "discount_accepted": "nbe",
    "cancel_call": "retention", "retention_offer": "retention", "retention_saved": "retention",
    "churn": "retention",
}

# --- money (EUR) ---------------------------------------------------------------------------------
COST = {"care_call": 6.0, "remote_reset": 2.0, "router_swap": 5.0, "router_shipped": 8.0,
        "technician_visit": 50.0, "retention_saved": 60.0, "offer_sent": 0.05, "mesh_offer": 4.0,
        "apology_sent": 0.05, "retention_call": 4.0, "discount_accepted": 30.0}
UPGRADE_VALUE = 39.0          # an accepted upgrade, as in journeys 1 and 2
MESH_VALUE = 40.0             # margin on a mesh extender, installed
CUSTOMER_VALUE = 12 * 45.0 * g.MARGIN   # a year of an average customer's margin, lost at churn

# --- faults ----------------------------------------------------------------------------------------
FAULT_RATE = 0.12 / DAYS      # about 12% of customers have a fault in six months
FAULT_KINDS = ["settings", "router", "line", "coverage"]
KIND_PROB = np.array([0.35, 0.25, 0.25, 0.15])
RESET_FIXES = {"settings": 0.85, "router": 0.0, "line": 0.0, "coverage": 0.0}
COVERAGE_MENTION = {"settings": 0.05, "router": 0.05, "line": 0.05, "coverage": 0.75}
N_STORES = 12
STORE_STOCK = np.round(np.linspace(0.35, 0.90, N_STORES), 2)   # P(router in stock), by store
STORE_DELAY_P = 0.3           # days until the store visit: 1 + geometric(0.3), about 4 days
NO_SHOW = 0.20                # the technician misses the visit
CALLS_AFTER_NO_SHOW = 0.9     # the customer calls the next day to rebook
COVERAGE_RECALL = 0.6         # a coverage customer calls again, 3 to 8 days later (up to 3 times)
COVERAGE_GIVE_UP = 30         # days after the first call when a coverage fault stops mattering
MESH_ACCEPT = 0.5

# --- cancellations ----------------------------------------------------------------------------------
CANCEL_OPEN = 0.004           # per open day, times (1 + 0.6 repeat calls + 2 complaints) x (1 + frustration)
REPEAT_HARM, COMPLAINT_HARM = 0.6, 2.0
CANCEL_AFTER = 0.0015         # per day for 90 days after the fault, times the same harm terms
CANCEL_BASE = 0.00012         # per day, everyone
USAGE_DROP_RATE = 0.05 / DAYS
USAGE_DROP_CHURN = 10.0       # the base cancel rate is x 10 after a drop in usage
DRIFT_ANSWER, DRIFT_ACCEPT = 0.6, 0.5   # the retention call after a drop: answered, discount accepted (EUR 30)
DRIFT_DISCOUNT_EFFECT = 0.6   # the cancel rate after a drop is x 0.6 for those who accept
SAVE_RATE = 0.5

# --- NBE calendar campaign -------------------------------------------------------------------------
CAMPAIGN_GB = 30              # eligible: 30 GB a month or more
CAMPAIGN_EVERY = 14           # an offer every two weeks, on Mondays, until accepted
CAMPAIGN_MAX = 6
SCORE_GB = 20                 # the propensity score fires after an internet care call above 20 GB
OPEN_RATE = {True: 0.45, False: 0.25}          # by app_active
ACCEPT_OPENED = 0.10          # x 1.5 above 40 GB
ACCEPT_DURING_FAULT = 0.2     # acceptance x 0.2 while a fault is open
COMPLAINT_AFTER_REFUSAL = 0.2  # a refused offer, opened during an open fault
COMPLAINT_REPEAT = 0.05       # each repeat care call


@dataclass
class World:
    customers: pd.DataFrame
    log: pd.DataFrame          # what DemoTel's systems recorded
    faults: pd.DataFrame       # the truth about each fault, never in the log
    flaws: dict


class _Customer:
    """Collects one customer's events; stops writing after churn."""

    def __init__(self, cid, row, rng, flaws):
        self.cid, self.row, self.rng, self.flaws = cid, row, rng, flaws
        self.ev: list[tuple] = []
        self.churn_day = np.inf
        self.base_cancel = np.inf      # the day of a cancel call unrelated to faults
        self.complaints = 0

    def background(self, day):
        """The cancel call unrelated to faults, once its day has come."""
        if day >= self.base_cancel:
            d, self.base_cancel = self.base_cancel, np.inf
            self.cancel(np.floor(d), 1.0)

    def add(self, day, activity, **attrs):
        if day < self.churn_day and day < DAYS:
            self.ev.append((self.cid, float(day), activity, attrs))
            return True
        return False

    def cancel(self, day, rate, u=None):
        """Daily cancel hazard: a cancel call, a retention offer, then saved or gone.

        u: two uniforms for this day (cancel, save), drawn in advance so that a fix that changes the
        path changes churn only through the hazard (common random numbers).
        """
        u = self.rng.random(2) if u is None else u
        if day >= self.churn_day or u[0] >= rate:
            return False
        self.add(day + 0.50, "cancel_call")
        self.add(day + 0.51, "retention_offer")
        if u[1] < SAVE_RATE:
            self.add(day + 0.52, "retention_saved")
            return False
        self.add(day + 0.52, "churn")
        self.churn_day = day + 0.52
        return True


def _offer(c: _Customer, day: float, during_fault: bool, trigger: str = "calendar") -> tuple[bool, bool]:
    """One upgrade offer. Returns (accepted, complaint)."""
    channel = "app" if c.row.app_active else "email"
    if not c.add(day + 0.40, "offer_sent", channel=channel, trigger=trigger):
        return False, False
    if c.rng.random() >= OPEN_RATE[bool(c.row.app_active)]:
        return False, False
    c.add(day + 0.41, "offer_opened", channel=channel)
    p = ACCEPT_OPENED * (1.5 if c.row.data_gb > 40 else 1.0) * (ACCEPT_DURING_FAULT if during_fault else 1.0)
    if c.rng.random() < p:
        c.add(day + 0.42, "offer_accepted", channel=channel)
        return True, False
    if during_fault and c.rng.random() < COMPLAINT_AFTER_REFUSAL:
        c.add(day + 0.45, "complaint", topic="sales during fault")
        return False, True
    return False, False


def _fault(c: _Customer, fid: int, start: float, kind: str, offers: list[float], sold: list[bool]) -> dict:
    """Simulate one fault journey, day by day, with the calendar offers that land inside it."""
    rng, flaws, row = c.rng, c.flaws, c.row
    report = start + rng.geometric(0.6) - 1 + rng.uniform(0.375, 0.80)   # mostly the same or next day, 9:00 to 19:00
    frustration = float(np.clip(rng.normal(0.4, 0.15), 0, 1))
    mention = rng.random() < COVERAGE_MENTION[kind]
    daily_u = rng.random((DAYS + 140, 2))            # cancel and save draws, by calendar day
    truth = dict(fault_id=fid, customer_id=c.cid, kind=kind, start=start, report=report,
                 store=int(row.store), stock=None, no_show=False, coverage_mention=mention,
                 offers_during=0, held=0, fixed=np.nan, repeat_calls=0, complaints=0, churned=False)
    queue: list[tuple[float, int, str, dict]] = []
    seq = [0]

    def at(day, what, **kw):
        seq[0] += 1
        heapq.heappush(queue, (day, seq[0], what, kw))

    at(report + 0.30, "first_call")
    open_ = True
    calls = 0
    day = report
    last = report + 45
    while day <= last and open_:
        # scheduled events of the day
        while queue and queue[0][0] < day + 1:
            t, _, what, kw = heapq.heappop(queue)
            if t >= c.churn_day:
                queue.clear()
                break
            if what in ("first_call", "repeat_call"):
                calls += 1
                c.add(t, "care_call", topic="internet", coverage_mention=bool(mention) and calls == 1,
                      frustration=round(min(1.0, frustration + 0.1 * (calls - 1)), 2))
                if what == "repeat_call":
                    truth["repeat_calls"] += 1
                    if rng.random() < COMPLAINT_REPEAT:
                        c.add(t + 0.02, "complaint", topic="repeat contact")
                        truth["complaints"] += 1
                if what == "first_call":
                    c.add(t + 0.01, "remote_reset")
                    if row.data_gb >= SCORE_GB:
                        if flaws["sell_during_fault"]:
                            at(np.floor(t) + 1.0, "score_offer")
                        else:
                            truth["held"] += 1           # the guardrail holds the offer until the fix
                    if rng.random() < RESET_FIXES[kind]:
                        at(t + 0.02, "fixed")
                    elif kind in ("router", "settings"):
                        at(t + 0.02, "router_path")
                    elif kind == "line":
                        at(t + 0.02, "book_technician")
                    else:
                        c.add(t + 0.02, "care_advice", topic="coverage")
                        if mention and not flaws["ignore_coverage_signal"]:
                            at(np.floor(t) + 1.42, "mesh_offer")
                        elif rng.random() < COVERAGE_RECALL:
                            at(np.floor(t) + rng.integers(3, 9) + rng.uniform(0.375, 0.80), "repeat_call", coverage=True)
                elif kw.get("coverage"):
                    c.add(t + 0.01, "care_advice", topic="coverage")
                    if calls < 3 and rng.random() < COVERAGE_RECALL:
                        at(np.floor(t) + rng.integers(3, 9) + rng.uniform(0.375, 0.80), "repeat_call", coverage=True)
                elif kw.get("after") == "no_stock":
                    c.add(t + 0.01, "router_shipped")
                    at(np.floor(t) + 2.55, "delivered")
                elif kw.get("after") == "no_show":
                    at(t + 0.01, "book_technician", rebook=True)
            elif what == "router_path":
                in_stock = rng.random() < STORE_STOCK[int(row.store)]
                truth["stock"] = bool(in_stock)
                if in_stock or flaws["no_stock_check"]:
                    c.add(t, "store_referral", store=int(row.store))
                    at(np.floor(t) + rng.geometric(STORE_DELAY_P) + 0.60, "store_visit", in_stock=in_stock)
                else:
                    c.add(t, "router_shipped")
                    at(np.floor(t) + 2.55, "delivered")
            elif what == "store_visit":
                c.add(t, "store_visit", store=int(row.store))
                if kw["in_stock"]:
                    c.add(t + 0.01, "router_swap", store=int(row.store))
                    at(t + 0.02, "fixed")
                else:
                    c.add(t + 0.01, "store_no_stock", store=int(row.store))
                    at(np.floor(t) + rng.integers(0, 2) + 0.75, "repeat_call", after="no_stock")
            elif what == "delivered":
                c.add(t, "router_delivered")
                at(t + 0.01, "fixed")
            elif what == "book_technician":
                visit = t + rng.integers(1, 3) if kw.get("rebook") else t + rng.integers(2, 5)
                c.add(t + 0.01, "technician_booked")
                at(np.floor(visit) + 0.40, "technician")
            elif what == "technician":
                if not truth["no_show"] and rng.random() < NO_SHOW:
                    truth["no_show"] = True
                    c.add(t, "technician_no_show")
                    if flaws["no_proactive_rebooking"]:
                        if rng.random() < CALLS_AFTER_NO_SHOW:
                            at(np.floor(t) + 1.35, "repeat_call", after="no_show")
                        else:
                            at(np.floor(t) + 4.35, "repeat_call", after="no_show")
                    else:
                        c.add(t + 0.20, "apology_sent")
                        c.add(t + 0.21, "visit_rebooked")
                        at(np.floor(t) + 1.40, "technician")
                else:
                    c.add(t, "technician_visit")
                    at(t + 0.02, "fixed")
            elif what == "score_offer":
                if not sold[0]:
                    truth["offers_during"] += 1
                    acc, comp = _offer(c, t, during_fault=True, trigger="score")
                    sold[0] = sold[0] or acc
                    truth["complaints"] += comp
            elif what == "mesh_offer":
                c.add(t, "mesh_offer")
                if rng.random() < MESH_ACCEPT:
                    c.add(t + 0.01, "mesh_accepted")
                    at(np.floor(t) + 3.40, "mesh_install")
                elif rng.random() < COVERAGE_RECALL:
                    at(np.floor(t) + rng.integers(3, 9) + rng.uniform(0.375, 0.80), "repeat_call", coverage=True)
            elif what == "mesh_install":
                c.add(t, "mesh_installed")
                at(t + 0.01, "fixed")
            elif what == "fixed":
                c.add(t, "fault_fixed")
                truth["fixed"] = t
                # a score offer already triggered by the call still goes out, after the fix
                for tq, _, wq, _ in queue:
                    if wq == "score_offer" and not sold[0]:
                        acc, _ = _offer(c, tq, during_fault=False, trigger="score")
                        sold[0] = sold[0] or acc
                open_ = False
                queue.clear()
                break
        if not open_ or day >= c.churn_day:
            break
        # calendar offers that land on this open day
        for k, od in enumerate(offers):
            if day <= od < day + 1 and not sold[0]:
                if flaws["sell_during_fault"]:
                    truth["offers_during"] += 1
                    acc, comp = _offer(c, od, during_fault=True)
                    sold[0] = sold[0] or acc
                    truth["complaints"] += comp
                else:
                    truth["held"] += 1
                offers[k] = -1.0                        # used, or held back
        # coverage faults stop mattering after a while: the customer lives with it
        if kind == "coverage" and day >= report + COVERAGE_GIVE_UP and not queue:
            break
        c.background(day)
        harm = (1 + REPEAT_HARM * truth["repeat_calls"] + COMPLAINT_HARM * truth["complaints"]) * (1 + frustration)
        if day >= c.churn_day or c.cancel(day, CANCEL_OPEN * harm, daily_u[int(day)]):
            truth["churned"] = True
            break
        if not queue and kind != "coverage":
            break
        day += 1
    end = truth["fixed"] if open_ is False else day
    # harm lingers for 90 days after the fault
    harm = (1 + REPEAT_HARM * truth["repeat_calls"] + COMPLAINT_HARM * truth["complaints"]) * (1 + frustration)
    harm *= 1 + 0.05 * max(0.0, (end - report) - 1)
    if not truth["churned"]:
        for d in range(int(np.ceil(end)) + 1, int(end) + 91):
            c.background(d)
            if d >= c.churn_day or c.cancel(d, CANCEL_AFTER * harm / 3, daily_u[d]):
                truth["churned"] = True
                break
    truth["end"] = end
    return truth


def simulate(n: int = 20_000, seed: int = 0, flaws: dict | None = None,
             overrides: list[tuple[dict, np.ndarray]] | None = None) -> World:
    """Six months of DemoTel's event log for n customers.

    The same seed gives the same customers, faults and random draws whatever the flaws, so the
    difference between two runs is the effect of the flaws (common random numbers).

    flaws: settings for everyone (flaws and options). overrides: (settings, mask) pairs; customers
    where the mask is True get those settings on top, as in an experiment's treatment group.
    """
    flaws = {**FLAWS, **OPTIONS, **(flaws or {})}
    overrides = overrides or []
    customers = g.make_customers(n, seed)
    rng0 = np.random.default_rng([7, seed])
    customers["store"] = rng0.integers(0, N_STORES, n)
    rows, truths = [], []
    fid = 0
    for i, row in enumerate(customers.itertuples()):
        own = {**flaws}
        for changes, mask in overrides:
            if mask[i]:
                own.update(changes)
        c = _Customer(i, row, np.random.default_rng([8, seed, i]), own)
        # draws in a fixed order, so that flaws do not shift them
        n_faults = c.rng.poisson(FAULT_RATE * DAYS)
        fault_days = np.sort(c.rng.uniform(0, DAYS - 10, n_faults))
        kinds = c.rng.choice(FAULT_KINDS, n_faults, p=KIND_PROB)
        c.base_cancel = c.rng.exponential(1 / CANCEL_BASE)
        drop_day = c.rng.exponential(1 / USAGE_DROP_RATE)
        billing_day = c.rng.uniform(0, DAYS) if c.rng.random() < 0.06 else np.inf
        first_monday = 7 * c.rng.integers(0, 2)
        eligible = row.data_gb >= CAMPAIGN_GB
        offers = [float(first_monday + CAMPAIGN_EVERY * k) for k in range(CAMPAIGN_MAX)] if eligible else []
        fault_rng = [np.random.default_rng([9, seed, i, k]) for k in range(n_faults)]

        if drop_day < DAYS:
            c.add(drop_day, "usage_drop")
            wait = c.rng.exponential(1 / (CANCEL_BASE * USAGE_DROP_CHURN))
            if own["drift_retention_call"]:
                u = np.random.default_rng([10, seed, i]).random(2)
                call = np.floor(drop_day) + 1.45
                if c.add(call, "retention_call") and u[0] < DRIFT_ANSWER and u[1] < DRIFT_ACCEPT:
                    c.add(call + 0.01, "discount_accepted")
                    wait /= DRIFT_DISCOUNT_EFFECT
            c.base_cancel = min(c.base_cancel, drop_day + wait)
        if billing_day < DAYS:
            c.add(billing_day, "care_call", topic="billing")
            c.add(billing_day + 0.01, "bill_explained")
        sold = [False]
        busy_until = -1.0
        agenda = [(d, 0, "fault", k) for k, d in enumerate(fault_days)] + [(d, 1, "offer", -1) for d in offers]
        heapq.heapify(agenda)
        while agenda:
            d, _, what, k = heapq.heappop(agenda)
            if d >= c.churn_day:
                break
            c.background(d)
            if d >= c.churn_day:
                break
            if what == "offer":
                if d in offers and not sold[0] and d > busy_until:
                    acc, _ = _offer(c, d, during_fault=False)
                    sold[0] = sold[0] or acc
            elif d > busy_until:
                fid += 1
                saved_rng, c.rng = c.rng, fault_rng[k]
                pending = [o for o in offers if o >= d]
                t = _fault(c, fid, d, kinds[k], pending, sold)
                c.rng = saved_rng
                busy_until = t["end"] + 0.99
                # offers the fault used or held back are gone; the rest stay on the calendar
                offers = [o for o in offers if o < t["report"] or o > busy_until]
                if t["held"] and not sold[0] and not t["churned"]:
                    later = float(np.ceil(t["end"]) + 7)
                    offers.append(later)
                    heapq.heappush(agenda, (later, 1, "offer", -1))
                truths.append(t)
        if c.base_cancel < DAYS:
            c.background(c.base_cancel)
        rows.extend(e for e in c.ev if e[1] <= c.churn_day)   # events written before the churn was known

    log = pd.DataFrame(rows, columns=["customer_id", "day", "activity", "attrs"])
    attrs = pd.json_normalize(log.pop("attrs").tolist())
    log = pd.concat([log, attrs], axis=1).sort_values(["customer_id", "day"], kind="stable").reset_index(drop=True)
    log.insert(2, "time", START + pd.to_timedelta(log["day"], unit="D").dt.round("min"))
    log.insert(3, "system", log["activity"].map(SYSTEM))
    log["cost"] = log["activity"].map(COST).fillna(0.0)
    faults = pd.DataFrame(truths)
    return World(customers, log, faults, flaws)


def to_pm4py(log: pd.DataFrame, case: str = "journey_id") -> pd.DataFrame:
    """The log with the column names PM4Py expects, to use its miners and viewers."""
    return log.rename(columns={case: "case:concept:name", "activity": "concept:name", "time": "time:timestamp"})


def value_per_customer(world: World) -> pd.Series:
    """Euros per customer over the six months: sales minus costs minus a year of margin at churn."""
    log = world.log
    sales = (log["activity"].eq("offer_accepted") * UPGRADE_VALUE + log["activity"].eq("mesh_installed") * MESH_VALUE)
    churn = log["activity"].eq("churn") * CUSTOMER_VALUE
    euros = (sales - log["cost"] - churn).groupby(log["customer_id"]).sum()
    return euros.reindex(range(len(world.customers)), fill_value=0.0)
