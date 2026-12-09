"""Mining customer journeys from DemoTel's event log.

A journey is an episode of the relationship seen from the customer's side: it starts with a
trigger, has a goal, and ends with an outcome or a timeout. The log only has events, written by
different systems; this module cuts them into journeys, groups journeys into variants (the same
sequence of activities), and lays NBE's own contacts over them.

The rules below use only what is in the log, as an analyst would. They are simple on purpose:
process mining tools (for example PM4Py, see events.to_pm4py) offer richer discovery and
conformance checks on the same table.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# activities that belong to a fault journey once it is open
FAULT_ACTS = {"remote_reset", "care_advice", "store_referral", "store_visit", "store_no_stock", "router_swap",
              "router_shipped", "router_delivered", "technician_booked", "technician_visit", "technician_no_show",
              "visit_rebooked", "apology_sent", "mesh_offer", "mesh_accepted", "mesh_installed", "fault_fixed"}
SALES_ACTS = {"offer_sent", "offer_opened", "offer_accepted"}
SHARED_ACTS = {"complaint", "cancel_call", "retention_offer", "retention_saved", "churn"}

# what starts each kind of journey, and its trigger type (the four triggers of the deck)
JOURNEY_TYPES = pd.DataFrame(
    [
        ("fault", "a care call about the internet", "customer event", "the fault is fixed", 21),
        ("billing", "a care call about a bill", "customer event", "the bill is explained", 1),
        ("drift", "usage drops by half", "customer behaviour", "60 days pass", 60),
        ("sales", "an offer from the propensity score or the calendar", "company propensity", "a sale", 28),
        ("cancel", "a cancel call outside any other journey", "customer event", "saved or gone", 1),
    ],
    columns=["journey", "starts with", "trigger type", "goal", "timeout_days"],
).set_index("journey")
TIMEOUT = JOURNEY_TYPES["timeout_days"].to_dict()
TRIGGER = JOURNEY_TYPES["trigger type"].to_dict()
SHARED_PRIORITY = ["fault", "drift", "sales"]     # shared events go to the first open journey


def _kind(row) -> str | None:
    a = row.activity
    if a == "care_call":
        return "fault" if row.topic == "internet" else "billing"
    if a == "bill_explained":
        return "billing"
    if a in FAULT_ACTS:
        return "fault"
    if a in SALES_ACTS:
        return "sales"
    if a in ("usage_drop", "retention_call", "discount_accepted"):
        return "drift"
    return None   # shared


def cut(log: pd.DataFrame, horizon: float | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assign each event to a journey. Returns (log with journey_id and journey, journeys table).

    horizon: the day the log ends (by default its last event). A journey still within its timeout
    then is "open at the end of the log"; one past it ended by timeout.
    """
    log = log.sort_values(["customer_id", "day"], kind="stable").reset_index(drop=True)
    horizon = log["day"].max() if horizon is None else horizon
    jid = np.zeros(len(log), dtype=int)
    rows = []
    open_: dict[str, dict] = {}
    current = None
    n = 0

    def close(j, reason):
        rows.append(j | {"end_reason": reason})

    def close_at_end(j):
        k = j["journey"]
        limit = j["start"] + TIMEOUT[k] if k == "drift" else j["last"] + TIMEOUT[k]
        close(j, "timeout" if limit < horizon else "open at the end of the log")

    for i, r in enumerate(log.itertuples(index=False)):
        if r.customer_id != current:
            for j in open_.values():
                close_at_end(j)
            open_, current = {}, r.customer_id
        # time-outs
        for k in list(open_):
            j = open_[k]
            limit = j["start"] + TIMEOUT[k] if k == "drift" else j["last"] + TIMEOUT[k]
            if r.day > limit:
                close(open_.pop(k), "timeout")
        kind = _kind(r)
        if kind is None:
            kind = next((k for k in SHARED_PRIORITY if k in open_), "cancel")
        if kind not in open_:
            n += 1
            trig = (getattr(r, "trigger", None) if kind == "sales" else None)
            open_[kind] = dict(journey_id=n, customer_id=r.customer_id, journey=kind, start=r.day, last=r.day,
                               trigger=TRIGGER[kind],
                               started_by=trig if isinstance(trig, str) else r.activity)
        j = open_[kind]
        j["last"] = r.day
        jid[i] = j["journey_id"]
        # closing events
        end = {"fault_fixed": "fixed", "bill_explained": "done", "offer_accepted": "sold"}.get(r.activity)
        if kind == "cancel" and r.activity == "retention_saved":
            end = "saved"
        if end:
            close(open_.pop(kind), end)
        if r.activity == "churn":
            for k in list(open_):
                close(open_.pop(k), "churn")
    for j in open_.values():
        close_at_end(j)

    log = log.assign(journey_id=jid)
    journeys = pd.DataFrame(rows).rename(columns={"last": "end"}).set_index("journey_id").sort_index()
    log["journey"] = log["journey_id"].map(journeys["journey"])
    return log, _outcomes(log, journeys)


def _outcomes(log: pd.DataFrame, journeys: pd.DataFrame) -> pd.DataFrame:
    """Per journey: its variant and what it cost the customer and DemoTel."""
    g = log.groupby("journey_id")
    a = log["activity"]
    jid = log["journey_id"]
    out = journeys.copy()
    out["variant"] = g["activity"].agg(tuple)
    out["events"] = g.size()
    out["days"] = (out["end"] - out["start"]).round(2)
    out["contacts"] = a.eq("care_call").groupby(jid).sum().astype(int)
    out["complaints"] = a.eq("complaint").groupby(jid).sum().astype(int)
    new_system = (log["system"] != g["system"].shift()) & jid.eq(jid.shift())
    out["handoffs"] = new_system.groupby(jid).sum().astype(int)
    out["cost"] = g["cost"].sum().round(2)
    out["sold"] = a.isin(["offer_accepted", "mesh_installed"]).groupby(jid).any()
    churn_day = log.loc[log["activity"].eq("churn")].groupby("customer_id")["day"].min()
    cd = out["customer_id"].map(churn_day)
    out["churn_90d"] = (cd >= out["start"]) & (cd <= out["end"] + 90)
    return out


def variant_label(variant: tuple, short: dict | None = None) -> str:
    short = short or {}
    return " → ".join(short.get(a, a) for a in variant)


def variants(journeys: pd.DataFrame, kind: str = "fault", top: int | None = 12) -> pd.DataFrame:
    """Group the journeys of one kind by variant, with their outcomes."""
    j = journeys[journeys["journey"] == kind]
    out = j.groupby("variant").agg(
        journeys=("customer_id", "size"), fixed=("end_reason", lambda r: (r == "fixed").mean()),
        median_days=("days", "median"), contacts=("contacts", "mean"),
        complaints=("complaints", "mean"), cost=("cost", "mean"), churn_90d=("churn_90d", "mean"),
    ).sort_values("journeys", ascending=False)
    out.insert(1, "share", out["journeys"] / len(j))
    out.insert(0, "steps", [len(v) for v in out.index])
    return out.head(top) if top else out


def dfg(log: pd.DataFrame, kind: str = "fault") -> pd.DataFrame:
    """Directly-follows counts: how often activity b comes right after activity a, inside a journey."""
    e = log[log["journey"] == kind]
    by = e.groupby("journey_id")["activity"]
    pairs = pd.concat([
        pd.DataFrame({"from": "▶ start", "to": by.first().to_numpy()}),
        pd.DataFrame({"from": e["activity"].to_numpy(), "to": by.shift(-1).fillna("■ end").to_numpy()}),
    ])
    m = pd.crosstab(pairs["from"], pairs["to"])
    rows = ["▶ start"] + [a for a in _ACT_ORDER if a in m.index]
    cols = [a for a in _ACT_ORDER if a in m.columns] + ["■ end"]
    return m.reindex(index=rows, columns=cols, fill_value=0)


_ACT_ORDER = ["care_call", "remote_reset", "care_advice", "store_referral", "store_visit", "store_no_stock",
              "router_swap", "router_shipped", "router_delivered", "technician_booked", "technician_no_show",
              "apology_sent", "visit_rebooked", "technician_visit", "mesh_offer", "mesh_accepted", "mesh_installed",
              "offer_sent", "offer_opened", "offer_accepted", "complaint", "cancel_call", "retention_offer",
              "retention_saved", "churn", "fault_fixed"]


def overlay(log: pd.DataFrame, journeys: pd.DataFrame, inside: str = "fault", of: str = "sales") -> pd.DataFrame:
    """For each journey of kind `inside`, what journeys of kind `of` did while it was open."""
    base = journeys[journeys["journey"] == inside][["customer_id", "start", "end"]].reset_index()
    ev = log[log["journey"] == of][["customer_id", "day", "activity"]]
    m = base.merge(ev, on="customer_id")
    m = m[(m["day"] >= m["start"]) & (m["day"] <= m["end"])]
    counts = pd.crosstab(m["journey_id"], m["activity"])
    return counts.reindex(base["journey_id"], fill_value=0).rename_axis(None, axis=1)


PROMISES = {"store_referral": {"store_visit"}, "technician_booked": {"technician_visit", "technician_no_show"},
            "router_shipped": {"router_delivered"}, "mesh_accepted": {"mesh_installed"}}


def journey_state(log: pd.DataFrame, journeys: pd.DataFrame, day: float) -> pd.DataFrame:
    """The state of every journey open at `day`, built only from events before it.

    This is what NBE would read before deciding: the open journey and its goal, how long it has been
    open, where it is, handoffs and repeat calls, promises not yet kept, and NBE's own contacts.
    """
    open_j = journeys[(journeys["start"] <= day) & (journeys["end"] >= day)]
    past = log[log["journey_id"].isin(open_j.index) & (log["day"] <= day)]
    rows = []
    for jid, e in past.groupby("journey_id"):
        acts = list(e["activity"])
        pending = [p for p, done in PROMISES.items()
                   if p in acts and not any(d in acts[len(acts) - acts[::-1].index(p):] for d in done)]
        rows.append(dict(
            journey_id=jid, customer_id=int(e["customer_id"].iloc[0]), journey=open_j.loc[jid, "journey"],
            days_open=round(day - e["day"].iloc[0], 1), last_activity=acts[-1],
            care_calls=acts.count("care_call"), handoffs=int((e["system"] != e["system"].shift()).sum() - 1),
            promises_pending=", ".join(pending) or "-",
            coverage_mention=bool(e.get("coverage_mention", pd.Series(dtype=object)).fillna(False).astype(bool).any()),
        ))
    st = pd.DataFrame(rows).set_index("journey_id")
    sales = log[(log["journey"] == "sales") & (log["day"] <= day) & (log["day"] > day - 28)]
    st["nbe_offers_28d"] = st["customer_id"].map(sales[sales["activity"] == "offer_sent"].groupby("customer_id").size()).fillna(0).astype(int)
    return st
