"""A scripted improvement agent between the journeys and NBE.

It does what the deck's improvement loop describes, with every rule written down:

1. **mine** the event log with four generic detectors (loops back to care, NBE contacts inside other
   journeys, journeys that end unresolved, journeys nobody reacts to);
2. **propose** a change for each finding from a playbook: a ticket to a process owner, or a diff to
   the NBE spec, with its trigger, primary metric, guardrails and stop rule fixed in advance;
3. after people approve, **run** the experiments in the next period, each on a random half of the
   customers, layered (independent assignments);
4. **evaluate** each experiment on the customers its trigger selects, and recommend promote or roll back.

It is scripted on purpose: a language-model agent would write the diagnosis and the cards in words,
but the steps, the evidence and the decisions should be this explicit. The agent sees only the event
log and the customer table, never the simulator's flaws; the notebook scores it against them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import events as ev, journeys as jm, spec as sp

MIN_SUPPORT = 30         # journeys, for a pattern to count
Z_FINDING = 4.0          # a mined difference this many standard errors from zero


def _euros(J):
    return -J["cost"] - J["churn_90d"] * ev.CUSTOMER_VALUE


# --- 1. mine -------------------------------------------------------------------------------------------
def find_loops(log, J, n_customers):
    """Activities after which the customer has to call care again."""
    F = J[J["journey"] == "fault"]
    e = log[log["journey"] == "fault"]
    prev = e.groupby("journey_id")["activity"].shift(1)
    first = ~e["journey_id"].duplicated()
    repeat = e[(e["activity"] == "care_call") & ~first].assign(before=prev)
    ref = F[(F["contacts"] == 1) & (F["end_reason"] == "fixed")]
    rows = []
    for act, grp in repeat.groupby("before"):
        ids = set(grp["journey_id"])
        if len(ids) < MIN_SUPPORT:
            continue
        loop = F.loc[sorted(ids)]
        rows.append(dict(
            detector="loop", key=act, journeys=len(ids),
            summary=f"{len(ids)} fault journeys ({len(ids) / len(F):.0%}) come back to care after '{act}'",
            evidence=(f"{loop['contacts'].mean():.1f} care calls and {loop['days'].mean():.1f} days per journey, against "
                      f"{ref['contacts'].mean():.1f} and {ref['days'].mean():.1f} when one call fixes it; churn within 90 days "
                      f"{loop['churn_90d'].mean():.0%} against {ref['churn_90d'].mean():.0%}"),
            naive_eur=len(ids) * (_euros(ref).mean() - _euros(loop).mean()) / n_customers,
            ids=ids))
    return rows


def find_overlaps(log, J, n_customers):
    """NBE's offers inside fault journeys: do they work, and do they hurt?"""
    F = J[J["journey"] == "fault"]
    offers = log[log["activity"] == "offer_sent"][["customer_id", "day", "journey_id"]]
    spans = F.reset_index()[["journey_id", "customer_id", "start", "end"]].rename(columns={"journey_id": "fault_id"})
    m = offers.merge(spans, on="customer_id")
    m = m[(m["day"] >= m["start"]) & (m["day"] <= m["end"])]
    if len(m) < MIN_SUPPORT:
        return []
    acc = log[log["activity"] == "offer_accepted"]
    acc_key = set(zip(acc["customer_id"], (acc["day"] - 0.02).round(2)))
    accepted = offers.apply(lambda r: (r["customer_id"], round(r["day"], 2)) in acc_key, axis=1)
    inside = offers.set_index(["customer_id", "day"]).index.isin(m.set_index(["customer_id", "day"]).index)
    rate_in, rate_out = accepted[inside].mean(), accepted[~inside].mean()
    # complaints in a fault journey that come right after an NBE event in the customer's log
    by_cust = log.sort_values(["customer_id", "day"])
    prev_sys = by_cust.groupby("customer_id")["system"].shift(1)
    after_nbe = by_cust[(by_cust["activity"] == "complaint") & (prev_sys == "nbe") & (by_cust["journey"] == "fault")]
    ids = set(m["fault_id"])
    with_offer, without = F.loc[sorted(ids)], F.drop(index=list(ids))
    if rate_in >= 0.5 * rate_out:
        return []
    return [dict(
        detector="overlap", key="sales",
        journeys=len(ids),
        summary=f"{len(ids)} fault journeys ({len(ids) / len(F):.0%}) receive an upgrade offer while the fault is open",
        evidence=(f"offers inside a fault are accepted {rate_in:.1%} of the time, outside {rate_out:.1%}; "
                  f"{len(after_nbe)} complaints in fault journeys come right after an NBE contact"),
        naive_eur=len(ids) * (_euros(without).mean() - _euros(with_offer).mean()) / n_customers,
        ids=ids)]


def find_unresolved(log, J, customers, n_customers):
    """Attributes, known at the first call, that separate fault journeys left unresolved."""
    F = J[(J["journey"] == "fault") & (J["end_reason"] != "open at the end of the log")]
    first = (log[log["activity"].eq("care_call") & log["journey"].eq("fault")]
             .groupby("journey_id").first().reindex(F.index))
    cust = customers.loc[F["customer_id"]].set_index(F.index)
    candidates = {"call: coverage_mention": first["coverage_mention"].astype("boolean").fillna(False).astype(bool),
                  "call: frustration above 0.5": first["frustration"] > 0.5}
    for col in customers.columns:
        x = cust[col]
        if pd.api.types.is_bool_dtype(x):
            candidates[f"customer: {col}"] = x
        elif not pd.api.types.is_numeric_dtype(x):
            for level in x.unique():
                candidates[f"customer: {col} = {level}"] = x == level
        elif x.nunique() > 2:
            candidates[f"customer: {col} above median"] = x > x.median()
    unresolved = F["end_reason"] != "fixed"
    fixed = F[~unresolved]
    rows = []
    for name, a in candidates.items():
        a = a.astype(bool)
        n1, n0 = a.sum(), (~a).sum()
        if n1 < MIN_SUPPORT or n0 < MIN_SUPPORT:
            continue
        p1, p0 = unresolved[a].mean(), unresolved[~a].mean()
        p = unresolved.mean()
        z = (p1 - p0) / np.sqrt(p * (1 - p) * (1 / n1 + 1 / n0))
        if z < Z_FINDING or p1 < 2 * p0:
            continue
        hit = F[a & unresolved]
        rows.append(dict(
            detector="unresolved", key=name.split(": ")[1],
            journeys=len(hit),
            summary=f"fault journeys with '{name}' end unresolved {p1:.0%} of the time, against {p0:.0%}",
            evidence=(f"{len(hit)} unresolved journeys; {hit['contacts'].mean():.1f} care calls each; churn within 90 days "
                      f"{hit['churn_90d'].mean():.0%} against {fixed['churn_90d'].mean():.0%} for fixed journeys (z = {z:.1f})"),
            naive_eur=len(hit) * (_euros(fixed).mean() - _euros(hit).mean()) / n_customers,
            ids=set(hit.index)))
    return rows


def find_neglected(log, J, n_customers):
    """Journeys with high churn in which nobody acts on the journey itself."""
    rows = []
    churned = set(log.loc[log["activity"] == "churn", "customer_id"])
    churn_0 = len(churned) / n_customers
    for kind in ("drift",):
        K = J[J["journey"] == kind]
        if len(K) < MIN_SUPPORT:
            continue
        churn_k = K["churn_90d"].mean()
        acted = log[(log["journey"] == kind) & log["system"].isin(["nbe", "care"])]["journey_id"].nunique() / len(K)
        if churn_k < 2 * churn_0 or acted > 0.1:
            continue
        rows.append(dict(
            detector="neglected", key=kind, journeys=len(K),
            summary=f"{len(K)} customers enter a '{kind}' journey; churn {churn_k:.0%} against {churn_0:.0%} for all customers",
            evidence=f"in {acted:.0%} of these journeys NBE or care does anything about it",
            naive_eur=len(K) * (churn_k - churn_0) * ev.CUSTOMER_VALUE / n_customers,
            ids=set(K.index)))
    return rows


def mine(log: pd.DataFrame, customers: pd.DataFrame):
    """Cut the log, run the detectors, and merge findings about the same journeys.

    Returns (cut log, journeys, findings). A finding whose journeys are mostly another finding's is merged
    into it; unresolved journeys explain loops better than the loops explain themselves, so they come first.
    """
    cut_log, J = jm.cut(log)
    n = len(customers)
    raw = (find_unresolved(cut_log, J, customers, n) + find_overlaps(cut_log, J, n)
           + find_loops(cut_log, J, n) + find_neglected(cut_log, J, n))
    kept = []
    for f in raw:
        # about the same journeys: most of f's journeys are in k, and k is not a much broader pattern
        host = next((k for k in kept if len(f["ids"] & k["ids"]) > 0.5 * len(f["ids"])
                     and len(k["ids"]) <= 2 * len(f["ids"])), None)
        f["merged_into"] = host["id"] if host else ""
        f["id"] = f"F{len(kept) + 1}" if host is None else f"{host['id']}-{f['key']}"
        if host is None:
            kept.append(f)
        else:
            host["evidence"] += f"; also: {f['summary']}"
    findings = pd.DataFrame(raw).set_index("id")
    return cut_log, J, findings


# --- 2. propose ------------------------------------------------------------------------------------------
# The playbook: what the agent proposes for each kind of finding. Written by people, reviewed like code.
PLAYBOOK = {
    ("loop", "store_no_stock"): dict(
        title="Check the store's stock before a referral; ship if there is none",
        route="ticket to the process owner", owner="care operations", risk="a process fix outside NBE",
        spec_ops=[], process_ops=[("set", "care.stock_check_before_referral", True)],
        trigger="fault", primary=("care_calls", -1), secondary=["days_open"]),
    ("loop", "technician_no_show"): dict(
        title="After a missed visit, apologise and offer a new slot the same day",
        route="NBE config, content approved", owner="NBE owner with field service",
        risk="a new action with an existing executor",
        spec_ops=[("set", "actions.apology_and_rebook", {
            "channel": "sms", "cost_eur": 0.05, "executor": "field service booking queue",
            "eligible_when": "technician_no_show in the open fault journey"})], process_ops=[],
        trigger="technician_booked", primary=("care_calls", -1), secondary=["days_open"]),
    ("overlap", "sales"): dict(
        title="Hold sales while a fault is open; one offer a week after the fix",
        route="NBE config", owner="NBE owner", risk="a guardrail or a priority",
        spec_ops=[("append", "journeys.fault.blocks", "sales"),
                  ("set", "policy.after_fault", "one upgrade offer 7 days after the fix")], process_ops=[],
        trigger="fault", primary=("complaints", -1), secondary=["upgrades"]),
    ("unresolved", "coverage_mention"): dict(
        title="Read the coverage signal in the call and offer a mesh extender",
        route="NBE config after data checks, content approved", owner="NBE owner",
        risk="a new state variable and a new action",
        spec_ops=[("set", "state.coverage_mention", {"from": "transcript score of the first care call"}),
                  ("set", "actions.mesh_offer", {"channel": "outbound call", "cost_eur": 4, "executor": "care callback queue",
                                                 "eligible_when": "journey == fault and coverage_mention"})],
        process_ops=[], trigger="coverage_mention", primary=("fixed_share", +1), secondary=["days_open"]),
    ("neglected", "drift"): dict(
        title="Call customers whose usage drops, with a retention discount",
        route="NBE config, content approved", owner="NBE owner", risk="a new action with an existing executor",
        spec_ops=[("set", "actions.retention_call", {"channel": "outbound call", "cost_eur": 4,
                                                     "offer": "EUR 5 off a month for 6 months",
                                                     "eligible_when": "a drift journey opens"})], process_ops=[],
        trigger="drift", primary=("churn", -1), secondary=["cancel_calls"]),
}
GUARDRAILS = ["complaints", "cancel_calls", "value"]
STOP_RULE = "at day 91: stop if a guardrail is worse than control by more than 3 standard errors"


def propose(findings: pd.DataFrame) -> pd.DataFrame:
    """One card per kept finding: the change, the route, and the test, fixed before it runs."""
    cards = []
    for fid, f in findings[findings["merged_into"] == ""].iterrows():
        play = PLAYBOOK.get((f["detector"], f["key"]))
        if play is None:
            cards.append(dict(card=f"P{len(cards) + 1}", finding=fid, title=f"Investigate: {f['summary']}",
                              route="people: investigate", testable=False))
            continue
        cards.append(dict(card=f"P{len(cards) + 1}", finding=fid, **play, testable=True,
                          summary=f["summary"], evidence=f["evidence"], naive_eur=f["naive_eur"],
                          guardrails=GUARDRAILS, stop_rule=STOP_RULE,
                          assignment="customer, 50/50 at random, independent of other tests"))
    return pd.DataFrame(cards).set_index("card")


def changes(card, spec: dict, process: dict) -> dict:
    """The simulator settings a card changes, against the current spec and process settings."""
    base = sp.settings(spec, process)
    new = sp.settings(sp.apply(spec, card["spec_ops"]), sp.apply(process, card["process_ops"]))
    return {k: v for k, v in new.items() if v != base[k]}


def render_card(card, spec: dict, process: dict, expected_triggered: int | None = None) -> str:
    """The proposal card as a reviewer reads it: evidence, change, test, all fixed before the test."""
    lines = [f"{card.name}  {card['title']}", "",
             f"Finding      {card['finding']}: {card['summary']}",
             f"Evidence     {card['evidence']}",
             f"Route        {card['route']}  (risk: {card['risk']}; owner: {card['owner']})",
             f"Expected     {card['naive_eur']:+.2f} EUR per customer, mined from the log (an association, not an effect)",
             "", "Change"]
    if card["spec_ops"]:
        lines.append(sp.diff(spec, sp.apply(spec, card["spec_ops"])))
    if card["process_ops"]:
        lines.append(sp.diff(process, sp.apply(process, card["process_ops"]), name="process_settings"))
    metric, good = card["primary"]
    lines += ["", "Test",
              f"  trigger      {card['trigger']} (fixed before treatment, so the change cannot alter who is counted)"
              + (f", about {expected_triggered:,} customers" if expected_triggered else ""),
              f"  assignment   {card['assignment']}",
              f"  primary      {metric}, {'lower' if good < 0 else 'higher'} is better",
              f"  guardrails   {', '.join(card['guardrails'])}",
              f"  stop rule    {card['stop_rule']}"]
    return "\n".join(lines)


class Ledger:
    """Every proposal, approval, experiment and decision, with the spec version it applies to."""

    def __init__(self):
        self.rows = []

    def add(self, step: str, card: str, who: str, what: str, spec_version: int):
        self.rows.append(dict(step=step, card=card, who=who, what=what, spec_version=spec_version))

    def table(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


# --- 3. run ----------------------------------------------------------------------------------------------------
def run_experiments(cards: pd.DataFrame, spec: dict, process: dict, n: int, seed: int, share: float = 0.5):
    """The next period, with each approved card tested on an independent random share of customers."""
    rng = np.random.default_rng([11, seed])
    masks, overrides = {}, []
    for cid, card in cards.iterrows():
        masks[cid] = rng.random(n) < share
        overrides.append((changes(card, spec, process), masks[cid]))
    world = ev.simulate(n, seed, flaws=sp.settings(spec, process), overrides=overrides)
    return world, masks


# --- 4. evaluate --------------------------------------------------------------------------------------------
def customer_metrics(world: ev.World, until: float | None = None) -> pd.DataFrame:
    """Per customer over the period (or up to day `until`): the metrics experiments are judged on."""
    log = world.log if until is None else world.log[world.log["day"] <= until]
    cut_log, J = jm.cut(log)
    idx = pd.RangeIndex(len(world.customers), name="customer_id")
    a = cut_log["activity"]
    count = lambda m: m.groupby(cut_log["customer_id"]).sum().reindex(idx, fill_value=0)
    F = J[J["journey"] == "fault"]
    out = pd.DataFrame({
        "care_calls": count(a.eq("care_call") & cut_log["topic"].eq("internet")),
        "complaints": count(a.eq("complaint")),
        "cancel_calls": count(a.eq("cancel_call")),
        "churn": count(a.eq("churn")).clip(upper=1),
        "upgrades": count(a.eq("offer_accepted")),
        "days_open": F.groupby("customer_id")["days"].sum().reindex(idx, fill_value=0.0),
        "fixed_share": F.groupby("customer_id")["end_reason"].agg(lambda r: (r == "fixed").mean()).reindex(idx),
    })
    sales = a.eq("offer_accepted") * ev.UPGRADE_VALUE + a.eq("mesh_installed") * ev.MESH_VALUE
    out["value"] = (sales - cut_log["cost"] - a.eq("churn") * ev.CUSTOMER_VALUE).groupby(cut_log["customer_id"]).sum().reindex(idx, fill_value=0.0)
    first_calls = cut_log[a.eq("care_call") & cut_log["topic"].eq("internet")]
    out["trigger_fault"] = idx.isin(first_calls["customer_id"])
    out["trigger_coverage_mention"] = idx.isin(first_calls.loc[first_calls["coverage_mention"].astype("boolean").fillna(False).astype(bool), "customer_id"])
    out["trigger_technician_booked"] = idx.isin(cut_log.loc[a.eq("technician_booked"), "customer_id"])
    out["trigger_drift"] = idx.isin(cut_log.loc[a.eq("usage_drop"), "customer_id"])
    return out


def _diff(x_t, x_c):
    x_t, x_c = x_t.dropna(), x_c.dropna()
    d = x_t.mean() - x_c.mean()
    se = np.sqrt(x_t.var(ddof=1) / len(x_t) + x_c.var(ddof=1) / len(x_c))
    return d, se


def evaluate(world: ev.World, cards: pd.DataFrame, masks: dict, z: float | None = None) -> pd.DataFrame:
    """Each experiment on its triggered customers: primary metric, guardrails, decision.

    z: critical value; by default Bonferroni over the experiments (two-sided 5% in total).
    Promote when the primary metric moves the right way beyond z standard errors, no guardrail is worse
    beyond z, and the value per customer is not clearly lower; otherwise roll back.
    """
    from scipy.stats import norm   # scipy comes with scikit-learn
    z = z or norm.ppf(1 - 0.025 / len(cards))
    full, interim = customer_metrics(world), customer_metrics(world, until=91)
    rows = []
    for cid, card in cards.iterrows():
        trig = full[f"trigger_{card['trigger']}"]
        t, c = trig & masks[cid], trig & ~masks[cid]
        metric, good = card["primary"]
        d, se = _diff(full.loc[t, metric], full.loc[c, metric])
        row = dict(card=cid, triggered=int(trig.sum()), treated=int(t.sum()), primary=metric,
                   primary_effect=d, primary_z=d / se)
        stopped = False
        it, ic = trig & masks[cid] & interim[f"trigger_{card['trigger']}"], trig & ~masks[cid] & interim[f"trigger_{card['trigger']}"]
        for g in ["complaints", "cancel_calls"]:
            di, sei = _diff(interim.loc[it, g], interim.loc[ic, g])
            stopped |= di / sei > 3 if sei > 0 else False
        worse = []
        for g in card["guardrails"] + list(card["secondary"]):
            dg, sg = _diff(full.loc[t, g], full.loc[c, g])
            row[f"{g}_effect"] = dg
            bad_direction = -1 if g in ("value", "upgrades", "fixed_share") else +1
            if g in card["guardrails"] and bad_direction * dg / sg > z:
                worse.append(g)
        dv, sv = _diff(full.loc[t, "value"], full.loc[c, "value"])
        row.update(value_low=dv - z * sv, value_high=dv + z * sv)
        moved = good * row["primary_z"] > z
        row["guardrails_worse"] = ", ".join(worse) or "-"
        row["stopped_at_interim"] = stopped
        if stopped:
            row["decision"] = "stopped"
        elif moved and not worse:
            row["decision"] = "promote"
        elif not moved and not worse:
            row["decision"] = "no clear effect: roll back"
        else:
            row["decision"] = "roll back"
        rows.append(row)
    return pd.DataFrame(rows).set_index("card")


# --- 5. grading: the notebook's, not the agent's ---------------------------------------------------------
def true_effects(cards: pd.DataFrame, spec: dict, process: dict, n: int, seed: int) -> pd.DataFrame:
    """Each card's true effect: the same period, everyone with the change against no one (same seed).

    Only a simulator can do this; the agent never sees it.
    """
    base_settings = sp.settings(spec, process)
    base = customer_metrics(ev.simulate(n, seed, flaws=base_settings))
    rows = []
    for cid, card in cards.iterrows():
        world = ev.simulate(n, seed, flaws={**base_settings, **changes(card, spec, process)})
        m = customer_metrics(world)
        trig = base[f"trigger_{card['trigger']}"]
        d = m["value"] - base["value"]
        rows.append(dict(card=cid, flaws_fixed=", ".join(k for k in changes(card, spec, process) if k in ev.FLAWS) or "none",
                         true_value_per_triggered=d[trig].mean(), true_value_per_customer=d.mean(),
                         true_primary=(m.loc[trig, card["primary"][0]] - base.loc[trig, card["primary"][0]]).mean()))
    return pd.DataFrame(rows).set_index("card")


def deployed_value(cards: pd.DataFrame, chosen: list, spec: dict, process: dict, n: int, seed: int) -> float:
    """EUR per customer over a period if the chosen cards were deployed to everyone, against none."""
    base_settings = sp.settings(spec, process)
    new = dict(base_settings)
    for cid in chosen:
        new.update(changes(cards.loc[cid], spec, process))
    if new == base_settings:
        return 0.0
    return (ev.value_per_customer(ev.simulate(n, seed, flaws=new)) - ev.value_per_customer(ev.simulate(n, seed, flaws=base_settings))).mean()
