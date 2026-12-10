"""Builds notebooks/part_09_journeys_customers_live.ipynb. Then execute it:

    python notebooks/builders/make_part_09_journeys_customers_live.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/part_09_journeys_customers_live.ipynb
"""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Part 9: case 2, journeys customers live

Parts 1 to 8 decided **inside journeys we defined**: a contract that ends, a fault that starts with a care call. Customers do not live
our definitions. A customer with a broken router calls care, is sent to a store, finds no stock, calls again, waits for a courier, and
meanwhile receives two upgrade offers. Each system did what it was told. Nobody designed the journey the customer lived.

Three words, used as in the deck:

| Word | Meaning |
|---|---|
| **Journey** | An episode of the relationship **seen from the customer's side**: it starts with a trigger, has a goal, and ends with an outcome or a timeout. |
| **Process** | What one part of the company does: care, stores, field service, logistics, the campaign engine. A journey crosses several processes. |
| **Sequence** | The treatments chosen inside one journey, in order. Parts 2 to 8 learned sequences. |

A journey can start in four ways:

| Trigger | Example in this notebook |
|---|---|
| **Customer event** | A care call about the internet; a call about a bill; a call to cancel. |
| **Customer behaviour** | Data usage drops by half. |
| **Signal in a contact** | On the call, the customer says the Wi-Fi does not reach some rooms. |
| **Company propensity** | The upgrade score crosses a threshold; the calendar campaign selects the customer. |

**Process mining** (van der Aalst, *Process Mining: Data Science in Action*, 2016) is the published family of methods that rebuilds
processes from event logs. Here we use its simplest tools on the customer's side: cut the log into journeys, group journeys into
**variants**, read where they loop, and lay **NBE's own contacts** over them.

What this notebook does:

1. simulate six months of DemoTel's event log, with **four flaws planted** in the processes and in NBE;
2. follow one customer's lived journey;
3. cut the log into journeys, find the variants and where they break;
4. see what NBE did inside the journeys;
5. sort each finding into **fix the process** or **tune NBE**, and estimate its value from the log;
6. check those estimates against the truth, which the simulator knows;
7. build the **journey state** NBE needs to decide.

Part 10 will hand the same log to an improvement agent and score what it finds.
""")

code(r"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from nbe_demo import events as ev, journeys as jm, plots

pd.set_option("display.precision", 2)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 60)
pd.set_option("display.width", 200)
""")

md(r"""
## 1. The event log

DemoTel has seven systems that write events: **care** (calls, remote resets, advice, referrals), **store**, **field** service
(technicians), **logistics** (couriers), **network** (a fault is cleared; usage drops), **nbe** (the campaign engine's offers) and
**retention** (cancel calls). Each writes its own rows. **No row carries a journey id**: the journey is what we have to find.

We simulate 20,000 customers over 26 weeks.
""")

code(r"""
world = ev.simulate(n=20_000, seed=0)
log = world.log
print(f"{len(log):,} events, {log['customer_id'].nunique():,} customers with at least one event")
log.head(8)
""")

md(r"""
How to read it: `day` counts days from 5 January 2026 and `time` is the same moment as a date. `system` is the system that wrote the
row. The other columns are attributes that only some events have: the `topic` and transcript signals of a care call
(`coverage_mention`, `frustration`, simulated as scores, no language model involved), the `channel` and `trigger` of an offer,
the `store` of a store event. `cost` is what the event cost DemoTel in euros.
""")

code(r"""
log.groupby(["system", "activity"]).size().rename("events").to_frame()
""")

md(r"""
### The flaws, which the analyst does not see

The simulator plants four flaws. An analyst at DemoTel would not have this table; we keep it to grade the analysis at the end.

| Flaw | What happens | Who could fix it |
|---|---|---|
| `no_stock_check` | Care sends a customer with a broken router to a store **without checking the store's stock**. Without stock, the customer calls again and the router is shipped. | the care process |
| `no_proactive_rebooking` | When a technician misses a visit, **nobody tells the customer**; the customer has to call to book again. | the field process, or NBE (an apology and a new slot) |
| `sell_during_fault` | NBE's propensity score reads a care call about the internet as interest in a faster plan, and **sends an upgrade offer the next day**, while the internet is still broken. The calendar campaign does not pause either. | NBE (a guardrail) |
| `ignore_coverage_signal` | A customer says on the call that the **Wi-Fi does not reach some rooms**. Care gives advice; NBE never offers a mesh extender, because it does not read the call. | NBE (a new state variable and a new action) |

Every number in the simulator is invented and lives in `src/nbe_demo/events.py`.
""")

code(r"""
pd.Series(world.flaws, name="planted").to_frame()
""")

md(r"""
## 2. A journey a customer lives

Customer 873 has a broken router. Here are their events over five weeks, as the systems wrote them.
""")

code(r"""
cut_log, J = jm.cut(log)          # cuts the log into journeys: explained in section 3
c873 = cut_log[(cut_log["customer_id"] == 873) & cut_log["day"].between(0, 35)]
c873[["time", "system", "activity", "journey", "topic", "trigger"]]
""")

code(r"""
plots.plot_customer_timeline(c873, title="Customer 873: filled dots belong to the fault journey, hollow ones to the sales journey")
plt.show()
""")

md(r"""
How to read it:

- Day 3: the customer calls care. A remote reset fails, and care sends them **to a store** for a new router.
- Day 4: **the propensity score fires** on the care call and NBE sends an upgrade offer, while the internet is down.
- Day 10, a week later: the store **has no stock**. The customer calls care **again**, files a **complaint**, and a courier ships the router.
- Day 12: the router arrives; the fault is fixed, nine days after the first call. Two calendar offers follow.

Each system did what it was told. Care referred, the store checked its shelf, the courier delivered, the campaign engine scored. The
customer lived one journey across five systems. The **variant** this customer followed, the **loop** in it and the **offer inside the
fault** are what process mining can find, once we cut the log into journeys.
""")

md(r"""
## 3. From events to journeys

The rules below use only what is in the log. Each kind of journey has a start, a goal and a **timeout**: a journey with no new event
for that many days is closed.
""")

code(r"""
jm.JOURNEY_TYPES
""")

md(r"""
Three more rules:

- an event belongs to the journey its activity names: a remote reset to the fault journey, an offer to the sales journey;
- **shared events** (a complaint, a cancel call, a retention offer, churn) go to the first open journey in the order *fault, drift,
  sales*: a complaint during a fault is part of the fault journey, whatever caused it;
- a churn event closes every open journey of the customer.

`jm.cut` returns the log with a `journey_id` per event, and one row per journey with its outcomes.
""")

code(r"""
print(J["journey"].value_counts().to_string())
pd.crosstab(J["journey"], J["end_reason"])
""")

md(r"""
How to read it: most of the 2,400 fault journeys end **fixed**. Some end by **timeout**: no event for 21 days, and no fix in the log.
Sales journeys end with a sale, or by timeout once the calendar has sent its last offer. A journey still within its timeout when the log ends is **open at the end of the log**.

A cut is a choice, not a fact. A shorter timeout splits one fault into two journeys; a longer one merges two faults. Exercise 1 changes it.
""")

code(r"""
J[J["journey"] == "fault"][["customer_id", "start", "end", "end_reason", "events", "days", "contacts",
                              "complaints", "handoffs", "cost", "churn_90d"]].head()
""")

md(r"""
The outcome columns: `days` from the first to the last event; `contacts`, the care calls in the journey; `handoffs`, how many times the
journey moved from one system to another; `cost`, DemoTel's cost; `churn_90d`, whether the customer left during the journey or in
the 90 days after it.

## 4. Variants of the fault journey

A **variant** is one exact sequence of activities. Journeys of the same variant went through the same steps in the same order.
""")

code(r"""
var = jm.variants(J, "fault", top=12)
plots.plot_variants(var, metrics=("journeys", "fixed", "median_days", "churn_90d"),
                    title="The 12 most frequent variants of the fault journey")
plt.show()
""")

md(r"""
How to read it, top to bottom:

- **The happy paths.** A reset fixes it (about 30%); a technician fixes it (about 20%); a store swaps the router (about 17%). Fixed in
  0 to 3 days, churn 2 to 4%.
- **A loop: store → no stock → call → ship.** About 10% of fault journeys. Twice the days, two calls, more churn.
- **A loop: technician no-show → call → book again.** About 4%.
- **Advice, advice, advice.** Journeys that end with care's advice and never a fix: coverage problems. The longest, and with more churn.
- **Complaints** in the middle of otherwise normal journeys.

The **directly-follows matrix** shows the same thing without choosing the top variants: how often each activity is followed by each
other one. The loops are the cells that go back to `call`.
""")

code(r"""
plots.plot_dfg(jm.dfg(cut_log, "fault"), title="Fault journeys: how often each activity (row) is followed by another (column)")
plt.show()
""")

md(r"""
How to read it: the `call` column collects the loops: `no stock → call`, `no-show → call`, `advice → call`. In a healthy process those
cells would be empty. The `complaint` and `cancel` columns show where in the journey customers complain or ask to leave: after advice,
after a referral to a store, after booking a technician, after a courier ships.

> **Process mining tools.** `ev.to_pm4py(cut_log)` renames the columns to the names PM4Py expects (`case:concept:name`,
> `concept:name`, `time:timestamp`), so its process discovery and conformance checks run on the same table (exercise 2).

## 5. Where the fault journey breaks

We compare each broken pattern with the matching happy path: a store visit **without** stock against one **with** stock, a technician
who did **not** show up against one who did, a journey left with advice against one that was fixed. The euros of a journey are its cost
plus, if the customer left within 90 days, a year of their margin.
""")

code(r"""
F = J[J["journey"] == "fault"].copy()
has = lambda a: F["variant"].map(lambda v: a in v)
F["euros"] = -F["cost"] - F["churn_90d"] * ev.CUSTOMER_VALUE

patterns = {
    "store without stock": (has("store_no_stock"), has("router_swap") & ~has("store_no_stock")),
    "technician no-show": (has("technician_no_show"), has("technician_visit") & ~has("technician_no_show")),
    "advice, never fixed": (has("care_advice") & F["end_reason"].ne("fixed"), F["end_reason"].eq("fixed")),
}

def compare(bad, good):
    b, g = F[bad], F[good]
    return pd.Series({
        "journeys": len(b), "days": b["days"].mean(), "days, happy path": g["days"].mean(),
        "care calls": b["contacts"].mean(), "care calls, happy path": g["contacts"].mean(),
        "churn 90d": b["churn_90d"].mean(), "churn 90d, happy path": g["churn_90d"].mean(),
        "EUR per journey": b["euros"].mean(), "EUR, happy path": g["euros"].mean()})

broken = pd.DataFrame({k: compare(*v) for k, v in patterns.items()}).T
broken
""")

md(r"""
The log also shows **where** the stock is missing. Care refers each customer to their nearest store; this is the share of store visits
that found no router, by store:
""")

code(r"""
visits = cut_log[cut_log["activity"].isin(["store_visit", "store_no_stock"])]
no_stock = visits.pivot_table(index="store", columns="activity", aggfunc="size", fill_value=0)
(no_stock["store_no_stock"] / no_stock["store_visit"]).rename("no stock at the visit").to_frame().T.round(2)
""")

md(r"""
Three stores out of twelve have no router for more than half of the visits. A stock check before the referral is data DemoTel already
has.

## 6. What NBE did inside the journeys

NBE's offers live in their own journeys (sales). **Overlaying** them on the fault journeys shows what NBE did to customers whose internet
was down.
""")

code(r"""
inside = jm.overlay(cut_log, J, inside="fault", of="sales")
F = F.join(inside)
F["offer inside"] = F["offer_sent"] > 0
print(f"Fault journeys with at least one upgrade offer inside: {F['offer inside'].mean():.0%}")

offers = cut_log[cut_log["activity"] == "offer_sent"][["customer_id", "day", "trigger"]].copy()
spans = F.reset_index()[["customer_id", "start", "end"]]
m = offers.reset_index().merge(spans, on="customer_id", how="left")
offers["during a fault"] = m.assign(i=(m["day"] >= m["start"]) & (m["day"] <= m["end"])).groupby("index")["i"].any()
accepted = cut_log[cut_log["activity"] == "offer_accepted"][["customer_id", "day"]]
acc_key = set(zip(accepted["customer_id"], (accepted["day"] - 0.02).round(2)))
offers["accepted"] = [(c, round(d, 2)) in acc_key for c, d in zip(offers["customer_id"], offers["day"])]
offers.groupby(["during a fault", "trigger"]).agg(offers=("accepted", "size"), accepted=("accepted", "mean"))
""")

md(r"""
How to read it: offers sent **during a fault** are accepted about **five times less often** than offers outside one. Most of them were
sent by the **propensity score**, the day after the care call: the score read the call as interest. And the complaints about selling
during a fault:
""")

code(r"""
cut_log.loc[cut_log["activity"] == "complaint", "topic"].value_counts().to_frame("complaints")
""")

md(r"""
### A signal in the call that nobody used

On the first care call, some customers say the Wi-Fi does not reach some rooms (`coverage_mention`). What happened to their journeys?
""")

code(r"""
first_call = cut_log[cut_log["activity"].eq("care_call") & cut_log["journey"].eq("fault")].groupby("journey_id").first()
F["coverage mention"] = first_call["coverage_mention"].reindex(F.index).astype("boolean").fillna(False).astype(bool)
F.groupby("coverage mention").agg(journeys=("days", "size"), fixed=("end_reason", lambda r: (r == "fixed").mean()),
                                  care_calls=("contacts", "mean"), offers_inside=("offer inside", "mean"),
                                  churn_90d=("churn_90d", "mean"))
""")

md(r"""
How to read it: when the customer mentions coverage, the fault is fixed in about a quarter of the journeys, against nearly all the
others. These customers call more and leave more. NBE **did** contact many of them, with an upgrade offer for a faster plan, which does
not make the Wi-Fi reach the bedroom. A mesh extender would. It is **not in NBE's catalogue**, and NBE does not read the call.

## 7. Two uses: fix the process, tune NBE

Each finding goes to one of two owners. The **process owner** fixes what NBE cannot touch. **NBE's owner** changes NBE's journeys,
state, actions or policy. Part 10 writes these changes as config.

As a first estimate of each finding's value, an analyst would take the gap between the broken journeys and the happy path, times the
number of broken journeys, per customer in the base:
""")

code(r"""
N = len(world.customers)
naive = {
    "no_stock_check": broken.loc["store without stock"],
    "no_proactive_rebooking": broken.loc["technician no-show"],
    "ignore_coverage_signal": broken.loc["advice, never fixed"],
}
eligible = F["customer_id"].map(world.customers["data_gb"]) >= ev.SCORE_GB
b, g = F[F["offer inside"]], F[~F["offer inside"] & eligible]
naive["sell_during_fault"] = pd.Series({"journeys": len(b), "EUR per journey": b["euros"].mean(), "EUR, happy path": g["euros"].mean()})

findings = pd.DataFrame([
    ("no_stock_check", "10% of faults loop through a store without stock, then a second call and a courier",
     "care process", "check the store's stock before the referral; ship if there is none"),
    ("no_proactive_rebooking", "after a no-show, the customer has to call to book again",
     "field process, or NBE", "tell the customer and offer a new slot the same day"),
    ("sell_during_fault", "upgrade offers inside a fault: accepted 5 times less, with complaints",
     "NBE", "hold sales while a fault is open; offer a week after the fix"),
    ("ignore_coverage_signal", "coverage mentioned on the call; advice, no fix, more churn",
     "NBE", "new state: coverage mention; new action: a mesh extender offer"),
], columns=["flaw", "finding", "owner", "candidate change"]).set_index("flaw")
findings["naive EUR per customer"] = [
    naive[f]["journeys"] * (naive[f]["EUR, happy path"] - naive[f]["EUR per journey"]) / N for f in findings.index]
findings
""")

md(r"""
## 8. Checking the estimates against the truth

Here the truth is known. We run the simulator again **with the same seed**, once with each flaw switched off: the same customers,
the same faults, the same random draws. The difference in euros per customer is the true value of fixing that flaw.
""")

code(r"""
def euros(flaws=None):
    return ev.value_per_customer(ev.simulate(n=20_000, seed=0, flaws=flaws)).mean()

as_is = euros()
findings["true EUR per customer"] = [euros({f: False}) - as_is for f in findings.index]
findings["naive / true"] = findings["naive EUR per customer"] / findings["true EUR per customer"]
findings[["owner", "naive EUR per customer", "true EUR per customer", "naive / true"]]
""")

md(r"""
How to read it:

- For the **stock check** and the **no-show**, the naive estimate is the right size, within about a third: fixing the process removes
  most of the gap between the broken variant and the happy path. Not all of it, because the fix does not reach the happy path (a
  shipped router still takes two days), and not only it, because the fix also changes what happens after the journey.
- For the **coverage signal**, it is close, partly by luck: the naive estimate compares unresolved journeys with all fixed ones, and the
  true value includes something the log cannot show at all, the mesh extenders that were never offered.
- For **selling during a fault**, the naive estimate is **several times too high**. Offers land more often inside *long* faults (a
  longer fault has more days for the calendar to hit, and a fault fixed on the first call is closed before the score's offer goes out).
  Long faults are worse anyway. The comparison mixes the harm of the offer with the harm of the long fault.

Two lessons for the rest of the series:

1. **Process mining shows where journeys break, not what a fix is worth.** The variants are facts; the gap between two variants is an
   association, and the customers in them differ.
2. **The value of an action that was never taken is invisible in the log.** No journey in this log has a mesh offer. To know what it
   is worth, DemoTel has to try it: an experiment with a control group. Part 10 lets an agent propose such experiments, and people
   approve them.

## 9. The journey state NBE needs

To decide well, NBE has to read the **state of the open journey**, not only a score of the customer. `jm.journey_state` builds it for
every journey open on a given day, from events **before** that day only.
""")

code(r"""
state = jm.journey_state(cut_log, J, day=60.0)
faults_open = state[state["journey"] == "fault"]
print(f"{len(state):,} journeys open on day 60, {len(faults_open)} of them faults")
faults_open.groupby("last_activity").head(1).sort_values("days_open", ascending=False)
""")

md(r"""
How to read it, column by column, with the change each one allows:

| Journey state | Built from | A change it allows |
|---|---|---|
| `journey`, `days_open` | the open journey and its first event | hold sales while a fault is open |
| `last_activity` | where the journey is now | escalate a fault that runs past its variant's norm |
| `care_calls`, `handoffs` | repeat calls and system changes | one owner calls back, instead of one more referral |
| `promises_pending` | a referral, a booked visit or a shipment not yet done | check the promise before the customer chases it |
| `coverage_mention` | the first call's transcript score | offer a mesh extender |
| `nbe_offers_28d` | NBE's own offers in the last four weeks | a cap per journey, not per campaign |

Journey 1 (part 8) and journey 2 (the gentle pursuit, part 11) already held a small version of this state: weeks open and fix tried, offers sent and
channels still open. Here it comes from the event log, as it would in production.

## 10. Summary

- An event log has events, not journeys. **Cutting** it into journeys is a set of explicit choices: triggers, shared events, timeouts.
- **Variants** and the **directly-follows matrix** show the happy paths and the loops: no stock, a missed visit, advice without a fix.
- **Overlaying** NBE's contacts shows what NBE does inside journeys it does not see: selling to customers whose internet is down.
- Each finding goes to an owner: the **process** (stock check, rebooking) or **NBE** (a guardrail, a new state variable, a new action).
- **Naive estimates from the log can be badly wrong**, and the value of an action never taken cannot be read from it at all. Both
  need an experiment.

Part 10 turns this into a loop: an agent mines the log, proposes changes as config, people approve, experiments decide, and the agent
is scored against the flaws planted here.

## Exercises

1. **The cut.** Change the fault timeout in `jm.TIMEOUT["fault"]` to 7 and to 60 days and rerun sections 3 and 4. Which variants change?
   Which choice matches the customer's experience better?
2. **PM4Py.** Install PM4Py (`pip install pm4py`), export the fault journeys with `ev.to_pm4py(cut_log[cut_log["journey"] == "fault"])`,
   and discover a process model with the inductive miner. Where are the loops of section 4?
3. **A fair comparison.** Make the naive estimate for `sell_during_fault` better: compare fault journeys of the **same kind and length**
   with and without an offer inside. How close do you get to the truth? What can you still not see?
4. **A fifth journey.** Customers whose usage drops (`drift` journeys) leave more, and nobody reacts. Measure it. Is it a process fix
   or an NBE change? What would you need to know before acting?
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "part_09_journeys_customers_live.ipynb")
