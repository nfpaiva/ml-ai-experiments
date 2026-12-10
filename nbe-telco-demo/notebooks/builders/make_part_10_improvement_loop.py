"""Builds notebooks/part_10_improvement_loop.ipynb. Then execute it:

    python notebooks/builders/make_part_10_improvement_loop.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/part_10_improvement_loop.ipynb
"""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Part 10: case 2, the improvement loop

Part 9 found four flaws in DemoTel's journeys by hand, and learned two things the hard way:

- an estimate mined from the log can be **ten times too high**, because the customers in two variants differ;
- the value of an action **never taken** cannot be read from the log at all.

This notebook turns that analysis into a **loop** that runs again and again, with people at the gates:

| Step | Who | What |
|---|---|---|
| 1. Mine | agent | cut the event log into journeys and run detectors for loops, overlaps, unresolved and neglected journeys |
| 2. Propose | agent | for each finding, a card: the change (a diff to NBE's spec, or a ticket to a process owner) and the test, fixed in advance |
| 3. Approve | **people** | the owner of each change approves the test, or not |
| 4. Run | agent | each approved change goes to a random half of the customers in the next period, layered |
| 5. Monitor | agent | an interim look at the guardrails; it may stop a test, never start one |
| 6. Evaluate | agent | each test on the customers its trigger selects: primary metric, guardrails, a recommendation |
| 7. Decide | **people** | promote or roll back; the spec gets a new version |
| 8. Record | agent | every step in a ledger, versioned with the spec |

This is autonomy **level 3** in the deck: the agent runs experiments people approved. New journeys, actions, state or models,
sensitive customers and consent always stay with people.

**The agent is scripted.** Its detectors and its playbook are plain Python in `src/nbe_demo/agent.py`, so every rule can be read and
changed. A language-model agent could write the same cards in words; the steps, the evidence and the decisions should be just as explicit.
The agent sees only the event log and the customer table. It never sees the simulator's flaws: at the end we **score it against them**.
""")

code(r"""
import numpy as np
import pandas as pd

from nbe_demo import events as ev, journeys as jm, spec as sp, agent as ag

pd.set_option("display.precision", 3)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 90)
pd.set_option("display.width", 200)
""")

md(r"""
## 1. NBE as a spec

If NBE's logic lives in **config**, most improvements are diffs a person can review: a guardrail, a new state variable from data
DemoTel already has, a new action executed by a team that already exists. DemoTel's spec has four parts, plus a list of running experiments.
""")

code(r"""
spec_v1, process_v1 = sp.SPEC_V1, sp.PROCESS_V1
print(sp.to_text(spec_v1))
""")

md(r"""
Process fixes are **not NBE's to make**. The process owners keep their own settings; the agent can only send them a ticket with evidence.
""")

code(r"""
print(sp.to_text(process_v1))
""")

md(r"""
The simulator reads both. `sp.settings` says what each version of the spec and the process settings means for simulated customers:
with version 1, all four flaws of part 9 are on.
""")

code(r"""
pd.Series(sp.settings(spec_v1, process_v1), name="simulator setting").to_frame()
""")

md(r"""
## 2. The agent mines the log

The agent reads the same six months of events as part 9 (20,000 customers, seed 0). It runs four detectors, each a generic rule:

| Detector | Rule | Reports when |
|---|---|---|
| **Loop** | which activity comes right before a *repeat* care call in a fault journey | at least 30 journeys |
| **Overlap** | NBE's offers inside fault journeys: acceptance inside vs outside, complaints right after an NBE contact | acceptance inside below half of outside |
| **Unresolved** | attributes known at the first call (transcript scores, customer data) that separate unresolved fault journeys | at least 4 standard errors and twice the rate |
| **Neglected** | journey kinds with high churn where nobody acts on the journey | churn at least twice the base, action in under 10% |

When two findings are about the same journeys, the agent merges them: unresolved journeys explain a loop better than the loop explains itself.
""")

code(r"""
past = ev.simulate(n=20_000, seed=0)
cut_log, J, findings = ag.mine(past.log, past.customers)
findings[["detector", "key", "journeys", "merged_into", "naive_eur", "summary"]]
""")

md(r"""
How to read it: `naive_eur` is what part 9 called the naive estimate: the gap between the pattern's journeys and a reference, times
the number of journeys, per customer in the base. The care-advice loop is merged into the coverage finding: most of those journeys are
the same customers.

Five findings survive. Four are the planted flaws, although the agent does not know that. The fifth is real too: customers whose data
usage halves churn about twice as much, and nobody reacts. Whether reacting **pays** is another question.

## 3. From findings to proposal cards

For each finding the agent looks up its **playbook**: what to propose, through which route, tested how. The playbook is written by
people and reviewed like code. Each entry fixes, **before any test runs**:

- the **change**: a diff to the spec, or to a process owner's settings;
- the **route** and its risk class (the deck's table: a guardrail, a new state variable, a new action, a process fix outside NBE);
- the **trigger**: which customers the test counts, defined by an event that happens before the change can act;
- the **primary metric** and the **guardrails**, and the **stop rule**.
""")

code(r"""
cards = ag.propose(findings)
cards[["finding", "title", "route", "risk", "trigger", "primary"]]
""")

md(r"""
Here are three of the cards as a reviewer would read them. Each change is a diff of the spec, or of the process settings.
""")

code(r"""
for cid in ["P2", "P1", "P3"]:
    print(ag.render_card(cards.loc[cid], spec_v1, process_v1))
    print("\n" + "=" * 110 + "\n")
""")

md(r"""
Why a **trigger**? A change reaches only some customers: the mesh offer reaches those who mentioned coverage on the call. Counting
everyone would bury its effect in noise. The trigger must be an event the change cannot alter: the first call's transcript score, the
first technician booking, the usage drop. A store referral would be a bad trigger for the stock check, because with the check fewer
customers are referred.

## 4. People approve

Each card goes to the owner of its change. The process ticket goes to care operations, who agree to a pilot. The retention call
(P5) is approved too, although a person might doubt that a EUR 30 discount pays: the test will tell. This cell is the gate; change it
to reject a card.
""")

code(r"""
approvals = {
    "P1": ("approve", "NBE owner, after a data check of the transcript score"),
    "P2": ("approve", "NBE owner"),
    "P3": ("approve a pilot", "care operations"),
    "P4": ("approve", "NBE owner with field service"),
    "P5": ("approve", "NBE owner"),
}
approved = cards.loc[[c for c, (a, _) in approvals.items() if a.startswith("approve")]]

ledger = ag.Ledger()
for cid, card in cards.iterrows():
    ledger.add("propose", cid, "agent", card["title"], spec_v1["version"])
for cid, (decision, who) in approvals.items():
    ledger.add("approve", cid, who, decision, spec_v1["version"])
""")

md(r"""
The approved tests are written into the spec as **experiments**, a new version. Nothing else changes yet: the treatment half of each
test gets the change through the experiment, everyone else keeps version 1.
""")

code(r"""
spec_v2 = sp.apply(spec_v1, [("set", f"experiments.exp_{cid}", {
    "card": cid, "trigger": card["trigger"], "primary": card["primary"][0], "guardrails": card["guardrails"],
    "assignment": "customer, 50/50", "stop_if": "guardrail worse by 3 standard errors at day 91"})
    for cid, card in approved.iterrows()])
for cid in approved.index:
    ledger.add("write experiment", cid, "agent", f"exp_{cid}", spec_v2["version"])
print(sp.to_text({"version": spec_v2["version"], "experiments": spec_v2["experiments"]}))
""")

md(r"""
## 5. The experiments

The next six months, with 60,000 customers (seed 1). Each approved change goes to its own random half of the customers, **independently**
of the others: a customer can be in the treatment of one test and the control of another. This is how large firms run many tests at once
(layered experiments). Five tests means five chances of a false win, so the agent uses a **Bonferroni** threshold: 2.58 standard errors
instead of 1.96.

The recommendation rule is fixed in advance: **promote** if the primary metric moves the right way beyond the threshold, no guardrail
is worse beyond it, and the test was not stopped at the interim look; otherwise **roll back**.
""")

code(r"""
world, masks = ag.run_experiments(approved, spec_v1, process_v1, n=60_000, seed=1)
results = ag.evaluate(world, approved, masks)
for cid, r in results.iterrows():
    ledger.add("evaluate", cid, "agent", f"recommends: {r['decision']}", spec_v2["version"])
results[["triggered", "treated", "primary", "primary_effect", "primary_z", "complaints_effect", "cancel_calls_effect",
         "value_effect", "value_low", "value_high", "guardrails_worse", "stopped_at_interim", "decision"]]
""")

md(r"""
How to read it, card by card (effects are treatment minus control, per triggered customer, over six months; `value_low` and
`value_high` bound the euros at the Bonferroni level):

- **P1, mesh offer** for customers who mention coverage: the share of fault journeys fixed rises by about 35 points, and the value per
  customer by about EUR 37. A new action, so the log could not show this before the test.
- **P2, hold sales during a fault:** about 0.03 fewer complaints per fault customer, no loss in upgrades (they come a week later).
  The euros are too noisy to tell at this size: the decision rests on the primary metric and the guardrails, as agreed in advance.
- **P3, stock check** and **P4, apology and rebooking:** about 0.12 and 0.17 fewer care calls per triggered customer.
- **P5, retention call after a usage drop:** churn barely moves (the change is not significant), and the value per customer whose usage
  dropped falls by about EUR 13, beyond the threshold: the discount costs more than it saves. The **value guardrail** is what stops it.
  With churn as its only metric, the test would have said "no clear effect", and a team keen on retention might have kept going.

### Do the layered tests interfere?

P2 and P3 both act on fault customers. If they interfered, P3's effect would differ between customers in P2's treatment and P2's control.
""")

code(r"""
m = ag.customer_metrics(world)
fault = m["trigger_fault"]
check = {}
for p2 in (True, False):
    in_p2 = fault & (masks["P2"] == p2)
    check["P2 treated" if p2 else "P2 control"] = (m.loc[in_p2 & masks["P3"], "care_calls"].mean()
                                                   - m.loc[in_p2 & ~masks["P3"], "care_calls"].mean())
pd.Series(check, name="P3 effect on care calls").to_frame()
""")

md(r"""
The two estimates of P3's effect are close: the changes act on different parts of the journey (the router path and the sales
calendar). When two changes act on the same step, layering needs care: put them in the same layer, so no customer gets both.

## 6. People decide; the spec gets a new version

The owners follow the agent's recommendations here. P3 is a process change: care operations decide to roll it out, and NBE's spec does
not change for it.
""")

code(r"""
decisions = {cid: ("promote" if r["decision"] == "promote" else "roll back") for cid, r in results.iterrows()}
promoted = [c for c, d in decisions.items() if d == "promote"]

spec_v3 = sp.apply(spec_v1, [op for c in promoted for op in approved.loc[c, "spec_ops"]])
spec_v3["version"] = spec_v2["version"] + 1
process_v2 = sp.apply(process_v1, [op for c in promoted for op in approved.loc[c, "process_ops"]])
for cid, d in decisions.items():
    who = approvals[cid][1].split(",")[0]
    ledger.add("decide", cid, who, d, spec_v3["version"] if d == "promote" and approved.loc[cid, "spec_ops"] else spec_v2["version"])
print(sp.diff(spec_v1, spec_v3))
print()
print(sp.diff(process_v1, process_v2, name="process_settings"))
""")

md(r"""
The experiments section is empty again in version 3: the tests are over, and what they taught is now in the journeys, state and actions.
The **ledger** is the loop's memory: why each rule exists, and what was tried and dropped.
""")

code(r"""
ledger.table()
""")

md(r"""
## 7. Scoring the agent where the truth is known

The simulator knows what the agent cannot. Three questions:

1. **Did it find the planted flaws, and how many false leads did it raise?**
2. **Did each test reach the right decision?** For each card, we rerun the same period with the change for everyone and for no one
   (same seed): the difference is the card's true effect.
3. **What did the testing cost, and what would simpler loops have done?**
""")

code(r"""
truth = ag.true_effects(approved, spec_v1, process_v1, n=60_000, seed=1)
score = truth.join(results[["decision", "triggered", "treated"]]).join(approved[["naive_eur"]])
score["right decision"] = (score["decision"] == "promote") == (score["true_value_per_customer"] > 0)
score[["flaws_fixed", "naive_eur", "true_value_per_customer", "true_value_per_triggered", "decision", "right decision"]]
""")

code(r"""
planted = set(ev.FLAWS)
found = {f for s in score["flaws_fixed"] for f in s.split(", ") if f in planted}
print(f"Recall: {len(found)} of {len(planted)} planted flaws have a card that fixes them")
print(f"Precision: {(score['flaws_fixed'] != 'none').sum()} of {len(score)} cards fix a planted flaw")
print(f"Right decisions: {score['right decision'].sum()} of {len(score)}")
""")

md(r"""
How to read it: the agent found **all four** flaws. Its one false lead (P5) addresses a real pattern, not a flaw: the fix it proposed
loses money. The experiment caught it. The mined estimate (`naive_eur`) had P5 as **positive**.

### What the tests cost

While a test runs, half the customers get the worse option: the control half misses a good change, or the treatment half gets a bad
one. With the true effects, that cost is known:
""")

code(r"""
n_test = len(world.customers)
d = score["true_value_per_triggered"]
n_control = score["triggered"] - score["treated"]
score["cost of testing, EUR"] = np.where(d > 0, n_control * d, score["treated"] * (-d))
print(f"Cost of testing: EUR {score['cost of testing, EUR'].sum():,.0f}, "
      f"or EUR {score['cost of testing, EUR'].sum() / n_test:.2f} per customer in the test period")
score[["true_value_per_triggered", "triggered", "treated", "cost of testing, EUR"]]
""")

md(r"""
### Three loops compared

What would DemoTel earn in the following period (seed 2, 60,000 customers) if it deployed the changes chosen by three different loops?

- **Mining only:** promote every card whose mined estimate is positive. No experiments, no cost of testing.
- **Agent with experiments:** this notebook.
- **Oracle:** promote exactly the cards that truly pay. Not available in practice; it is the ceiling.
""")

code(r"""
choices = {
    "mining only": [c for c in approved.index if approved.loc[c, "naive_eur"] > 0],
    "agent with experiments": promoted,
    "oracle": list(score.index[score["true_value_per_customer"] > 0]),
}
compare = pd.DataFrame({
    "cards promoted": {k: ", ".join(v) for k, v in choices.items()},
    "EUR per customer, next period": {k: ag.deployed_value(approved, v, spec_v1, process_v1, n=60_000, seed=2)
                                      for k, v in choices.items()},
})
compare
""")

md(r"""
How to read it: mining alone would have promoted the retention call with the rest, and given back about half of what the four real fixes
earn. The agent with experiments matches the oracle here, at the cost of testing above, paid once.

This is the deck's claim made measurable: **an agent that mines and proposes is useful; the experiments and the people at the gates are
what make it safe.**

## 8. What can go wrong

| Risk | Here | What the loop does |
|---|---|---|
| **Many tests, false wins** | five tests at once | Bonferroni threshold; metrics fixed in advance; in practice also a long-term holdout the agent never sees |
| **Interference** | P2 and P3 share fault customers | checked above; changes to the same step go in the same layer |
| **Gaming a proxy** | P5 with churn as its only metric | value as a guardrail in every test |
| **A trigger the change can alter** | a store referral, for the stock check | triggers fixed before treatment |
| **Data rules** | transcript scores in P1 | a data check before approval; consent and purpose are hard constraints in the spec, never the agent's to change |
| **The playbook is the limit** | a finding with no playbook entry | the card goes to people as "investigate"; the agent does not invent changes |

## 9. Summary

- NBE written as a **spec** turns most improvements into reviewable diffs; process fixes go to their owners as tickets.
- A scripted agent **mines** the journeys, **proposes** a card per finding with its test fixed in advance, **runs** the approved tests in
  layers, and **recommends**; people approve and decide; a **ledger** keeps the history.
- On DemoTel's planted flaws, the agent found all four, raised one false lead, and its experiments rejected the false lead. Mining alone
  would have deployed it.
- The tests cost money while they run. That cost is the price of not deploying an estimate that can be wrong by ten times.

## Exercises

1. **Smaller tests.** Rerun section 5 with `n=10_000`. Which decisions change? Which card needs the most customers, and why?
2. **No value guardrail.** Set `ag.GUARDRAILS = ["complaints", "cancel_calls"]`, rebuild the cards, rerun. What happens to P5?
3. **Looser detectors.** Lower `ag.Z_FINDING` to 2 and `ag.MIN_SUPPORT` to 10. How many findings now? How many are false leads, and how
   many go to people as "investigate"?
4. **Level 4.** The calendar sends an offer every 14 days. Write a playbook entry that lets the agent tune `calendar_every_days` between
   7 and 28 on its own, as a bandit would. What bounds and guardrails would you set before allowing it?
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "part_10_improvement_loop.ipynb")
