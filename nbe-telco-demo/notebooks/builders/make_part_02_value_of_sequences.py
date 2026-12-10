"""Builds notebooks/part_02_value_of_sequences.ipynb. Then execute it:

    python notebooks/builders/make_part_02_value_of_sequences.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/part_02_value_of_sequences.ipynb
"""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Part 2: what is an action worth when you can act again?

In part 1 we looked at one contact. But DemoTel does not contact a customer once and stop:
it acts, sees what happened, and decides again. Up to **three decisions** per customer.

So the value of an action is not only the euros it brings now. It is also **what it makes possible next**:

- a survey brings nothing now, but tells DemoTel which offer to make next;
- a 30% discount brings euros now, but gives away margin that a better next step would have kept.

This notebook shows, with four example customers, how much each first action is really worth.
""")

code(r"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from nbe_demo import generator as g, dp, plots

pd.set_option("display.precision", 2)
customers = g.example_customers()
customers[["segment", "monthly_fee", "tenure_months", "data_gb", "device_age_months", "complaints_90d", "app_active"]]
""")

md(r"""
Diogo is new: a mid-segment customer with an old phone, one complaint, and an uncertain mood.

## 1. What DemoTel knows during the journey

At each decision, DemoTel knows:

| variable | meaning |
|---|---|
| `t` | which decision this is: 0, 1 or 2 |
| `contacts` | sales contacts made so far (each one tires the customer; the survey does not count) |
| `anchored` | the customer answered a discount offer and refused it (they now resist paying more) |
| `belief` | DemoTel's current probability for each class: promoter, passive, detractor |

The **belief** starts at the prior from part 1 and changes with every outcome. Here is Ana's belief after each
possible outcome of two different first actions:
""")

code(r"""
ana = customers.loc["Ana"]

def belief_table(customer, action):
    s0 = dp.start_state(customer)
    rows = {"before": dict(zip(g.CLASSES, s0.belief))}
    for label, p, euros, nxt in dp.transitions(customer, s0, action):
        if nxt is not None:
            rows[f"{label} (p={p:.2f})"] = dict(zip(g.CLASSES, nxt.belief))
    return pd.DataFrame(rows).T

belief_table(ana, "app_survey")
""")

code(r"""
belief_table(ana, "call_speed_up")
""")

md(r"""
- If Ana **answers the survey**, DemoTel knows her class for sure.
- If she **does not answer** the survey, DemoTel learns a little: detractors answer less, so "detractor" becomes slightly more likely.
- If she **hears the speed upgrade offer and refuses it**, "promoter" becomes much less likely (49% → 33%):
  promoters usually say yes. ("Detractor" does not rise, because many detractors who refuse an upsell leave instead.)

Every outcome is information. The model updates the belief with **Bayes' rule**:
new belief ∝ old belief × probability of what we just saw, for each class.

## 2. Working backwards

How do we know the true value of an action, if it depends on what we do next?
We start from the **end** and work backwards (this is called **dynamic programming**):

1. **After the last decision**, an undecided customer is worth their end value (part 1, section 6):
   they may stay month-to-month at full price.
2. **At the last decision**, the value of each action is the euros now plus the end value of each branch.
   The best action there is the one with the highest value.
3. **At the decision before**, the value of each action is the euros now plus the value of *the best action* in each branch.
4. And so on, back to the first decision.

In one formula, with $\gamma = 0.95$ (a euro one step later is worth 0.95 euros now):

$$ Q(\text{state}, \text{action}) = \sum_{\text{outcome}} P(\text{outcome}) \times \Big( \text{euros}(\text{outcome}) + \gamma \times \max_{\text{next action}} Q(\text{next state}, \text{next action}) \Big) $$

$Q$ is the **value in sequence** of an action. Because our simulator knows the true probabilities,
this $Q$ is the **true** value: the yardstick for every method in the next notebooks.

## 3. How much is each action worth? Now vs in sequence

For each customer and each possible first action:

- **orange**: the euros of that one contact (part 1). This is what a model that only looks at the immediate effect sees.
- **blue**: the true value in sequence, assuming DemoTel then plays the best possible follow-up.

The blue bars are large even for `no_contact`, because they include the value of customers who stay anyway.
What matters is the **difference between actions** within the same customer.
""")

code(r"""
values = {name: dp.action_values(c) for name, c in customers.iterrows()}
fig = plots.plot_action_values(values)
plt.show()
""")

code(r"""
summary = pd.DataFrame({
    name: {
        "best action now": v["immediate"].idxmax(),
        "its true value": v.loc[v["immediate"].idxmax(), "sequence"],
        "best action in sequence": v["sequence"].idxmax(),
        "best true value": v["sequence"].max(),
        "euros lost by choosing the best now": v["sequence"].max() - v.loc[v["immediate"].idxmax(), "sequence"],
    } for name, v in values.items()
}).T
summary
""")

md(r"""
Reading the four panels:

- **Ana** (probably happy, uses a lot of data): the speed upgrade call is the best action now *and* in sequence.
  Looking only at the immediate effect works for her. But look at `call_discount_30`: second best now,
  **worst in sequence**. It gives away two thirds of the margin to a customer who would probably renew or stay anyway.
- **Bruno** looks like Ana, but rarely uses the app, so the survey is worth less for him: he would rarely answer it.
- **Carla** (low value, two complaints): the 30% discount call is the best action now, but one of the worst in sequence.
  The best start is the cheap 10% SMS, followed by the survey: keep the expensive call for later, if needed.
- **Diogo** (uncertain mood, old phone): the best action now is the device call. The best in sequence is the
  **survey**, which is worth −0.10 € now. Knowing whether he is happy changes what to offer him.

## 4. Why: the sequence behind the numbers

Each blue bar is the sum of its branches. For each first action, the tree shows every possible outcome,
its probability, the euros now, and the best next action in that branch.

### Diogo: ask first, or call with the device offer?
""")

code(r"""
diogo = customers.loc["Diogo"]
fig, axes = plt.subplots(2, 1, figsize=(11, 8))
for ax, action in zip(axes, ["app_survey", "call_device"]):
    plots.plot_plan_tree(dp.plan_after(diogo, action), action, values["Diogo"].loc[action, "sequence"],
                         title=f"Diogo starts with {action}", ax=ax)
fig.tight_layout()
plt.show()
""")

md(r"""
The same tree as a table. `contribution` = probability × (euros now + 0.95 × value after);
the contributions add up to the value of the first action.
""")

code(r"""
plan = dp.plan_after(diogo, "app_survey")
display(plan)
print(f"sum of contributions: {plan.contribution.sum():.1f} €")
""")

md(r"""
After the survey, each answer leads to a different best offer:
a speed upgrade call for a promoter, a 10% SMS discount for a passive, a 30% discount call for a detractor.
Without asking, the device call is a single bet for all three moods: it works with a promoter,
and with a detractor it costs a call and can push him out (churn probability 0.14 instead of 0.03).

### Ana: why is the 30% discount the worst start?
""")

code(r"""
fig, axes = plt.subplots(2, 1, figsize=(11, 7.5))
for ax, action in zip(axes, ["call_speed_up", "call_discount_30"]):
    plots.plot_plan_tree(dp.plan_after(ana, action), action, values["Ana"].loc[action, "sequence"],
                         title=f"Ana starts with {action}", ax=ax)
fig.tight_layout()
plt.show()
""")

md(r"""
With the discount, Ana renews in many branches, but each renewal is worth only 77 € (after the 4 € call),
instead of 239 € for a plain renewal or 267 € for a speed upgrade by call. And if she refuses it, she is now *anchored*: she is less willing to pay more for an upgrade later.
A model that only looks at the immediate effect does not see either of these costs.

## Takeaways

1. **The value of an action = euros now + the value of the best next step.** Computing it means working backwards from the end.
2. **An action can be cheap now and valuable in sequence** (the survey for Diogo), or **attractive now and harmful in sequence**
   (the 30% discount for Ana and Carla).
3. **The best first action depends on the customer**, and on how uncertain DemoTel is about them.

## Questions for you

1. For Diogo, the survey's value after "no_response" is lower than after "answers: promoter". Why does the best next action
   after "no_response" ask again, instead of making an offer?
2. If the survey cost 4 € (like a call) instead of 0.10 €, would it still be Diogo's best first action? Look at the table
   in section 4 to estimate it without running anything.
3. Set $\gamma = 0$ in your head. What would the blue bars become, and which action would be "best in sequence" for each customer?

**Next (part 3):** the historical data DemoTel has: journeys generated by a simple rule-based policy, with the probability
of each choice recorded. That is what every learning method will use.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "part_02_value_of_sequences.ipynb")
