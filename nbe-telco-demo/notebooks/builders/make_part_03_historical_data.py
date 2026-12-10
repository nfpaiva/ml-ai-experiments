"""Builds notebooks/part_03_historical_data.ipynb. Then execute it:

    python notebooks/builders/make_part_03_historical_data.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/part_03_historical_data.ipynb
"""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Part 3: the historical data

In parts 1 and 2 we used the simulator's true probabilities. A real operator never has them.
What DemoTel has is **history**: past journeys, decided by its current business rules, with what happened.

Every method in the next notebooks (the greedy model, the bandit, fitted Q, off-policy evaluation)
learns **only from this log**. The simulator's truth is kept aside, to check how close each method gets.

This notebook:

1. writes down DemoTel's current rules;
2. adds a routine satisfaction survey and a little randomness, and records the probability of every choice;
3. generates the log for 5,000 customers;
4. measures how good the current rules are, compared with the best possible.
""")

code(r"""
import inspect
import numpy as np
import pandas as pd
from IPython.display import Markdown, display

from nbe_demo import generator as g, dp, history, policies as P

pd.set_option("display.precision", 3)
pd.set_option("display.max_columns", 30)

def show(fn):
    display(Markdown(f"```python\n{inspect.getsource(fn)}```"))
""")

md(r"""
## 1. DemoTel's current rules

The rules only use what DemoTel can see: the customer's variables, and what happened so far in the journey.
""")

code(r"""
pd.DataFrame(P.RULES_TABLE, columns=["when", "condition (first match wins)", "action"])
""")

code(r"""
show(P.rules_choice)
""")

md(r"""
These rules are reasonable-looking: a strong discount for unhappy customers, upgrades for those who need them,
a cheaper follow-up for those who did not answer, and stop after two unanswered contacts.
The rules never send the survey themselves, but they use its answer when there is one.

## 2. A survey programme, a little randomness, and why we record them

If DemoTel always followed the rules, the log would never show, for example, a survey sent to a customer
with complaints, or a speed upgrade offered to someone who uses little data. No method could learn what those actions do.

So the history was produced with two sources of variety:

1. **A routine satisfaction survey.** Like many operators, DemoTel sends its 0–10 survey to a **random 20%** of customers,
   as their first contact. The rules then use the answers.
2. **A little chance.** For every other decision, DemoTel **let chance decide 20% of the time** (ε = 0.2):
   instead of the rule's action, any of the 8 actions, equally likely.

The probability that this policy chose a given action:

| decision | case | probability |
|---|---|---|
| first contact | the rule's action | 0.8 × (0.8 + 0.2/8) = **0.66** |
| first contact | the survey | 0.2 + 0.8 × 0.2/8 = **0.22** |
| first contact | any other action | 0.8 × 0.2/8 = **0.02** |
| later contacts | the rule's action | 0.8 + 0.2/8 = **0.825** |
| later contacts | any other action | 0.2/8 = **0.025** |

Each row of the log stores this number in a column called **`propensity`**. It looks like a detail,
but it is what makes it possible, later, to estimate the value of a new policy from this log alone,
before trying it on real customers.
""")

code(r"""
show(P.logging_policy)
""")

md(r"""
## 3. One journey at a time

Here are the journeys of our four example customers, simulated once under these rules.
Each row is one decision. Read it left to right: what DemoTel knew, what it did, with which probability, and what happened.
""")

code(r"""
COLUMNS = ["customer_id", "t", "contacts", "anchored", "survey_class", "last_action", "last_outcome",
           "action", "propensity", "outcome", "survey_score", "euros", "done", "end_euros"]

examples = g.example_customers()
examples.index.name = "customer_id"
ex_log, ex_truth = history.simulate_journeys(examples, P.logging_policy(), seed=7)
ex_log[COLUMNS]
""")

code(r"""
ex_truth
""")

md(r"""
- `t` counts the decisions: 0, 1, 2. A journey stops early if the customer renews, upgrades or leaves (`done`).
- `contacts`, `anchored`, `survey_class`, `last_action`, `last_outcome` are the **state**: what DemoTel knew before deciding.
- `propensity` is the probability from the table in section 2: high when the rule decided, 0.22 for the survey programme, low when chance did.
- `end_euros` is filled only on the last row of a journey that ended undecided: what the customer then brought by staying
  month-to-month for a year (0 if they left).
- The second table is the **truth** that DemoTel never sees: the hidden class, and the discounted return of the journey
  ($\text{euros}_0 + 0.95\,\text{euros}_1 + 0.95^2\,\text{euros}_2 + 0.95^3\,\text{end euros}$).

## 4. The historical log: 5,000 customers
""")

code(r"""
customers = g.make_customers(5000, seed=2024)
log, truth = history.simulate_journeys(customers, P.logging_policy(), seed=2024)
print(f"{len(customers):,} customers, {len(log):,} rows (decisions)")
log[COLUMNS].head(10)
""")

code(r"""
pd.DataFrame({
    "journeys": log.groupby("customer_id").size().value_counts().sort_index(),
}).rename_axis("decisions per journey")
""")

code(r"""
log["decided_by"] = np.select([log["propensity"] > 0.5, np.isclose(log["propensity"], 0.22)],
                               ["rule", "survey programme"], "chance")
pd.crosstab(log["action"], log["decided_by"], margins=True)
""")

md(r"""
The rules use some actions a lot and others almost never. The `chance` column is how the log learns about
everything else, and the survey programme gives it about a thousand surveys. The surveys labelled `chance` come from the
later contacts, where only chance can choose them.
""")

code(r"""
log["outcome"].value_counts(normalize=True).rename("share of rows")
""")

md(r"""
## 5. What is in the log, and what is not

The hidden class is **not** in the log. DemoTel only learns it for the customers who answered a survey, through `survey_score`.
""")

code(r"""
answered = log[log["survey_score"].notna()].merge(truth, left_on="customer_id", right_index=True)
print(f"customers who answered a survey: {answered.customer_id.nunique()} of {len(customers):,}")
pd.crosstab(answered["survey_score"].astype(int), answered["true_class"])
""")

md(r"""
For the customers who answered, the score agrees with the hidden class (9–10 promoter, 7–8 passive, 0–6 detractor).
For everyone else, the class stays hidden. This is the realistic situation: the methods will have to work with what DemoTel sees.

## 6. How good are DemoTel's current rules?

Because our simulator knows the truth, we can compute the **exact value** of any policy on these 5,000 customers
(the same dynamic programming as in part 2, run for all customers at once). We compare:

- **optimal**: the best possible policy (part 2);
- **greedy**: always the action with the highest expected euros now, using the true probabilities;
- **never contact**;
- **rules**: the rules exactly (ε = 0);
- **logging policy**: rules + survey programme + 20% chance, the policy that generated the log.

We also check the log against the truth: the average return of the logged journeys should match the exact value
of the policy that generated them.
""")

code(r"""
policies = {
    "optimal": None,
    "greedy (true probabilities)": P.greedy_policy,
    "never contact": P.never_policy,
    "rules": P.rules_policy(0.0),
    "logging policy (the log)": P.logging_policy(),
}
value = {name: dp.evaluate_population(customers, pol)[0].mean() for name, pol in policies.items()}
best = value["optimal"]
comparison = pd.DataFrame({
    "value per customer (€)": value,
    "% of optimal": {k: 100 * v / best for k, v in value.items()},
}).round(1)
comparison
""")

code(r"""
ret = truth["discounted_return"]
ci = 1.96 * ret.std() / np.sqrt(len(ret))
print(f"average return in the log:  {ret.mean():.1f} € ± {ci:.1f} (95% interval)")
print(f"exact value of that policy: {value['logging policy (the log)']:.1f} €")
""")

md(r"""
Three things stand out:

1. **The log agrees with the truth.** The average return of the logged journeys falls within its interval around the exact value
   of the logging policy. This checks the simulator and the exact calculation against each other.
2. **DemoTel's rules do slightly worse than never contacting anyone.** They give discounts to many customers who would have
   stayed anyway. This is a common and expensive finding in practice when retention campaigns are not measured against a
   group that was not contacted.
3. **There is a lot of room for improvement**: the optimal policy is worth clearly more than both. The greedy policy, even with
   the true probabilities, recovers only a small part of that gap. The next notebooks try to close it, learning only from the log.

## Questions for you

1. Without the survey programme and with ε = 0, which actions would never appear in the log? What would that mean for a
   method that tries to learn their value?
2. A row has `propensity` = 0.02. What does that tell you about how that action was chosen? Why might such rows be
   especially valuable, and especially risky, for learning?
3. The rules do worse than doing nothing. Which single rule would you change first, and how would you check, using only the log,
   that the change helps?

**Next (part 4):** the first learning method. A supervised model predicts the euros of one contact from the log,
and a policy picks the action with the highest prediction: the greedy approach, learned from data.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "part_03_historical_data.ipynb")
