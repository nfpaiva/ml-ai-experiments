"""Builds notebooks/part_04_greedy_immediate.ipynb. Then execute it:

    python notebooks/builders/make_part_04_greedy_immediate.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/part_04_greedy_immediate.ipynb
"""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Part 4: choosing by the immediate effect, learned from the log

**The use case.** DemoTel wants to replace its rules with a model. The most natural first idea:
learn, from the historical log, **how many euros one contact brings**, for a given customer, state and action.
Then, at each decision, pick the action with the highest predicted euros.

This is a standard supervised learning problem, and it is what many "next best action" systems do.
This notebook builds it, and then uses the simulator's truth to show where it falls short, and why.
""")

code(r"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from nbe_demo import generator as g, dp, history, policies as P, features as F

pd.set_option("display.precision", 2)
pd.set_option("display.max_columns", 30)

# the same historical log as in part 3
customers = g.make_customers(5000, seed=2024)
log, truth = history.simulate_journeys(customers, P.logging_policy(), seed=2024)
print(f"{len(log):,} rows")
""")

md(r"""
## 1. The variables

Each row of the log becomes one training example:

| | what | examples |
|---|---|---|
| **X: customer** | what DemoTel knows about the customer | `monthly_fee`, `data_gb`, `complaints_90d`, `segment=…` |
| **X: state** | where the journey is | `t`, `contacts`, `anchored`, `survey=…`, `last_action=…`, `last_outcome=…` |
| **X: action** | the action, described by its variables | `channel=…`, `offer=…`, `discount`, `contact_cost` |
| **y** | the euros of that step | `euros` from the log |

So the model answers: *"for this customer, in this state, if we do this action, how many euros will this step bring?"*
""")

code(r"""
X = F.from_log(log)
y = log["euros"]
print(X.shape[1], "input columns:")
print(list(X.columns))
""")

code(r"""
example_rows = log[["customer_id", "t", "survey_class", "last_outcome", "action", "outcome", "euros"]].head(8).copy()
example_rows = example_rows.rename(columns={"euros": "y (euros of the step)"})
example_rows
""")

md(r"""
Most rows have a small negative `y` (the cost of the contact, nobody decided). A few have a large positive `y`
(a renewal or an upgrade). The model has to learn the **average**: probability of success × value of success − cost.
""")

code(r"""
y.describe(percentiles=[0.5, 0.9, 0.95, 0.99]).to_frame("y").T
""")

md(r"""
## 2. Train the model

We use gradient-boosted trees (`HistGradientBoostingRegressor` from scikit-learn): many small decision trees,
each one correcting the errors of the previous ones. It handles mixed variables and interactions
(for example "discount × price sensitivity") without us writing them by hand.

We keep 20% of the customers aside to check the model on journeys it has not seen.
""")

code(r"""
rng = np.random.default_rng(0)
test_customers = rng.choice(customers.index, size=len(customers) // 5, replace=False)
is_test = log["customer_id"].isin(test_customers).to_numpy()

model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=40, random_state=0)
model.fit(X[~is_test], y[~is_test])

check = pd.DataFrame({"action": log.loc[is_test, "action"], "actual y": y[is_test],
                      "predicted y": model.predict(X[is_test])})
check.groupby("action").agg(rows=("actual y", "size"), actual_mean=("actual y", "mean"),
                            predicted_mean=("predicted y", "mean")).round(1)
""")

md(r"""
On the held-out customers, the average prediction per action is within a few euros of the average outcome.
By the usual supervised-learning standards, the model looks fine.

## 3. Compare with the truth

Our simulator knows the true expected euros of every action (part 1, the "seen by DemoTel" column).
Here are the model's predictions and the truth, at the first decision, for our four example customers.
""")

code(r"""
examples = g.example_customers()
start = F.node_state(len(examples), dict(t=0, contacts=0, anchored=False, known_class="", last_action="", last_outcome=""))
predicted = F.predict_all_actions(model, examples.reset_index(drop=True), start)
true_now = np.array([[g.expected_euros(c, a) for a in g.ACTIONS.index] for _, c in examples.iterrows()])

compare = {}
for i, name in enumerate(examples.index):
    compare[(name, "predicted")] = predicted[i]
    compare[(name, "true")] = true_now[i]
pd.DataFrame(compare, index=g.ACTIONS.index).round(1)
""")

md(r"""
Some predictions are close, some are far off. The largest errors are on the actions the rules gave to particular kinds
of customers: `call_device` (given by the rules to customers with an old phone) and `call_discount_30` (given to customers
with complaints). For Ana, the model predicts 44 € for the device call (truth 24 €); for Diogo, 51 € for the 30% discount
call (truth 31 €). Why?

In the log, most device calls went to customers with an old phone, and most strong discounts to customers with complaints.
The model cannot fully separate the effect of the action from *who received it*.
This is the classic problem of learning from data generated by a policy: the actions were not assigned at random.
The random decisions help, but there are few of them for each situation.

## 4. The greedy policy

The policy is simple: at each decision, predict the euros of all 8 actions, and pick the highest.
""")

code(r"""
greedy_learned = F.model_policy(model, "greedy (learned)")
first = pd.DataFrame({
    "greedy (learned)": np.array(F.ACTION_NAMES)[predicted.argmax(axis=1)],
    "greedy (true probabilities)": np.array(F.ACTION_NAMES)[true_now.argmax(axis=1)],
    "optimal (part 2)": [dp.action_values(c)["sequence"].idxmax() for _, c in examples.iterrows()],
}, index=examples.index)
first.rename_axis("first action")
""")

md(r"""
The learned greedy policy can only ever choose by the immediate effect. The survey brings nothing now,
so **it will never choose it**, whatever the data says.

## 5. How much is the learned policy worth?

We apply it to **2,000 new customers** ("next month's customers") and compute its exact value with the simulator,
next to the other policies.
""")

code(r"""
new_customers = g.make_customers(2000, seed=2025)
policies = {
    "optimal": None,
    "greedy (true probabilities)": P.greedy_policy,
    "greedy (learned from the log)": greedy_learned,
    "never contact": P.never_policy,
    "rules": P.rules_policy(0.0),
}
results = {name: dp.evaluate_population(new_customers, pol) for name, pol in policies.items()}
value = {name: V.mean() for name, (V, Q) in results.items()}
comparison = pd.DataFrame({
    "value per customer (€)": value,
    "% of optimal": {k: 100 * v / value["optimal"] for k, v in value.items()},
}).round(1)
comparison
""")

md(r"""
## 6. Where does it fail?

Compare the first action chosen by the learned greedy policy with the optimal first action, for the same new customers.
""")

code(r"""
start_new = F.node_state(len(new_customers), dict(t=0, contacts=0, anchored=False, known_class="", last_action="", last_outcome=""))
greedy_first = np.array(F.ACTION_NAMES)[F.predict_all_actions(model, new_customers.reset_index(drop=True), start_new).argmax(axis=1)]
optimal_first = np.array(F.ACTION_NAMES)[results["optimal"][1].argmax(axis=1)]
pd.crosstab(pd.Series(optimal_first, name="optimal first action"),
            pd.Series(greedy_first, name="learned greedy first action"), margins=True)
""")

code(r"""
lost = results["optimal"][0] - results["greedy (learned from the log)"][0]
pd.DataFrame({"optimal first action": optimal_first, "euros lost per customer": lost}) \
  .groupby("optimal first action")["euros lost per customer"].agg(["size", "mean", "sum"]).round(1) \
  .rename(columns={"size": "customers", "mean": "lost per customer", "sum": "lost in total"})
""")

md(r"""
Two kinds of mistakes:

1. **It never asks.** For the customers whose best start is the survey, the greedy policy goes straight to an offer
   (often a call). It bets on one offer without knowing whether the customer is happy, and loses about 20 € per customer there.
2. **It does not see the cost of giving away margin.** A renewal with a 30% discount counts as a success *now*,
   even when a better next step was possible.

Neither mistake can be fixed with more data or a better model: the problem is the **target**. The model predicts
the euros of one step, and the policy maximises them. To value the survey, the target must include
**what happens next**. That is what fitted Q iteration does (part 6).

## Questions for you

1. The model's predictions are fine on average per action (section 2) but wrong for specific customers (section 3).
   How can both be true? What does this say about checking a model only with a held-out error?
2. Suppose a perfect model gave the true immediate euros. How much would the greedy policy be worth? (Hint: one row of
   the comparison table.) What does this tell you about where the remaining gap comes from?
3. The model overestimates the device call for customers who do not need a phone. Suggest one change to how the log was
   collected, and one change to how the model is trained, that would reduce this.

**Next (part 5):** a contextual bandit. Instead of learning once from the log, it keeps learning while it acts,
and explores in a smarter way than "20% at random".
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "part_04_greedy_immediate.ipynb")
