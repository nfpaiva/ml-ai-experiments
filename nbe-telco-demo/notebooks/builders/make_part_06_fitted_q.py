"""Builds notebooks/part_06_fitted_q.ipynb. Then execute it:

    python notebooks/builders/make_part_06_fitted_q.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/part_06_fitted_q.ipynb
"""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Part 6: learning sequences, fitted Q iteration

**The use case.** Parts 4 and 5 learned the euros of **one** contact, and so could never value the survey:
its value only appears at the next step. We want a model that learns, **from the historical log alone**,
the value of an action **in sequence**: the euros now, plus what the best next steps will bring.

Part 2 computed that value exactly by working backwards, because it knew the true probabilities.
**Fitted Q iteration** (FQI) does the same thing with a model trained on the log instead of the true probabilities.
""")

code(r"""
import numpy as np
import pandas as pd

from nbe_demo import generator as g, dp, history, policies as P, features as F, fitted_q as FQ

pd.set_option("display.precision", 1)
pd.set_option("display.max_columns", 30)

customers = g.make_customers(5000, seed=2024)                       # the same log as in parts 3 and 4
log, truth = history.simulate_journeys(customers, P.logging_policy(), seed=2024)
print(f"{len(log):,} rows")
""")

md(r"""
## 1. The idea: change the target, not the model

The model and the inputs are the same as in part 4 (customer, state and action variables, gradient-boosted trees).
Only the **target** $y$ of each row changes:

$$ y = \text{euros of the step} + \gamma \times \max_{\text{next action}} Q_{\text{previous round}}(\text{next state}, \text{next action}) $$

| piece | where it comes from |
|---|---|
| euros of the step | the log |
| next state | the next row of the same customer in the log |
| $\max Q_{\text{previous round}}$ | the model of the previous round, **frozen**: we ask it for the value of every possible next action and keep the best |
| $\gamma = 0.95$ | the discount factor: a euro one step later is worth 0.95 euros now |

Three special cases:

- the step **ended the journey** (renewal, upgrade, churn): there is no next state, the next value is 0;
- it was the **last decision** and the customer stayed undecided: the next value is what they brought by staying
  (`end_euros` in the log), which is observed, not predicted;
- in **round 1**, there is no previous model yet ($Q_0 = 0$): the target is just the euros of the step. **Round 1 is the greedy model of part 4.**

Each round trains a new model on the same rows, with targets built from the previous round's model. With three decisions per
journey, value needs about three rounds to travel from the end of a journey back to its first decision.
""")

code(r"""
models, hist = FQ.fit(log, rounds=4)
print("rounds trained:", len(models))
""")

md(r"""
## 2. Round by round, for six journeys

We follow six customers from the log. For each row (one decision), the table shows the euros of the step,
the `end_euros` (only on the last row of an undecided journey), and the target $y$ in each round.
""")

code(r"""
def first_customer(mask):
    return log.loc[mask, "customer_id"].iloc[0]

chosen = {
    "survey, promoter, then upgrade": first_customer(
        (log.t == 1) & (log.survey_class == "promoter") & (log.outcome == "upgrade")),
    "survey, detractor, then discount renewal": first_customer(
        (log.t == 1) & (log.survey_class == "detractor") & (log.outcome == "renew")),
    "renews at the first contact": first_customer((log.t == 0) & (log.outcome == "renew")),
    "upgrades at the second contact": first_customer(
        (log.t == 1) & (log.outcome == "upgrade") & (log.survey_class == "")),
    "undecided, then stays": first_customer((log.end_euros > 0)),
    "leaves after two contacts": first_customer((log.t == 1) & (log.outcome == "churn")),
}
wide = hist.pivot_table(index=["customer_id", "t"], columns="round", values="y").add_prefix("y round ")
rows = (log.set_index(["customer_id", "t"])[["action", "outcome", "euros", "end_euros"]]
        .join(wide).loc[list(chosen.values())])
labels = {v: k for k, v in chosen.items()}
rows.insert(0, "journey", [labels[c] for c, _ in rows.index])
rows
""")

md(r"""
Read one journey across the rounds, for example the first one (survey answered by a promoter, then an upgrade):

- **Round 1**: the survey row has $y \approx -0.1$, just its cost. The upgrade row has $y \approx +255$.
- **Round 2**: the survey row's target now includes $0.95 \times$ the best predicted value of the state *after* the survey,
  "promoter known". The round-1 model already knows that, in that state, an upgrade call is worth a lot. So the survey row's
  $y$ jumps, even though the survey itself earned nothing.
- **Rounds 3 and 4**: the targets settle. Value has travelled back from the upgrade to the survey that made it possible.

The same mechanism also works against an action: a row whose next state is poor (for example after a refused discount,
when the customer is anchored) gets a lower target than its own euros would suggest.

To see exactly how one target is built, here is one journey with the **next value** used in each round:
""")

code(r"""
c = chosen["survey, promoter, then upgrade"]
detail = hist[hist.customer_id == c].pivot_table(index=["t", "action", "outcome", "euros", "end_euros"],
                                                 columns="round", values=["next_value", "y"])
detail
""")

md(r"""
For each row and round: $y = \text{euros} + 0.95 \times \text{end\_euros} + 0.95 \times \text{next\_value}$.
The next value of round $k$ is the best prediction of the round $k-1$ model at the next row's state.

## 3. How the value of each first action emerges

Now we ask each round's model for the value of every first action, for Diogo and Ana, and compare with the true
values in sequence from part 2.
""")

code(r"""
examples = g.example_customers()
start = dict(t=0, contacts=0, anchored=False, known_class="", last_action="", last_outcome="")

def emergence(name):
    c = examples.loc[[name]].reset_index(drop=True)
    s = F.node_state(1, start)
    table = pd.DataFrame({f"round {k}": F.predict_all_actions(m, c, s)[0] for k, m in enumerate(models, 1)},
                         index=F.ACTION_NAMES)
    table["true value (part 2)"] = dp.action_values(examples.loc[name])["sequence"]
    return table

emergence("Diogo")
""")

code(r"""
emergence("Ana")
""")

md(r"""
In round 1, the survey is worth about nothing for Diogo, exactly as in part 4. From round 2 onwards, its value rises
towards its true value in sequence, and the 30% discount call falls behind the others. The values in round 1 are small
because they only count one step; from round 3 on, they have the same scale as the true values, because they include
the rest of the journey and the end value.

The model is not perfect: some values are off by 10 to 20 euros, and the order of actions that are close in value can be wrong.
For Diogo, round 4 puts the survey first, like the truth. For Ana, it puts `no_contact` slightly ahead of the speed upgrade call,
which is truly about 11 € better. What matters for the decisions is the **order** of the actions, and that is where it improves the most.

## 4. How good is the learned policy?

The FQI policy picks, at every decision, the action with the highest predicted value. We evaluate the policy of each round
exactly, on 1,000 new customers, next to the other policies.
""")

code(r"""
new_customers = g.make_customers(1000, seed=2025)
policies = {
    "optimal": None,
    **{f"fitted Q, round {k}": F.model_policy(m) for k, m in enumerate(models, 1)},
    "greedy (true probabilities)": P.greedy_policy,
    "never contact": P.never_policy,
    "rules": P.rules_policy(0.0),
    "logging policy": P.logging_policy(),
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
- **Round 1** is the greedy model learned from the log: it sits with the greedy policies.
- From **round 2 or 3**, the policy uses sequences: it beats the greedy policy that knows the true probabilities,
  learning only from DemoTel's log.

What does it choose first?
""")

code(r"""
start_new = F.node_state(len(new_customers), start)
fqi_first = np.array(F.ACTION_NAMES)[F.predict_all_actions(models[-1], new_customers.reset_index(drop=True), start_new).argmax(1)]
optimal_first = np.array(F.ACTION_NAMES)[results["optimal"][1].argmax(axis=1)]
pd.crosstab(pd.Series(optimal_first, name="optimal first action"),
            pd.Series(fqi_first, name="fitted Q first action (round 4)"), margins=True)
""")

md(r"""
Unlike every method so far, fitted Q **uses the survey** as a first action. It does not always agree with the optimal policy
on *which* customers to ask, but it has learned that asking can be worth it.

## 5. The discount factor γ

$\gamma$ says how much a euro at the next step is worth compared with a euro now.

- $\gamma = 0$: the next value is ignored, the target is the euros of the step. Fitted Q **becomes the greedy model**.
- $\gamma$ close to 1: future euros count almost fully. The model values long-term effects, but its targets
  stack more predicted values, so they are noisier.

Here, each step is a few weeks apart, so $\gamma = 0.95$ mostly says "a euro later is a little less certain than a euro now".
The *true* values in part 2 used the same $\gamma$, so the comparison is fair.

## 6. A known risk: overestimation

Each target uses the **maximum** of the predicted values over the next actions. The predictions have errors, and the maximum
tends to pick the action whose error happens to be positive. So the targets are, on average, **too optimistic**,
and the optimism accumulates over the rounds.

We can see it by comparing what the model *believes* its policy is worth (the predicted value of its best first action)
with what the policy is *actually* worth (its exact value):
""")

code(r"""
over = {}
for k, m in enumerate(models, 1):
    believed = F.predict_all_actions(m, new_customers.reset_index(drop=True), start_new).max(axis=1).mean()
    actual = value[f"fitted Q, round {k}"]
    over[f"round {k}"] = {"believed value (€)": believed, "actual value (€)": actual, "optimism (€)": believed - actual}
pd.DataFrame(over).T.round(1)
""")

md(r"""
In rounds 1 and 2 the believed value is too small, because it does not yet count the whole journey. From round 3, the model believes
its policy is worth more than it really is. Here the optimism is small, a few euros, because the log is large and journeys are short;
with less data, longer journeys or more actions it grows quickly. This is why, before launching a policy learned this way, DemoTel should
**not** trust the model's own estimate of its value. It needs an independent estimate, computed from the log: that is part 7.

Common remedies, which we do not implement here: average several models (an ensemble) and take a cautious value,
or use one model to choose the best next action and another to value it ("double" Q-learning).

## Questions for you

1. In the table of section 2, why does the target of a row that ends the journey (for example a renewal) not change
   between rounds?
2. Set $\gamma = 0$. Which part of this notebook would give exactly the same result as part 4?
3. The FQI policy sometimes asks the survey to customers for whom the optimal policy would not. Looking at section 6,
   why might the model be especially optimistic about the survey?
4. Fitted Q learned from a log in which 20% of customers received the survey. What do you expect if that share were 2%?

**Next (part 7):** off-policy evaluation. Before launching the fitted Q policy, estimate its value **from the log alone**, with IPS
and doubly robust estimators, and check the estimates against the truth.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "part_06_fitted_q.ipynb")
