"""Builds notebooks/part_05_contextual_bandit.ipynb. Then execute it:

    python notebooks/builders/make_part_05_contextual_bandit.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/part_05_contextual_bandit.ipynb
"""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Part 5: learning while acting, the contextual bandit

**The use case.** In part 4, the model learned once from a log that the rules had generated, and it was poor exactly
where the rules had rarely tried an action. A different approach: let the system **choose and learn at the same time**.
Every new customer is both a decision and a lesson.

This raises the central dilemma of learning by acting:

- **exploit**: pick the action that currently looks best, to earn money now;
- **explore**: sometimes pick another action, to find out whether it is better, and earn more later.

A **contextual bandit** handles this dilemma for one decision at a time, using the customer's variables (the *context*).
Here it decides the **first contact** of each new customer, and learns from the euros of that contact.
""")

code(r"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from nbe_demo import generator as g, dp, bandit as B, plots, policies as P

pd.set_option("display.precision", 2)
""")

md(r"""
## 1. The objects

| | in this notebook |
|---|---|
| **context** $x$ | the customer's variables, standardised, plus a constant 1 |
| **actions** | the same 8 actions |
| **reward** | the euros of the first contact, observed right after the decision |
| **model** | for each action, a linear model of the reward: $\text{euros} \approx w_{\text{action}} \cdot x$ |
| **regret** | for each customer, the true expected euros of the best action minus those of the chosen one |

Regret uses the simulator's truth, so the bandit never sees it: it is our yardstick. A method that learns well
has a **cumulative regret** that grows more and more slowly.

The key ingredient: the model keeps, for each action, **not one set of weights but a distribution** over them
(Bayesian linear regression). Few observations → wide distribution → unsure predictions.
""")

code(r"""
customers = g.make_customers(5000, seed=77)   # the customers arriving, one by one
examples = g.example_customers()
x_ana = B.contexts(examples.loc[["Ana"]])[0]
pd.Series(x_ana, index=["constant", *B.CONTEXT_COLUMNS]).round(2).rename("Ana's context x").to_frame().T
""")

md(r"""
## 2. How the model's beliefs evolve

We run Thompson sampling on the 5,000 arriving customers and take snapshots of the model along the way.
For Ana, here is the predicted euros of four actions (mean ± standard deviation) after 0, 25, 100, 500, 2,000 and 5,000
customers, next to the truth.
""")

code(r"""
ROUNDS = [0, 25, 100, 500, 2000]
run = B.run_online(customers, "thompson", seed=0, snapshots=ROUNDS)
SHOW = ["call_speed_up", "call_discount_30", "call_device", "app_survey"]
true_ana = {a: g.expected_euros(examples.loc["Ana"], a) for a in SHOW}

rows = {}
for k, m in run.attrs["snapshots"].items():
    mean, sd = m.predict(x_ana)
    rows[f"after {k:,} customers"] = {a: f"{mean[B.ACTION_NAMES.index(a)]:6.1f} ± {sd[B.ACTION_NAMES.index(a)]:5.1f}" for a in SHOW}
rows["truth"] = {a: f"{v:6.1f}" for a, v in true_ana.items()}
pd.DataFrame(rows).T
""")

md(r"""
- At the start the model knows nothing: every action is 0 ± 65 (a wide range of plausible values).
- As customers arrive, the means move towards the truth and the ± shrinks, **but only for the actions that get tried**.
  Actions that look bad are tried less, so their ± stays wider: the model remains unsure about them.

## 3. Thompson sampling, one decision

At each decision, Thompson sampling **draws one plausible value per action** from the model's distribution, and picks
the action with the highest draw. Here is one decision for Ana, with the model as it was after 100 customers:
""")

code(r"""
m100 = run.attrs["snapshots"][100]
mean, sd = m100.predict(x_ana)
rng = np.random.default_rng(3)
draw = m100.sample(rng) @ x_ana
one = pd.DataFrame({"mean": mean, "sd": sd, "one draw": draw}, index=B.ACTION_NAMES)
one["chosen"] = np.where(one.index == one["one draw"].idxmax(), "<- picked", "")
one.round(1)
""")

md(r"""
An action with a high mean usually wins the draw (exploit). An action with a lower mean but a wide ± sometimes wins
(explore). So **exploration happens in proportion to uncertainty**, and it fades as the model learns.
Compare with **ε-greedy**, which explores a fixed 10% of the time, at random, forever, even on actions it already knows are bad.

## 4. Three ways to learn, compared

We run three methods on the same 5,000 arriving customers, three times each (different random seeds), and average:

- **Thompson sampling**;
- **ε-greedy**: use the average prediction, but 10% of the time pick a random action;
- **greedy**: always the average prediction's best, never explore.
""")

code(r"""
METHODS = {"Thompson sampling": "thompson", "epsilon-greedy (10% random)": "epsilon-greedy",
           "greedy (no exploration)": "greedy"}
runs = {name: [B.run_online(customers, m, seed=s) for s in range(3)] for name, m in METHODS.items()}
fig = plots.plot_bandit_runs(runs)
plt.show()
""")

code(r"""
def summary(dfs):
    return {
        "cumulative regret (€)": np.mean([d.regret.sum() for d in dfs]),
        "worst run (€)": np.max([d.regret.sum() for d in dfs]),
        "regret per customer, first 1,000": np.mean([d.regret.iloc[:1000].mean() for d in dfs]),
        "regret per customer, last 1,000": np.mean([d.regret.iloc[-1000:].mean() for d in dfs]),
        "% exploring, first 1,000": 100 * np.mean([d.explored.iloc[:1000].mean() for d in dfs]),
        "% exploring, last 1,000": 100 * np.mean([d.explored.iloc[-1000:].mean() for d in dfs]),
    }
pd.DataFrame({name: summary(dfs) for name, dfs in runs.items()}).T.round(1)
""")

md(r"""
- **Greedy without exploration** can get stuck: if an action looks bad early by bad luck, it is never tried again.
  Its regret depends a lot on luck (look at the worst run).
- **ε-greedy** avoids getting stuck, but keeps paying for random exploration forever.
- **Thompson sampling** explores a lot at the start, when it knows little, and less later. It ends with the lowest regret.
  Part of its late "exploration" is switching between actions that are almost equally good, which costs little.

## 5. What did the bandit learn, and what can it not learn?

The bandit is judged on the euros of **one contact**. So, at best, it learns the **greedy** choice of part 4.
Let us check its final choices on 2,000 new customers, and value each first choice **in sequence**
(that choice, followed by the best possible next steps, using part 2's true values).
""")

code(r"""
new_customers = g.make_customers(2000, seed=2025)
V_opt, Q_opt = dp.evaluate_population(new_customers)       # Q_opt[i, a]: first action a, then the best play
idx = {a: i for i, a in enumerate(B.ACTION_NAMES)}

prior = g.class_prior_array(new_customers)
true_now = (np.einsum("nc,naco->nao", prior, g.outcome_probs_array(new_customers))
            * g.outcome_values_array(new_customers)).sum(-1)
start = dict(t=0, contacts=0, anchored=False, known_class="", last_action="", last_outcome="")

first_choices = {
    "optimal": np.array(B.ACTION_NAMES)[Q_opt.argmax(axis=1)],
    "greedy (true probabilities)": np.array(B.ACTION_NAMES)[true_now.argmax(axis=1)],
    **{f"bandit: {name}": B.first_choice(dfs[0].attrs["model"], new_customers) for name, dfs in runs.items()},
    "rules": P.rules_choice(new_customers, start),
    "never contact": np.array(["no_contact"] * len(new_customers)),
}
greedy_true = first_choices["greedy (true probabilities)"]
table = pd.DataFrame({
    name: {
        "value in sequence (€)": Q_opt[np.arange(len(a)), [idx[x] for x in a]].mean(),
        "% of optimal": 100 * Q_opt[np.arange(len(a)), [idx[x] for x in a]].mean() / V_opt.mean(),
        "% same as true greedy": 100 * (a == greedy_true).mean(),
        "% choosing the survey": 100 * (a == "app_survey").mean(),
    } for name, a in first_choices.items()
}).T.round(1)
table
""")

md(r"""
Each row is a first choice followed by the best possible next steps, so the table isolates the quality of the first decision.

The bandits' choices agree with the true greedy choice for most customers, and their value in sequence lands
close to the greedy policy's. They learned the greedy choice well and quickly, without any historical log.
But **none of them chooses the survey**, which the optimal policy uses for about a third of the customers.

Notice also the last row: **doing nothing first**, then playing optimally, beats every greedy first choice.
A greedy first contact spends the customer's patience (fatigue) and often gives away margin; waiting keeps every option open.
The greedy logic cannot see the value of keeping options open.

A bandit solves the **exploration** problem, not the **sequence** problem. Its reward is the euros of one contact,
so an action whose value only appears at the next step is invisible to it, however cleverly it explores.

## Questions for you

1. In the table of section 2, why does the ± of `app_survey` stay wider than that of `call_speed_up`?
2. ε-greedy keeps exploring 10% of the time forever. Propose a simple change to it that would reduce its late regret.
   What would be the risk of that change?
3. Suppose we changed the bandit's reward to "euros of this contact + euros of the rest of the journey". What would
   it then be able to learn, and what new problem would appear? (This is where part 6 starts.)

**Next (part 6):** fitted Q iteration. The target of each row becomes the euros of the step **plus** the value of the best
next action, so that the value of a sequence can emerge from the log.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "part_05_contextual_bandit.ipynb")
