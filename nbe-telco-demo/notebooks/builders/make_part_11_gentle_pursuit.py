"""Builds notebooks/part_11_gentle_pursuit.ipynb. Then execute it:

    python notebooks/builders/make_part_11_gentle_pursuit.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/part_11_gentle_pursuit.ipynb
"""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Part 11: case 2, journey 2. Gentle pursuit with a reach budget

Journey 1 (part 8) was about care: a customer with a fault. Journey 2 is its sales counterpart. DemoTel would like to sell a **faster
plan** (EUR 10 more a month) to digital customers who use a lot of data and rarely talk to the company. Every message spends some of
their attention:

- tired customers open less;
- a customer who refuses an offer they did not want may **switch the channel off for good**;
- an open channel the customer actually reads is worth money after the journey: it is how DemoTel will reach them next year.

**Reach is a stock.** Each week DemoTel can spend it (an offer), protect it (wait), or grow it (useful content that the customer opens,
which also makes a later offer more welcome).

Part 8 set five checks a journey must pass before we claim that only a **learned sequence** wins:

| Check | Threshold |
|---|---|
| 1. The optimum is a sequence | the best one-step (greedy) policy reaches at most 90% of the optimum |
| 2. The first move differs | for at least 10% of customers, the optimal first treatment differs from greedy's |
| 3. No hand rule gets close | the best rule a team could write reaches at most 95% |
| 4. It can be learned | fitted Q on a realistic log reaches at least 90%, and beats the best rule |
| 5. We know why | switching the mechanism off closes the gap |

Journey 2 **passes checks 1, 2, 3 and 5, and fails check 4.** The optimum is a sequence, no rule gets close, but fitted Q does not
learn it from a log of realistic size. This notebook shows the failure and explains it. A journey where sequence learning *should* win
and does not is as useful to a team as one where it does: it says where to stop.

As everywhere in the series, the values are **exact**: dynamic programming over DemoTel's belief gives the true value of any policy.
""")

code(r"""
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from nbe_demo import pursuit as p, plots

pd.set_option("display.precision", 2)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 100)
pd.set_option("display.width", 200)
""")

md(r"""
## 1. The customers and what DemoTel knows

Two things are **hidden**: the customer's **interest** in a faster plan (high or low), and the **channel they actually read** (the
app, email, or neither). DemoTel sees signals: data use (heavy users are more often interested), app sessions in the last 30 days, and
how many of the last 10 emails they opened. Bayes' rule turns the signals into a belief, as in parts 1 and 8.
""")

code(r"""
people = p.example_customers()
people[["data_gb", "app_sessions_30d", "email_opens_10", "p_interest_high", "p_reads_app", "p_reads_email", "p_reads_none"]]
""")

md(r"""
How to read it:

- **Ines** uses the app every few days: almost surely an app reader, and a heavy data user, so likely interested.
- **Joao** never opens the app but opens most emails: an email reader.
- **Lara** rarely opens the app or emails: most likely she reads neither, so messages will seldom reach her.
- **Marco** reads email, but uses little data: probably not interested. A campaign aimed at 40 GB or more a month would
  leave him out.

## 2. The treatments and what happens
""")

code(r"""
p.ACTIONS.assign(message=pd.Series(p.ACTION_MESSAGES))
""")

code(r"""
params = pd.DataFrame([
    ("Opens an app message, if they read app / email / none", " / ".join(f"{x:.2f}" for x in p.OPEN["app"])),
    ("Opens an email, if they read app / email / none", " / ".join(f"{x:.2f}" for x in p.OPEN["email"])),
    ("Fatigue: opens multiplied, per offer or call already made", f"x {p.FATIGUE}"),
    ("Accepts an opened offer: high / low interest", " / ".join(f"{x:.2f}" for x in p.ACCEPT)),
    ("Warmth: acceptance x (1 + 0.6 per useful message opened, up to 2)", f"{p.WARM_BOOST}"),
    ("Opts out of the channel after refusing an opened offer: high / low", " / ".join(f"{x:.2f}" for x in p.OPT_OUT)),
    ("  ... multiplied by (1 + 0.5 per offer or call already made)", f"{p.OPT_OUT_GROWTH}"),
    ("Answers a call; accepts on the call: high / low", f"{p.ANSWER}; " + " / ".join(f"{x:.2f}" for x in p.CALL_ACCEPT)),
    ("Offers and calls in the journey, at most", f"{p.CAP}"),
    ("An accepted upgrade (12 months x EUR 10 x 45% margin - EUR 15 set-up)", f"EUR {p.UPGRADE_VALUE:.0f}"),
    ("After 5 weeks: an open channel they read / one they do not", f"EUR {p.REACH_VALUE:.0f} / EUR {p.REACH_OTHER:.0f}"),
    ("After 5 weeks: share of the upgrade still won later, if interested and reachable", f"{p.FUTURE_SALE:.0%}"),
], columns=["parameter (per week unless noted; all invented)", "value"]).set_index("parameter (per week unless noted; all invented)")
params
""")

md(r"""
Three mechanisms could make this a sequence problem (section 8 shows which one does):

- **warmth:** a useful message the customer opens makes a later offer up to twice as likely to be accepted, and tells DemoTel which
  channel they read;
- **fatigue and opt-outs:** every offer makes the next message less likely to be opened, and a refused offer can close the channel,
  and with it the reach value;
- **the end value:** what is left after five weeks (open channels, a later sale) counts as much as what is sold now.

## 3. Five policies on the campaign audience

The audience: digital customers with 40 GB or more a month. We grade policies on 1,000 of them. Values are **value added over leaving
the customer alone** (never contacting them), because a customer left alone still has their reach value.

| Policy | What it does |
|---|---|
| **Today: calendar blast** | offer by email, then by app, then email again, then a telesales call |
| **Good rules** | one useful message in the channel the app signal suggests; switch channel after two unopened messages; offer where the customer opened something, at most twice; one call if nothing was ever opened |
| **Greedy** | each week, the treatment with the best euros this week |
| **One-step + value** | this week's euros plus the customer's value if the journey ended now (reach and a later sale), with the true model |
| **Optimal** | exact dynamic programming over DemoTel's belief |
""")

code(r"""
test = p.make_audience(1_000, seed=1)
t0 = time.time()
V_opt, Q0 = p.solve(test)
V_never, _ = p.solve(test, p.never_policy)
values = {"optimal": V_opt}
for name, pol in [("today: calendar blast", p.today_policy), ("good rules", p.expert_policy),
                  ("greedy", p.greedy_policy), ("one-step + value (true model)", p.clv_policy)]:
    values[name] = p.solve(test, pol)[0]
added = pd.Series({k: (v - V_never).mean() for k, v in values.items()})
OPT = added["optimal"]
summary = pd.DataFrame({"EUR added per customer": added, "% of the optimum": 100 * added / OPT}).sort_values("EUR added per customer")
print(f"{time.time() - t0:.0f}s")
summary
""")

md(r"""
And what each policy does to the customers, exactly (expected shares, not a simulation):
""")

code(r"""
pols = {"today: calendar blast": p.today_policy, "good rules": p.expert_policy, "greedy": p.greedy_policy,
        "one-step + value (true model)": p.clv_policy, "optimal": None}
metrics = pd.DataFrame({k: p.journey_metrics(test, pol) for k, pol in pols.items()}).T
metrics[["bought", "engaged", "opted_out", "keeps_read_channel", "contacts", "commercial_contacts"]]
""")

md(r"""
How to read it (`engaged`: opened at least one message; `keeps_read_channel`: the channel they read is still open at the end):

- The **calendar blast** sells to about 9% and is the worst policy: offers to customers who do not read that channel, tired customers,
  opt-outs.
- The **optimum** sells to about 25%, three times as many, with **more** contacts, not fewer: it starts with useful content, learns
  where the customer reads, and offers there, once the customer is warm.
- **Greedy** and **one-step + value** know the true model and still stay near the good rules: they offer as soon as an offer pays
  this week, and burn channels more often (the most opt-outs, the fewest customers still reachable where they read).

## 4. Checks 1 and 2: the optimum is a sequence
""")

code(r"""
first_opt = Q0.argmax(1)
ctx = p.Context(test)
first_greedy = p.greedy_policy(p.Node(), ctx, ctx.start)
check1 = added["greedy"] / OPT
check2 = (first_opt != first_greedy).mean()
print(f"Check 1: greedy reaches {check1:.0%} of the optimum's value added (threshold: at most 90%)")
print(f"Check 2: the optimal first move differs from greedy's for {check2:.1%} of customers (threshold: at least 10%)")
pd.crosstab(pd.Series(p.ACTIONS.index[first_opt], name="optimal first move"),
            pd.Series(p.ACTIONS.index[first_greedy], name="greedy first move"))
""")

md(r"""
Greedy opens with an offer or a call, because only those can earn money this week. For four customers in five the optimum opens with
**useful content**, in the channel the signals point to; when it does offer first, it uses the other channel from greedy, or makes an
offer where greedy would call. Both checks pass by a wide margin. Check 1 also passes against the stronger one-step policy of section 3, which knows the true model
and counts the end value: it reaches 61% (on journey 1 the same kind of policy reached 97%).

## 5. Check 3: the best rule a team could write

A team would not write a single rule. We search a **family** of 486 plans: which channel (always app, always email, or app above a
threshold of sessions), how to open (an offer, or one or two useful messages first), when to switch channel, whether and when to call,
and how many offers at most. Then we let the rule differ in up to **four segments** (two splits at the median of a signal), and we
pick the best combination **knowing every plan's true value**. That flatters rules: a real team would have to estimate those values.
""")

code(r"""
t0 = time.time()
family = p.rule_family()
plan_values = np.column_stack([p.solve(test, pol)[0] for _, pol in family])
best_total, best_desc, _ = p.best_rule(test, plan_values, family)
check3 = (best_total - V_never.mean()) / OPT
print(f"{len(family)} plans, {time.time() - t0:.0f}s")
print(f"Check 3: the best segmented rule reaches {check3:.0%} of the optimum (threshold: at most 95%)")
pd.DataFrame(best_desc, columns=["segment", "plan"])
""")

md(r"""
Each plan reads: channel (app, email, or app if sessions reach a threshold), how to open, how many useful messages opened before an
offer, switch channel after how many unopened messages (None: never), the call rule, and the most offers. The best rule a team could
write, chosen with perfect hindsight, gets about 85% of the way. Check 3 passes: there is real value in a sequence that rules
cannot express, because the right next step depends on what the customer opened, ignored or refused, in combinations a rule does not split.

## 6. Check 4: can it be learned from a log?

DemoTel logs journeys under the **good rules with 30% of the treatments drawn at random**, recording each propensity, as in parts 3 and
8. Then it learns from the log:

- **fitted Q iteration** (part 6): the value of each treatment in each journey state, round by round, with boosted trees;
- a **learned one-step value model**: the return of each treatment under the logging policy, choose the best. This is what won on
  journey 1 (part 8, section 9).

We grade both, exactly, on the same 1,000 test customers, with logs of 20,000, 60,000 and 200,000 journeys. The largest takes several
minutes per log, and each size is learned from `RUNS` separate logs, because one log is one draw: set `SIZES` to the first
two and `RUNS = 1` for a quick run.
""")

code(r"""
SIZES = [20_000, 60_000, 200_000]
RUNS = 3          # logs per size, each with its own customers and random draws

logging_value = (p.solve(test, p.experiment_policy)[0] - V_never).mean()
curve, kept = p.learning_curve(test, SIZES, seeds=RUNS)
curve["share"] = curve["added"] / OPT
by_size = curve.groupby(["method", "journeys"])["share"].agg(["mean", "min", "max"])
by_size.style.format("{:.0%}")
""")

code(r"""
fig, ax = plt.subplots(figsize=(7.5, 4))
for name, color in [("fitted Q", plots.SEQUENCE_COLOR), ("learned one-step + value", plots.IMMEDIATE_COLOR)]:
    c = curve[curve["method"] == name]
    ax.scatter(c["journeys"], 100 * c["share"], color=color, alpha=0.45, s=22)
    mean = c.groupby("journeys")["share"].mean()
    ax.plot(mean.index, 100 * mean, marker="o", color=color, label=f"{name} (mean of {RUNS} logs; dots: each log)")
for y, label in [(100 * check3, "best hand rule (with hindsight)"), (100 * added["good rules"] / OPT, "good rules"),
                 (100 * logging_value / OPT, "logging policy"), (90, "check 4 threshold")]:
    ax.axhline(y, color=plots.TEXT_2, linewidth=1, linestyle=":" if label != "check 4 threshold" else "--")
    ax.text(SIZES[0], y + 1.2, label, color=plots.TEXT_2, fontsize=8)
ax.set_xscale("log")
ax.minorticks_off()
ax.set_xticks(SIZES, [f"{n:,}" for n in SIZES])
ax.set_xlabel("journeys in the log", color=plots.TEXT_2)
ax.set_ylabel("% of the optimum's value added", color=plots.TEXT_2)
ax.set_ylim(0, 105)
ax.legend(frameon=False, loc="lower right")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
plt.show()
""")

md(r"""
How to read it: each dot is one log, with its own customers and its own random draws; the line joins the means.

- **One log is one draw.** With 20,000 journeys, fitted Q lands anywhere between 57% and 73%, and the learned one-step model between
  14% and 53%. A single run would have told a different story each time.
- **Fitted Q improves from 20,000 to 60,000 journeys and then stops.** The mean is 77% at 60,000 and 77% at 200,000, and none of the
  six larger logs goes above 79%.
- It stays **below 90%** and **below the best hand rule** (85%). The learned one-step model, which won on journey 1, is worse at
  every size. **Check 4 fails.**

The plateau matters. If the only problem were noise, more journeys would keep helping, slowly. A curve that flattens says that more of
the **same** log is not the fix: either the log does not contain the evidence the learner needs, or the learner cannot use it.

200,000 journeys is a large log for one campaign to one segment. A team that built fitted Q for this journey would ship something
worse than a rule it could have written, and tested, in a few weeks.

## 7. Why it fails

### The signal is small and the noise is large

Fitted Q learns the value of each treatment from the euros that followed it in the log. How different are the treatments, and how
noisy are the euros?
""")

code(r"""
gaps = np.sort(Q0, axis=1)
log = kept["log"]
log_returns = log.groupby("customer_id")["discounted"].sum()
print(f"Best minus second-best first move, true: median EUR {np.median(gaps[:, -1] - gaps[:, -2]):.2f} per customer")
print(f"Return of one logged journey: mean EUR {log_returns.mean():.1f}, standard deviation EUR {log_returns.std():.1f}")
print(f"Journeys needed to see a EUR 0.50 difference at 2 standard errors, for one kind of customer: "
      f"{int((2 * log_returns.std() / 0.5) ** 2):,} per treatment")
""")

md(r"""
The right first move is worth under a euro more than the second-best one; one journey's euros vary by nearly EUR 20, because a sale
is worth EUR 39 and most customers do not buy. To tell the two apart, a learner needs thousands of journeys **for each kind of customer
and each treatment** and the journey has five weeks of treatments, each conditioned on what happened before.

### What fitted Q believes at the start
""")

code(r"""
fq = kept["models"]["fitted Q"]
nodes = pd.DataFrame([p.Node().__dict__] * len(test))
cust = test.reset_index(drop=True)
q_hat = np.column_stack([fq.predict(p.design(cust, nodes, np.full(len(test), a))) for a in range(p.A)])
start = pd.DataFrame({"true value (DP)": Q0.mean(0), "fitted Q's estimate": q_hat.mean(0)}, index=p.ACTIONS.index)
start["first move, optimal"] = pd.Series(p.ACTIONS.index[Q0.argmax(1)]).value_counts().reindex(p.ACTIONS.index, fill_value=0).to_numpy()
start["first move, fitted Q"] = pd.Series(p.ACTIONS.index[q_hat.argmax(1)]).value_counts().reindex(p.ACTIONS.index, fill_value=0).to_numpy()
start
""")

md(r"""
How to read it: the first two columns are the mean value of opening the journey with each treatment, true and estimated; the last two
count the customers whose first move is each treatment. On average fitted Q is close, within half a euro, and it has learned the main
lesson: **content first**, in the right channel, for about four customers in five. What it gets wrong are the **offers**: it offers by
app to customers whose best opening offer is by email, and it calls some customers first, which the optimum never does. These are
errors of a few tens of cents on values of about EUR 25, but where treatments are that close, a few tens of cents decide the ranking,
and they repeat at every week of the journey.

### The log rarely contains the optimal sequence
""")

code(r"""
openings = log[log["t"] < 2].pivot(index="customer_id", columns="t", values="action").dropna()
first_two = openings[0] + " → " + openings[1]
print("The most frequent opening pairs in the 200,000-journey log:")
print(first_two.value_counts(normalize=True).head(6).round(3).to_string())
""")

md(r"""
The logging policy is the good rules plus 30% random treatments, so the log is dominated by the rules' own openings. Each week the
random 30% is spread over up to six treatments, so a given departure from the rules over two or three weeks is rare, and many of
those departures are poor moves (a call in week 1, an offer to a customer who never opened anything). Fitted Q can only learn about
sequences that appear in the log often enough, with outcomes that differ by enough. That is the likely reason the curve flattens: 200,000 journeys
logged the same way add more of the openings the log already has, not the ones it lacks. Exercise 1 tests it.

## 8. Check 5: we know why

If warmth and reach are what make this a sequence problem, switching them off should close the gap between the optimum and the best
one-step policy (one-step + value with the true model). We switch each mechanism off and recompute both, exactly.
""")

code(r"""
from contextlib import contextmanager

@contextmanager
def mechanism_off(**params):
    old = {k: getattr(p, k) for k in params}
    try:
        for k, v in params.items():
            setattr(p, k, v)
        yield
    finally:
        for k, v in old.items():
            setattr(p, k, v)

ablations = {
    "all mechanisms on": {},
    "no warmth": dict(WARM_BOOST=0.0),
    "no fatigue, no opt-outs": dict(FATIGUE=1.0, OPT_OUT=np.zeros(2)),
    "no warmth, no fatigue, no opt-outs": dict(WARM_BOOST=0.0, FATIGUE=1.0, OPT_OUT=np.zeros(2)),
}
small = test.iloc[:300]
rows = {}
t0 = time.time()
for name, params in ablations.items():
    with mechanism_off(**params):
        never = p.solve(small, p.never_policy)[0]
        opt = (p.solve(small)[0] - never).mean()
        one = (p.solve(small, p.clv_policy)[0] - never).mean()
    rows[name] = {"optimal, EUR added": opt, "one-step + value, EUR added": one, "one-step as % of optimal": 100 * one / opt}
print(f"{time.time() - t0:.0f}s")
pd.DataFrame(rows).T
""")

md(r"""
How to read it: with every mechanism on, a one-step policy that knows the true model gets about 60% of the optimum on these 300
customers. Switch off **warmth** and the gap closes: one-step gets 98% or more. Switch off fatigue and opt-outs but keep warmth, and the
gap stays: without them every policy earns more, because contacts become free, but the order still matters. So **warmth is the
mechanism**: a useful message opened now makes next week's offer more welcome, and only a policy that looks ahead pays for it. Fatigue
and opt-outs make contacts costly; they do not, on their own, make this a sequence problem. Check 5 passes.

## 9. The five checks, and what to do with journey 2
""")

code(r"""
fq_share = by_size.loc["fitted Q", "mean"]
checks = pd.DataFrame([
    ("1. The optimum is a sequence", "greedy at most 90%", f"{check1:.0%}", check1 <= 0.90),
    ("2. The first move differs", "at least 10% of customers", f"{check2:.1%}", check2 >= 0.10),
    ("3. No hand rule gets close", "best rule at most 95%", f"{check3:.0%}", check3 <= 0.95),
    ("4. It can be learned", "fitted Q at least 90% and above the best rule",
     ", ".join(f"{v:.0%} at {n:,}" for n, v in fq_share.items()) + " (means)",
     (fq_share.max() >= 0.90) and (fq_share.max() > check3)),
    ("5. We know why", "one-step at least 95% without warmth", f"{rows['no warmth']['one-step as % of optimal']:.0f}%",
     rows["no warmth"]["one-step as % of optimal"] >= 95),
], columns=["check", "threshold", "result", "passes"]).set_index("check")
checks
""")

md(r"""
**What DemoTel should do with journey 2.** The sequence matters (checks 1 to 3), so the calendar blast leaves a lot on the table: the
good rules already double its value. But a learned sequence is not the way to get the rest, at this volume:

1. **Deploy a good rule and test it.** The content-first rules are easy to explain and to run, and a holdout test can measure them.
2. **Tune the rule, not a value function.** A handful of choices (channel threshold, how many useful messages first, when to switch,
   how many offers) can be tuned with experiments, as in part 10, or with a bandit over plans.
3. **Keep the log honest.** Logged propensities let DemoTel revisit learning later, when volumes or methods change.

The general lesson, for the seminar: **a sequence problem is not automatically a learning problem.** Learning pays when the differences
between treatments are large compared with the noise in what follows them, and when the log explores the sequences that matter.
Journey 1 had large differences (a EUR 50 technician against weeks of an open fault). Journey 2 has small ones, spread over five weeks.

## Exercises

1. **Explore offers more.** Change the logging policy so that the random 30% favours offers after an opened message. Does fitted Q
   improve at 60,000 journeys? What does the extra exploration cost while the log is collected?
2. **Learn the model, not the values.** The journey has a dozen parameters (open rates, acceptance, fatigue, opt-out). Estimate them
   from the log by counting, plug them into `p.solve`, and grade the resulting policy. How close does it get with 20,000 journeys?
   Why might this work where fitted Q fails, and what would make it fail in practice?
3. **A bandit over plans.** Treat the 486 plans as arms. How many customers does Thompson sampling (part 5) need to find a plan within
   5% of the best?
4. **A bigger prize.** Double the value of an upgrade (`p.UPGRADE_VALUE`) and rerun checks 1 to 4 with 60,000 journeys. Does the answer
   change? What does that say about which journeys to learn?
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "part_11_gentle_pursuit.ipynb")
