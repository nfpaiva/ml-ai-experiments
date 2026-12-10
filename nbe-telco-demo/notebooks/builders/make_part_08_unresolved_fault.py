"""Builds notebooks/part_08_unresolved_fault.ipynb. Then execute it:

    python notebooks/builders/make_part_08_unresolved_fault.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/part_08_unresolved_fault.ipynb
"""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Part 8: case 2, the customer relationship. Journey 1: an unresolved fault

Parts 1 to 7 made **one kind of decision**: what to offer a customer whose contract is about to end. Case 2 widens the view to the whole
relationship. DemoTel now decides **as things happen to the customer**, and the treatments are not only offers: fixing a fault,
listening, apologising, or doing nothing are treatments too.

A typical *next best action* system scores a catalogue of offers every week and sends the best one. It has four blind spots:

| Blind spot | What it means |
|---|---|
| **Offer-centric** | Only sales and retention offers are actions. Fixing a fault or listening is not in the catalogue. |
| **Myopic** | It values one contact, not what that contact sets up. |
| **Calendar-driven** | It decides on a schedule, not when something happens to the customer. |
| **Siloed** | Sales does not see care: a customer with an open fault still gets the upsell. |

**The journey of this notebook.** A customer calls care because their internet is slow. The agent opens a ticket. Today, care tries a
remote reset and books a technician two weeks later if the fault is still there. Meanwhile, the weekly sales campaign sends the customer
an upgrade email, because nobody told it about the fault. Some of these customers call again, angrier, and some call to cancel. The
retention desk then offers an expensive discount, and saves only some of them.

What could DemoTel do instead? It could read the risk in the call, decide how to fix the fault for *this* customer, close the loop after
the fix, listen with a survey, and treat the customer according to the answer. This notebook builds that journey, computes the best
possible policy exactly, and checks the claim that **only a learned sequence gets close to it**.

Everything below is invented for teaching. DemoTel is a fictional operator.
""")

code(r"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from nbe_demo import fault as f, plots

pd.set_option("display.precision", 2)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 45)
""")

md(r"""
## 1. The call: what DemoTel hears

Every customer in this notebook has just called care about a fault. The call is the **event** that starts the journey.

DemoTel does not see the two things that matter most:

- the customer's **satisfaction class** (promoter, passive, detractor), as in parts 1 to 7. In case 2 it **moves**: while the fault is
  open it drifts down every week;
- the **severity** of the fault: a *minor* fault is fixed by a remote reset, a *major* one only by a technician.

But the call leaves traces. A speech-to-text and text model would turn the call into scores; here we simulate those scores directly as
**noisy signals of the hidden state** (no language model is involved):

| Transcript signal | What it measures | How it is generated |
|---|---|---|
| `frustration` (0 to 1) | tone of the customer | around 0.3 for promoters, 0.5 for passives, 0.7 for detractors, plus noise |
| `complexity` (0 to 1) | how technical the problem sounds | around 0.35 for minor faults, 0.65 for major ones, plus noise |
| `cancel_mention` (yes/no) | the customer mentions leaving | 2% of promoters, 6% of passives, 25% of detractors |

Four customers called this week:
""")

code(r"""
callers = f.example_customers()
callers[["monthly_fee", "tenure_months", "complaints_90d", "device_age_months",
         "frustration", "complexity", "cancel_mention"]]
""")

md(r"""
DemoTel combines its data on the customer (the same prior as in part 1, plus the age of the equipment for the severity) with the
signals, using **Bayes' rule**. The result is DemoTel's **belief** after the call:
""")

code(r"""
belief = callers[["p_promoter", "p_passive", "p_detractor", "p_major"]].rename(columns={
    "p_promoter": "P(promoter)", "p_passive": "P(passive)", "p_detractor": "P(detractor)", "p_major": "P(major fault)"})
belief.assign(at_risk=f.at_risk(callers)).style.format("{:.3f}", subset=list(belief.columns))
""")

md(r"""
How to read it:

- **Eva** sounds calm and her problem sounds simple: almost surely a promoter with a minor fault.
- **Filipe** sounds frustrated, describes a complex problem, and mentioned cancelling: almost surely a detractor with a major fault.
  He also pays the most (75 EUR per month).
- **Gloria** has had two complaints, and her problem sounds complex: likely a major fault, and she is somewhere between passive and detractor.
  She pays the least.
- **Hugo** is in between on everything.

`at_risk` marks the callers this journey is about: P(detractor) above 0.4, or a cancel mention. About one caller in four is at risk.

## 2. The treatments

Each week DemoTel chooses **one** treatment per customer. A treatment has a channel, a content and a cost. Most are not offers:
""")

code(r"""
f.ACTIONS.assign(message=pd.Series(f.ACTION_MESSAGES))
""")

md(r"""
Some treatments can be used only at certain moments: the remote fix and the technician only while the fault is open, the check-in only after
the fix, the survey and the credit once, and at most two upgrade offers.

## 3. What happens each week

Each week, in this order:

1. DemoTel's treatment, and its outcome: the remote fix works or not, the customer answers the survey or not, accepts the offer or not.
2. If the fault is still open, the customer's satisfaction **drifts down** one level with some probability, and the customer may **call care
   again** (each repeat call costs DemoTel 6 EUR).
3. The customer may **call to cancel**. The retention desk saves some of them with a discount that costs DemoTel 60 EUR of margin.
4. A customer who stays pays the week's margin (45% of the monthly fee, divided by 4.33).

After six weeks, the customer is worth up to 12 more months of margin, with a probability of staying that depends on their class and on
whether the fault is fixed. All the numbers, per class:
""")

code(r"""
per_class = pd.DataFrame({
    "drift per open week (to next class down)": [*f.DRIFT_OPEN, 0],
    "repeat care call per week, open": f.CALL_PROB[True],
    "repeat care call per week, fixed": f.CALL_PROB[False],
    "calls to cancel per week, open": f.CANCEL_PROB[True],
    "calls to cancel per week, fixed": f.CANCEL_PROB[False],
    "retention desk saves": f.SAVE_RATE,
    "answers the survey": f.SURVEY_RESPONSE,
    "check-in lifts one class up": f.CHECK_IN_LIFT,
    "credit lifts one class up (half while open)": f.CREDIT_LIFT,
    "accepts the upgrade (x0.25 while open)": f.OFFER_ACCEPT,
    "refused offer drops one class, open": f.OFFER_BACKFIRE[True],
    "stays 12 more months, fault open": f.END_STAY[True],
    "stays 12 more months, fault fixed": f.END_STAY[False],
}, index=f.CLASSES).T
per_class.style.format("{:.3f}")
""")

md(r"""
Money: a technician visit costs 50 EUR, a remote fix 2 EUR, a check-in call 4 EUR, the credit 10 EUR. An accepted upgrade is worth
12 months of +10 EUR at 45% margin minus a 15 EUR set-up, that is 39 EUR. Heavy data users (above 40 GB) are 1.5 times more likely to
accept it, light users 0.6 times.

Three mechanisms make this journey a **sequence** problem:

- an **open fault hurts every week**: drift, repeat calls and cancellations add up, so the *timing* of the fix matters;
- **selling during an open fault backfires**: the offer is rarely accepted and a refusal can drop the class;
- **care treatments lift satisfaction**, but which one is worth it depends on the class, which the **survey** reveals.

## 4. Three ways to handle Filipe

**Today's process** (care and sales do not talk to each other): a remote fix at the call; a technician two weeks later if the fault is still open;
the sales campaign sends the upgrade email in weeks 1 and 3 to everyone.

**Good hand-written rules**: fix first (remote, then a technician the next week if needed), never sell while the fault is open, then send the
survey and treat by the answer (detractor: credit; passive: check-in; promoter: one upgrade offer).

**The optimal policy**: computed exactly by dynamic programming over every possible six-week journey, as in part 2. It uses DemoTel's belief,
and updates it with everything DemoTel observes.

Each table below lists the journeys a policy produces for Filipe, most likely first. `probability` is the chance of that path (among the weeks
he stays), `still_customer` the chance he is still a DemoTel customer at the end of it.
""")

code(r"""
filipe = callers.loc[["Filipe"]]
print("Today's process")
display(f.journey_paths(filipe, f.today_policy))
print("Good hand-written rules")
display(f.journey_paths(filipe, f.expert_policy))
print("Optimal")
display(f.journey_paths(filipe, f.optimal_policy))
""")

md(r"""
- **Today**, Filipe's fault is almost surely major, so the remote fix fails, and the next week he receives an upgrade email while his internet
  is still broken. The technician comes in week 2. He ends the journey with about a 76% chance of still being a customer.
- The **good rules** do not sell while the fault is open, send the technician one week earlier, and close the loop with the survey. About 80%.
- The **optimal** policy reads the call: the fault is very likely major, so it **sends the technician straight away**, skipping a remote fix that
  would only waste a week. Then it apologises with the credit, checks in, and only then asks for the survey. About 90%.

The value of each policy for each caller, in euros over the six weeks plus the value after them:
""")

code(r"""
policies = {"today's process": f.today_policy, "good rules": f.expert_policy,
            "next best action + lifetime value": f.clv_policy, "optimal": None}
values = pd.DataFrame({name: f.solve(callers, pol)[0] for name, pol in policies.items()}, index=callers.index)
values.round(1)
""")

md(r"""
- For **Eva**, every policy is close to the optimum. She is happy and her fault is minor: there is little to win. Rules are fine for her.
- For **Filipe**, today's process is worth less than half of the optimum, and the good rules recover only part of the gap.
- **Gloria** is worth little in any case (she pays 25 EUR a month), but how she is treated still matters relatively a lot.

## 5. A strong opponent: next best action with a lifetime-value score

The third column is a better version of next best action. Each week it chooses the treatment with the best **this week's euros plus the customer's
lifetime value after this week**. It sees churn risk, so it knows that an open fault is bad. It is computed here with the *true* model, so it is
the best a one-step policy can be.

It is nearly optimal for Filipe. For Gloria, it is far from it:
""")

code(r"""
gloria = callers.loc[["Gloria"]]
print("Next best action + lifetime value")
display(f.journey_paths(gloria, f.clv_policy))
print("Optimal")
display(f.journey_paths(gloria, f.optimal_policy))
""")

md(r"""
For Gloria, after the remote fix fails, the one-step policy **never sends the technician**. Looking one week ahead, a 50 EUR visit is not
worth it for a customer who pays 25 EUR a month: the gain in her lifetime value is smaller than the cost. So her fault stays open for five weeks.

The optimal policy sends the technician in week 0, because the fix is what makes the **next five weeks** work: no more drift, no more repeat
calls, then a check-in that can lift her satisfaction, and a survey that tells DemoTel what to do next. That value is spread over several weeks, and a one-step score does not see it.
This is the sequence effect of part 2, in a new setting.

## 6. The at-risk callers: how good can a rule be?

Four customers are anecdotes. We now take **1,000 at-risk callers** and compute every policy's exact value.

To be fair to rules, we do not compare only with the good rules of section 4. We build the **whole family of rules a team could write by hand**
and pick the best one:

- **how to fix**: technician now; remote fix, then a technician from week 1, 2 or 3 if still open; or remote fix only (5 options);
- **follow-up after the fix**: nothing, a check-in, a credit, or the survey followed by one treatment per answer (3 + 4⁴ = 259 options);
- **when to sell**: never, on the campaign calendar, or once after the fix (3 options).

That is **3,885 plans**. A team could also use a different plan in up to four segments, split at the median of DemoTel's risk scores, the fee or
the data use. We pick the plan of each segment **knowing every plan's true value**, which no real team can do. The best rule found this way is an
upper bound on what hand-written rules can achieve.

This cell takes a few minutes.
""")

code(r"""
test = f.make_at_risk_customers(1000, seed=1)
V_opt, Q0_opt = f.solve(test)
results = {"optimal": V_opt.mean()}
for name, pol in [("next best action + lifetime value", f.clv_policy), ("good rules", f.expert_policy),
                  ("today's process", f.today_policy), ("greedy (this week's euros)", f.greedy_policy)]:
    results[name] = f.solve(test, pol)[0].mean()
best_value, best_desc, plan_values = f.best_rule(test)
results["best hand rule (3,885 plans x segments)"] = best_value
print(f"{len(test):,} at-risk callers")
short = {"promoter": "P", "passive": "Pa", "detractor": "D", "none": "no answer"}
pd.DataFrame([dict(segment=seg, fix=plan[0], follow_up=plan[1], sell=plan[2],
                   after_answer=", ".join(f"{short[k]}: {a}" for k, a in zip(f.ANSWER_KEYS, plan[3])) if plan[3] else "")
              for seg, plan in best_desc])
""")

md(r"""
The table above is the best rule: the segments it uses and the plan of each segment. When the follow-up is the survey, `after_answer`
lists the treatment after each answer (P promoter, Pa passive, D detractor).

## 7. Learning it from the log

DemoTel does not know the model above. It has a **log**. Following part 7's lesson, the log must contain the alternatives that a better policy
would use. So in the logging policy DemoTel runs a small **experiment**: in the first week, half of the at-risk callers get a technician straight
away instead of the remote fix. The rest of the journey follows the good rules, and 30% of the treatments are random. Every propensity is recorded.

Fitted Q iteration (part 6) is then trained on 20,000 logged journeys. Its features are the customer's data, the transcript signals,
**DemoTel's risk scores** from section 1 (beliefs about class and severity), and what has happened in the journey so far. Six rounds, one per week.

This cell takes a few minutes.
""")

code(r"""
train = f.make_at_risk_customers(20000, seed=10)
log = f.simulate_journeys(train, f.experiment_policy, seed=11, epsilon=0.3)
print(f"log: {log.customer_id.nunique():,} journeys, {len(log):,} weekly decisions")
model = f.fit_q(log, train)
learned = f.q_policy(model)
V_fq, Q0_fq = f.solve(test, learned)
results["fitted Q (learned from the log)"] = V_fq.mean()
log.head(8)[["customer_id", "t", "open", "action", "propensity", "outcome", "care_call", "cancel_call", "churn", "euros"]]
""")

md(r"""
The fitted Q policy is evaluated **exactly**, with the same dynamic programming as the optimum, on the 1,000 test callers it has never seen.

What does each policy do in the first week?
""")

code(r"""
first = pd.DataFrame({
    "optimal": f.ACTIONS.index[Q0_opt.argmax(1)],
    "fitted Q": f.ACTIONS.index[np.where(np.isfinite(Q0_fq), Q0_fq, -1e9).argmax(1)],
})
pd.crosstab(first["optimal"], first["fitted Q"], margins=True)
""")

md(r"""
Fitted Q starts the journey like the optimum for about 90% of callers. Its main difference: it sends a technician straight away to fewer callers
than the optimum does, and a few callers get a survey or a credit while their fault is still open.

## 8. Policy against optimal, and the five checks
""")

code(r"""
table = pd.DataFrame({"EUR per customer": pd.Series(results)})
table["% of optimal"] = 100 * table["EUR per customer"] / results["optimal"]
table = table.sort_values("EUR per customer", ascending=False)
plots.plot_policy_values(table["EUR per customer"], results["optimal"], highlight="fitted Q (learned from the log)",
                         title="At-risk callers: value of each policy")
plt.show()
table.round(1)
""")

code(r"""
greedy_first = np.array([f.greedy_policy(f.Node(), f.Context(test.iloc[[i]]), f.Context(test.iloc[[i]]).start)[0]
                         for i in range(0, len(test), 10)])
opt_first = Q0_opt.argmax(1)[::10]
share = lambda name: results[name] / results["optimal"]
checks = pd.DataFrame([
    ("1a. the optimum is a sequence", "greedy at most 90% of optimal",
     f"{share('greedy (this week' + chr(39) + 's euros)'):.0%}", share("greedy (this week's euros)") <= 0.9),
    ("1b. ... even against one step with the true lifetime value", "at most 90% of optimal",
     f"{share('next best action + lifetime value'):.0%}", share("next best action + lifetime value") <= 0.9),
    ("2. the first move differs", "optimal first treatment differs from greedy's for at least 10% of callers",
     f"{(greedy_first != opt_first).mean():.0%} of callers", (greedy_first != opt_first).mean() > 0.1),
    ("3. no hand rule gets close", "best hand rule at most 95% of optimal",
     f"{share('best hand rule (3,885 plans x segments)'):.0%}", share("best hand rule (3,885 plans x segments)") <= 0.95),
    ("4. it can be learned", "fitted Q at least 90% of optimal and above the best hand rule",
     f"{share('fitted Q (learned from the log)'):.0%}",
     share("fitted Q (learned from the log)") >= 0.9 and results["fitted Q (learned from the log)"] > best_value),
], columns=["check", "threshold", "result", "passed"])
checks
""")

md(r"""
Check 1 passes against greedy and **fails against the stronger one-step policy** of section 5: with the true lifetime value, one step reaches 97%. The optimum is a sequence, but most of its value is within reach of one well-informed step. Section 9 asks whether that step can be learned.

The fifth check, the **ablation** (switch off the mechanism and the gap should disappear), is the first question below.

## 9. A simpler learner: one-step value models from the same log

Section 5 gave the one-step policy the **true** lifetime value. A real team has to learn it. The simplest way needs no sequence learning:
from the same log, predict **the euros that followed each treatment**, and each week choose the treatment with the best prediction.

- **Learned greedy** predicts this week's euros only (part 4's model, in this journey).
- **Learned one-step + lifetime value** predicts the euros from this week to the end of the journey and beyond, as they happened under the
  policy that wrote the log.

The second one is a single step of improvement on the logging policy. Fitted Q repeats that step for every week of the journey. Both use
the same 20,000 journeys, the same features and the same kind of model.
""")

code(r"""
simple = {"learned greedy (this week's euros)": "immediate", "learned one-step + lifetime value": "return"}
for name, target in simple.items():
    results[name] = f.solve(test, f.q_policy(f.fit_value_model(log, train, target)))[0].mean()
layers = pd.Series(results).loc[["optimal", "next best action + lifetime value", "learned one-step + lifetime value",
                                 "fitted Q (learned from the log)", "best hand rule (3,885 plans x segments)", "good rules",
                                 "today's process", "learned greedy (this week's euros)"]]
pd.DataFrame({"EUR per customer": layers, "% of optimal": 100 * layers / results["optimal"]}).round(1)
""")

md(r"""
How to read it: on this journey the learned one-step model does **better than fitted Q**, with less machinery. Most of what the optimum
does differently from the good rules happens in one decision, the technician in week 0, and the experiment in the log shows that decision's
consequences directly. Fitted Q learns six rounds of estimates on top of each other, and their errors add up.

So check 4 passes (fitted Q beats the best hand rule), and sequence learning is still **not the best investment here**: a simpler learner
gets more from the same log. That is a sixth question worth asking of any journey: does the sequence learner beat a learned one-step model?

**What the experiment cost.** The log exists because half of the callers got a technician in week 0, whatever their risk. Its exact cost,
against running the good rules for everyone:
""")

code(r"""
def first_then_rules(first):
    return lambda node, ctx, w: f._const(ctx, first) if node.t == 0 else f.expert_policy(node, ctx, w)

explore = sum(share * f.solve(test, first_then_rules(first))[0].mean()
              for first, share in [("technician", f.TECH_SHARE), ("remote_fix", 1 - f.TECH_SHARE)])
print(f"good rules: {results['good rules']:.1f} EUR per caller; with the week-0 experiment: {explore:.1f} EUR")
print(f"cost of exploring: {results['good rules'] - explore:.1f} EUR per caller in the experiment")
""")

md(r"""
## 10. What this journey shows

- **Today's process** loses a large share of the value of at-risk callers. Selling during an open fault and fixing it late are expensive.
- **Good hand-written rules** recover part of it. Even the **best rule a team could possibly write** (chosen knowing the truth) stays well below
  the optimum, because the right treatment depends on several signals at once (fault severity, risk, fee) and on what happened earlier in the journey.
- **Fitted Q, learned from a log**, beats the best hand rule. It needed two things: a log that **explored** the alternative (the technician
  experiment) and the **risk scores** from the call. In our first attempt, without them, fitted Q did worse than the good rules.
- The **next best action with a lifetime-value score** comes close to the optimum here, with the *true* model. **Learned from the log**
  (section 9), it still beats fitted Q. The remaining gap to the optimum comes from what one step cannot see: the survey, and treatments
  like Gloria's technician whose value arrives over several weeks.
- So this journey rewards **learning** more than it rewards **sequence** learning. Part 11 looks at a journey with more sequence in it.
- For callers who are **not** at risk, rules get close to the optimum: the good rules reach 96% of it for Eva and 95% for Hugo (section 4).
  Learning is worth it where the customer is at risk.

**The experiment has a cost.** Sending a technician to half the callers in week 0, whatever their risk, is expensive (section 9). Question 2 asks how
small the experiment can be.

## Questions for you

1. **Ablation.** Set `f.DRIFT_OPEN = np.zeros(2)` and make the open-fault probabilities equal to the fixed ones (`CALL_PROB`, `CANCEL_PROB`,
   `END_STAY`), then rerun section 6. How does the gap between the best hand rule and the optimum change? Which mechanism was driving it?
2. **The cost of learning.** Change `f.TECH_SHARE` from 0.5 to 0.2 and rerun section 7. What does the experiment cost per caller (evaluate
   `f.experiment_policy` exactly)? Does fitted Q still learn when to send a technician first?
3. **Reading the call.** Remove the four `p_` columns from `f.CUSTOMER_FEATURES` and retrain fitted Q. What happens, and why can the model not
   simply recover them from the raw transcript signals?
4. The good rules never sell while the fault is open. Look at the optimal journeys of Eva and Hugo: when does the optimum sell, and to whom?
   Write one hand-written rule that captures it.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "part_08_unresolved_fault.ipynb")
