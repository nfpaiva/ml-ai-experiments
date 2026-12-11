"""Builds notebooks/walkthrough_one_customer_by_hand.ipynb. Then execute it:

    python notebooks/builders/make_walkthrough_one_customer_by_hand.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/walkthrough_one_customer_by_hand.ipynb
"""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Walkthrough: one customer, every number by hand

This notebook follows **one customer, Ana**, through **one journey of three calls**, and derives every number that the
other notebooks and the slides use. Nothing appears by magic. Each number is one of two kinds:

- a **parameter** of the simulated world: invented, listed in a table the first time it is used;
- a **result**: computed in a cell from numbers already shown, with the arithmetic printed.

After each result, a line starting with `check` compares it with what the package `nbe_demo` computes. If the two ever
disagreed, the notebook would stop with an error.

The order is the order of dependence. No step uses a number from a later step.

| step | question | produces |
|---|---|---|
| 1 | Who is Ana? | her features |
| 2 | What does DemoTel believe about her before any contact? | the starting belief |
| 3 | What is each outcome of a call worth? | euros per outcome |
| 4 | How likely is each outcome, for each hidden class? | the true chances |
| 5 | What does DemoTel expect, not knowing her class? | the expected chances |
| 6 | She says no. What changes? | the new state and the new belief |
| 7 | The same call again, twice | steps 4 to 6 repeated |
| 8 | What is she worth if the journey ends undecided? | the end value |
| 9 | What is the last call worth? | the value of the last decision |
| 10 | What is the second call worth? The first? | values, one step back at a time |
| 11 | Is the call really the best action? | the same sums for all eight actions |
| 12 | What do the calls add, against leaving her alone? | her baseline, and the difference |

**DemoTel is a fictional operator. Every parameter is invented for teaching.**
""")

code(r"""
import numpy as np
import pandas as pd

from nbe_demo import generator as g, dp

CLASSES = g.CLASSES                       # promoter, passive, detractor
S = lambda x: 1 / (1 + np.exp(-x))        # turns a score into a probability between 0 and 1
eur = lambda x, d=1: f"{'−' if x < 0 else ''}€{abs(x):.{d}f}"   # euros, with a proper minus sign


def check(name, mine, package):
    assert np.allclose(mine, package, atol=1e-9), (name, mine, package)
    print(f"check  {name}: matches the package")
""")

md(r"""
## Step 1. Who is Ana?

Her features are **inputs**: we choose them. Two more variables are derived from them by simple rules, because they drive
her behaviour later.

| derived variable | rule |
|---|---|
| `needs_speed` | uses more than 40 GB of data a month |
| `price_sensitivity` | 0.9 if low segment, plus 0.5 per recent complaint (up to 3), minus 0.4 if high segment |
""")

code(r"""
ana = dict(segment="mid", monthly_fee=45.0, tenure_months=40, data_gb=60.0, complaints_90d=0, app_active=True)

needs_speed = ana["data_gb"] > 40
price_sensitivity = 0.9 * (ana["segment"] == "low") + 0.5 * min(ana["complaints_90d"], 3) - 0.4 * (ana["segment"] == "high")
print(f"needs_speed       = {ana['data_gb']} GB > 40 GB = {needs_speed}")
print(f"price_sensitivity = 0.9 × 0 + 0.5 × {ana['complaints_90d']} − 0.4 × 0 = {price_sensitivity}")

ANA = g.example_customers().loc["Ana"]    # the same customer, as the package defines her
check("needs_speed", needs_speed, ANA["needs_speed"])
check("price_sensitivity", price_sensitivity, ANA["price_sensitivity"])
""")

md(r"""
## Step 2. What does DemoTel believe about her before any contact?

Ana has a **hidden class**: promoter, passive or detractor. The simulated world draws it once and DemoTel never sees it.
In this walkthrough **Ana is a passive**. We know it; DemoTel does not.

What DemoTel has is a **belief**: a probability for each class, from what it can see. The rule gives each class a score and
turns the three scores into probabilities that add up to 100%.

| class | score |
|---|---|
| promoter | 0.2 + 0.004 × tenure − 0.4 × complaints (+ 0.3 if high segment) |
| passive | 0 |
| detractor | −0.6 + 0.5 × complaints − 0.003 × tenure |

Long tenure pushes towards promoter; complaints push towards detractor. Each score becomes a weight `e^score`, and each
weight is divided by the sum of the three.

**Where the score formula comes from.** It is not derived from anything: the formula and its numbers (0.2, 0.004 per month
of tenure, −0.4 per complaint, and so on) are **invented parameters** of the simulated world, chosen so that the result is
plausible. What matters is that the world uses the **same** probabilities when it draws each customer's hidden class. So
DemoTel's starting belief is correct on average: of all customers who look like Ana, about half really are promoters. A
real operator would not be handed this formula. It would have to estimate it, for example from past survey answers, and
it would be only approximately right.
""")

code(r"""
tenure, complaints = ana["tenure_months"], min(ana["complaints_90d"], 3)
score = np.array([0.2 + 0.004 * tenure - 0.4 * complaints, 0.0, -0.6 + 0.5 * complaints - 0.003 * tenure])
weight = np.exp(score)
belief0 = weight / weight.sum()

print(f"promoter score  = 0.2 + 0.004 × {tenure} − 0.4 × {complaints} = {score[0]:.2f}")
print(f"passive score   = {score[1]:.2f}")
print(f"detractor score = −0.6 + 0.5 × {complaints} − 0.003 × {tenure} = {score[2]:.2f}\n")
for c, w, b in zip(CLASSES, weight, belief0):
    print(f"{c:<10} weight e^score = {w:.3f}   ÷ {weight.sum():.3f} = {b:.1%}")
check("starting belief", belief0, g.class_prior(ANA).values)
""")

md(r"""
## Step 3. What is each outcome of a call worth?

DemoTel's action in this walkthrough is always the same: **a call offering a faster plan for €8 more a month**.

| parameter | value |
|---|---|
| cost of a call | €4 |
| extra monthly fee of the faster plan | €8 |
| months counted | 12 |
| margin on the fee | 45% |
| one-off cost of the upgrade | €15 |

Four things can happen after the call. Only one of them brings money now.

**Why the whole fee counts, and not only the extra €8.** Ana's contract is ending, so her €45 a month is not secured:
she may leave. "She upgrades" means she **renews for 12 months on the faster plan**, which secures the €45 and adds
the €8. So the value of that outcome is the margin on €53 for a year. These values are **totals, not gains**. What Ana
would have been worth *without* any call is not ignored: step 12 computes that baseline (she has her own chance of
staying and of leaving) and the difference the calls make.
""")

code(r"""
CALL = "call_speed_up"
COST, EXTRA, MONTHS, MARGIN, SETUP = 4.0, 8.0, 12, 0.45, 15.0
fee = ana["monthly_fee"]

euros_upgrade = MONTHS * (fee + EXTRA) * MARGIN - SETUP - COST
euros_other = -COST
print(f"she upgrades     : {MONTHS} × (€{fee:.0f} fee + €{EXTRA:.0f} more) × {MARGIN} − €{SETUP:.0f} − €{COST:.0f} = €{euros_upgrade:.1f}")
print(f"she says no      : −€{COST:.0f} (the call was made)")
print(f"no answer        : −€{COST:.0f}")
print(f"she leaves       : −€{COST:.0f} now (and nothing later)")

EUROS = np.array([euros_upgrade, euros_other, euros_other, euros_other])     # upgrades, says no, no answer, leaves
check("euros per outcome", EUROS, g.outcome_values(ANA, CALL)[["upgrade", "responded", "no_response", "churn"]].values)
""")

md(r"""
## Step 4. How likely is each outcome, for each hidden class?

The chances are built from **four ingredients**. Each depends on the class, and two of them depend on the **state of the
journey**: how many sales contacts Ana has already had, and how many steps have passed.

| ingredient | formula | parameters by class (promoter, passive, detractor) |
|---|---|---|
| she **answers** | 0.55 for a call × class factor × 0.8 ^ contacts so far | factor 1.3, 1.0, 0.6 |
| she **accepts**, if she answers | S(−2.2 + 1.8 × needs_speed − 0.8 × price_sensitivity + class term) | term +1.8, 0, −2.5 |
| she was **about to leave** anyway | S(−3.4 + 0.6 × complaints − 0.01 × tenure + class term + 0.25 × contacts + 0.35 × steps passed) | term −1.0, 0, +1.2 |
| she is **put off** by an offer she refuses | fixed | 0%, 5%, 33% |

`0.8 ^ contacts` is fatigue: each earlier sales contact makes her 20% less likely to answer.

The four outcomes combine the ingredients:

- **upgrades** = answers × accepts
- **says no** = answers × refuses × is not put off
- **no answer** = does not answer × stays, where "stays" means she was not about to leave and is not put off
- **leaves** = everything else (she does not answer and goes, or she refuses and is put off)
""")

code(r"""
BASE_CALL, FATIGUE = 0.55, 0.8
ANSWER_FACTOR = np.array([1.3, 1.0, 0.6])
ACCEPT_TERM = np.array([1.8, 0.0, -2.5])
LEAVE_TERM = np.array([-1.0, 0.0, 1.2])
PUT_OFF = np.array([0.0, 0.05, 0.33])


def chances(contacts, steps, show=False):
    '''The four outcome chances for each class: rows = classes, columns = upgrades, says no, no answer, leaves.'''
    rows = []
    for k, c in enumerate(CLASSES):
        answers = BASE_CALL * ANSWER_FACTOR[k] * FATIGUE ** contacts
        accepts = S(-2.2 + 1.8 * needs_speed - 0.8 * price_sensitivity + ACCEPT_TERM[k])
        about_to_leave = S(-3.4 + 0.6 * complaints - 0.01 * tenure + LEAVE_TERM[k] + 0.25 * contacts + 0.35 * steps)
        stays = (1 - about_to_leave) * (1 - PUT_OFF[k])
        upgrades = answers * accepts
        says_no = answers * (1 - accepts) * (1 - PUT_OFF[k])
        no_answer = (1 - answers) * stays
        leaves = 1 - upgrades - says_no - no_answer
        rows.append([upgrades, says_no, no_answer, leaves])
        if show:
            print(f"{c}")
            print(f"  answers        = {BASE_CALL} × {ANSWER_FACTOR[k]} × {FATIGUE}^{contacts} = {answers:.3f}")
            print(f"  accepts        = S(−2.2 + 1.8 × {int(needs_speed)} − 0.8 × {price_sensitivity:.0f} {ACCEPT_TERM[k]:+.1f}) = {accepts:.3f}")
            print(f"  about to leave = S(−3.4 + 0.6 × {complaints} − 0.01 × {tenure} {LEAVE_TERM[k]:+.1f} + 0.25 × {contacts} + 0.35 × {steps}) = {about_to_leave:.3f}")
            print(f"  → upgrades  = {answers:.3f} × {accepts:.3f} = {upgrades:.3f}")
            print(f"  → says no   = {answers:.3f} × {1 - accepts:.3f} × {1 - PUT_OFF[k]:.2f} = {says_no:.3f}")
            print(f"  → no answer = {1 - answers:.3f} × ({1 - about_to_leave:.3f} × {1 - PUT_OFF[k]:.2f}) = {no_answer:.3f}")
            print(f"  → leaves    = the rest = {leaves:.3f}\n")
    return np.array(rows)


OUTCOMES = ["upgrades", "says no", "no answer", "leaves"]
PKG = ["upgrade", "responded", "no_response", "churn"]            # the package's names for the same four outcomes
table = lambda m: pd.DataFrame(m, index=CLASSES, columns=OUTCOMES).map("{:.1%}".format)

truth1 = chances(contacts=0, steps=0, show=True)
check("chances per class, first call", truth1,
      np.array([g.outcome_probs(ANA, CALL, c, t=0, contacts=0)[PKG].values for c in CLASSES]))
table(truth1)
""")

md(r"""
Read the table by rows. A promoter upgrades more than half the time. A detractor almost never upgrades and leaves about
a third of the time, mostly because a refused offer puts her off. **Ana is a passive: the middle row is her truth.**
""")

md(r"""
## Step 5. What does DemoTel expect, not knowing her class?

DemoTel cannot read the middle row, because it does not know she is a passive. It averages the three rows, weighting
each by its belief from step 2.
""")

code(r"""
def expected(belief, truth, show=True):
    exp = belief @ truth
    if show:
        for j, o in enumerate(OUTCOMES):
            terms = " + ".join(f"{b:.1%} × {t:.1%}" for b, t in zip(belief, truth[:, j]))
            print(f"{o:<10} = {terms} = {exp[j]:.1%}")
    return exp


expect1 = expected(belief0, truth1)
euros_now1 = expect1 @ EUROS
print(f"\nexpected euros of this one call = " + " + ".join(f"{p:.1%} × {eur(e, 0)}" for p, e in zip(expect1, EUROS)) + f" = {eur(euros_now1)}")
check("what DemoTel expects, first call", expect1, g.outcome_probs_seen(ANA, CALL)[PKG].values)
check("expected euros of the first call", euros_now1, g.expected_euros(ANA, CALL))
""")

md(r"""
That last number is what a **one-contact view** sees: the euros of this call alone. It ignores that the journey goes on
when she does not decide. Steps 8 to 10 add what comes after.

## Step 6. She says no. What changes?

The simulated world now draws one outcome from **Ana's true row** (passive). Suppose it draws **"says no"**. Two things
change, and nothing else:

**The state of the journey.** Sales contacts so far: 0 → 1. Steps passed: 0 → 1. Her class does not change.

**DemoTel's belief.** A refusal is evidence about her class. The update rule (Bayes' rule) is:

1. take the belief before;
2. multiply each class by how likely that class was to say no (the "says no" column of step 4);
3. divide by the sum, so the three add up to 100% again.

A class that says no often gains; a class that rarely says no loses.
""")

code(r"""
def update(belief, truth, outcome, show=True):
    j = OUTCOMES.index(outcome)
    product = belief * truth[:, j]
    after = product / product.sum()
    if show:
        for c, b, t, p, a in zip(CLASSES, belief, truth[:, j], product, after):
            print(f"{c:<10} {b:.1%} × {t:.1%} = {p:.2%}   ÷ {product.sum():.2%} = {a:.1%}")
        print(f"sum of the products = {product.sum():.1%}  (the chance DemoTel gave to '{outcome}' on this call)")
    return after


belief1 = update(belief0, truth1, "says no")
state0 = dp.start_state(ANA)
state1 = next(n for label, p, e, n in dp.transitions(ANA, state0, CALL) if label == "responded")
check("belief after the first no", belief1, state1.belief)
""")

md(r"""
Passive went up, promoter went down: a promoter who answers usually accepts, so a refusal makes "promoter" less likely.

## Step 7. The same call again, twice

Nothing new is needed. Steps 4, 5 and 6 are repeated with the new state and the new belief.

### Second call: 1 contact so far, 1 step passed
""")

code(r"""
truth2 = chances(contacts=1, steps=1)
print("True chances per class (step 4 again, with contacts = 1 and steps = 1):")
display(table(truth2))
print("What DemoTel expects (step 5 again, with the belief after the first no):")
expect2 = expected(belief1, truth2)
check("what DemoTel expects, second call", expect2,
      np.array([sum(b * g.outcome_probs(ANA, CALL, c, t=1, contacts=1)[o] for b, c in zip(belief1, CLASSES)) for o in PKG]))
""")

md(r"""
Compare Ana's true row with step 4: she answers less (fatigue), so "upgrades" and "says no" both fall and "no answer"
rises. "Leaves" rises because one more contact and one more step both add to the leaving score.

Suppose she **says no again**. The belief moves once more (step 6 again):
""")

code(r"""
belief2 = update(belief1, truth2, "says no")
state2 = next(n for label, p, e, n in dp.transitions(ANA, state1, CALL) if label == "responded")
check("belief after the second no", belief2, state2.belief)
""")

md(r"""
### Third call: 2 contacts so far, 2 steps passed

This is the **last decision**: the journey has three.
""")

code(r"""
truth3 = chances(contacts=2, steps=2)
print("True chances per class (contacts = 2, steps = 2):")
display(table(truth3))
print("What DemoTel expects (belief after the second no):")
expect3 = expected(belief2, truth3)
""")

md(r"""
### The journey so far, in one table

Every number in this table was computed above.
""")

code(r"""
pct = lambda v: " / ".join(f"{x:.0%}" for x in v)
pd.DataFrame({
    "sales contacts so far": [0, 1, 2],
    "belief (promoter / passive / detractor)": [pct(belief0), pct(belief1), pct(belief2)],
    "DemoTel expects (upgrades / says no / no answer / leaves)": [pct(expect1), pct(expect2), pct(expect3)],
    "truth for a passive": [pct(truth1[1]), pct(truth2[1]), pct(truth3[1])],
}, index=["1st call", "2nd call", "3rd call"])
""")

md(r"""
So far we only **described** what happens. The next steps answer a different question: **how many euros is each call
worth**, counting what can happen after it? We start from the end, because the end is the only place where nothing
comes after.

## Step 8. What is she worth if the journey ends undecided?

After the third call there are no more decisions. If Ana neither upgraded nor left, she has no new contract, but she may
simply stay and keep paying. That is her **end value**.

| parameter | promoter | passive | detractor |
|---|---|---|---|
| chance she stays 12 more months | 85% | 50% | 10% |
""")

code(r"""
END_STAY = np.array([0.85, 0.50, 0.10])
a_year = MONTHS * fee * MARGIN
end_by_class = END_STAY * a_year
print(f"a year of her fee, as margin = {MONTHS} × €{fee:.0f} × {MARGIN} = €{a_year:.0f}")
for c, s, v in zip(CLASSES, END_STAY, end_by_class):
    print(f"{c:<10} {s:.0%} × €{a_year:.0f} = €{v:.1f}")
check("end value per class", end_by_class, [g.end_value(ANA, c) for c in CLASSES])
""")

md(r"""
DemoTel does not know her class, so it weights these three values by its belief **at that moment**. The belief at the
end depends on what happened on the third call, so there is one end value per open branch:
""")

code(r"""
def end_value(belief, label):
    v = belief @ end_by_class
    print(f"{label}: belief {pct(belief)}")
    print("   end value = " + " + ".join(f"{b:.1%} × €{e:.0f}" for b, e in zip(belief, end_by_class)) + f" = €{v:.1f}")
    return v


belief3_no = update(belief2, truth3, "says no", show=False)
belief3_silent = update(belief2, truth3, "no answer", show=False)
end_no = end_value(belief3_no, "after a third no    ")
end_silent = end_value(belief3_silent, "after no answer     ")
""")

md(r"""
"No answer" leaves a higher end value than a third "no": silence says less against her being a promoter.

## Step 9. What is the last call worth?

The value of an action is a weighted sum over everything that can happen:

> **value = sum over the outcomes of  chance × (euros now + 0.95 × what comes next)**

- the **chances** are what DemoTel expects (step 7, third call);
- the **euros now** are from step 3;
- **what comes next** is zero if the journey ended (she upgraded or left) and the end value of step 8 otherwise;
- **0.95** is the discount factor, a parameter: a euro one step later counts as 95 cents now.
""")

code(r"""
GAMMA = 0.95


def value(expect, nexts, show=True):
    '''nexts: what comes next after each outcome (0 where the journey ends).'''
    parts = expect * (EUROS + GAMMA * np.array(nexts))
    if show:
        for o, p, e, n, part in zip(OUTCOMES, expect, EUROS, nexts, parts):
            tail = f" + {GAMMA} × {eur(n)}" if n else ""
            print(f"{o:<10} {p:.1%} × ({eur(e)}{tail}) = {eur(part)}")
        print(f"{'':<10} total = {eur(parts.sum())}")
    return parts.sum()


value_third_call = value(expect3, [0, end_no, 0 + end_silent, 0])
V, Q = dp.solver(ANA)
check("value of the third call", value_third_call, Q(state2)[CALL])
""")

md(r"""
## Step 10. One step back, and one more

### The second call

Same sum, one step earlier. The chances are those DemoTel expects on the second call. "What comes next" is now the value
of the situation each outcome leads to, **with one decision left**:

- after "says no": the situation of step 9, whose value we just computed;
- after "no answer": a similar situation (2 contacts, 2 steps passed, a slightly different belief). We compute it the same
  way, with the same functions.

One caveat, kept honest: the value of a situation is the value of the **best** action there. In steps 9 and 10 we assume
the best action is the call. Step 11 checks that assumption against all eight actions.
""")

code(r"""
# the situation after "no answer" on the second call: belief first, then the value of calling a third time from there
belief2_silent = update(belief1, truth2, "no answer", show=False)
print(f"belief after no answer on the second call: {pct(belief2_silent)}")
expect3_silent = expected(belief2_silent, truth3, show=False)
ends = [0, update(belief2_silent, truth3, "says no", show=False) @ end_by_class,
        update(belief2_silent, truth3, "no answer", show=False) @ end_by_class, 0]
value_third_call_after_silence = value(expect3_silent, ends, show=False)
print(f"value of the third call from there        : €{value_third_call_after_silence:.1f}   (same sum as step 9)\n")

print("Value of the second call:")
value_second_call = value(expect2, [0, value_third_call, value_third_call_after_silence, 0])
check("value of the second call", value_second_call, Q(state1)[CALL])
""")

md(r"""
### The first call

One more step back. After "says no" comes the situation whose value is the second call's, just computed. After "no
answer" comes a similar situation (1 contact, 1 step passed, another belief). To get it without writing the same lines a
third time, we put the sum into one small function that calls itself for what comes next. It contains nothing new: it is
steps 4 to 9, in that order.
""")

code(r"""
def value_of_calling(belief, contacts, steps):
    '''Value of calling now and calling again at every later step. The journey has 3 steps.'''
    truth = chances(contacts, steps)
    expect = belief @ truth
    nexts = []
    for o in OUTCOMES:
        if o in ("upgrades", "leaves"):
            nexts.append(0.0)                                    # the journey ended
            continue
        after = update(belief, truth, o, show=False)             # step 6
        if steps + 1 == 3:
            nexts.append(after @ end_by_class)                   # step 8: no decisions left
        else:
            nexts.append(value_of_calling(after, contacts + 1, steps + 1))
    return float(expect @ (EUROS + GAMMA * np.array(nexts)))


assert np.isclose(value_of_calling(belief2, 2, 2), value_third_call)     # reproduces step 9
assert np.isclose(value_of_calling(belief1, 1, 1), value_second_call)    # reproduces the second call

belief1_silent = update(belief0, truth1, "no answer", show=False)
after_silence = value_of_calling(belief1_silent, 1, 1)
print(f"value of the situation after no answer on the first call: €{after_silence:.1f}\n")
print("Value of the first call:")
value_first_call = value(expect1, [0, value_second_call, after_silence, 0])
check("value of the first call", value_first_call, Q(state0)[CALL])
""")

md(r"""
Compare with step 5: the call alone was worth much less than this. The difference is what the journey still earns when
she does not decide on the first call.

This way of computing, from the last decision backwards with every branch weighted by its chance, is **dynamic
programming**. It is **exact** because nothing was drawn at random to get these values: they are sums over all branches.

## Step 11. Is the call really the best action?

DemoTel has eight actions, not one. For the other seven the chances come from the same kind of formulas with other
parameters (another channel, another offer); they are in `generator.py` and part 1 walks through them. The **sum** is the
same one as in step 9, and at every step the value of a situation is the value of its **best** action.

The cell below writes that out in full for all actions. It takes the chances and euros of each action from the package
and does everything else here: the weighting by belief, the belief update, the end value and the choice of the best action.
""")

code(r"""
from functools import lru_cache

ACTIONS = list(g.ACTIONS.index)
SALES = {a: g.ACTIONS.loc[a, "channel"] != "none" and g.ACTIONS.loc[a, "offer"] != "survey" for a in ACTIONS}


@lru_cache(maxsize=None)
def action_value(belief, contacts, steps, refused_discount, action):
    b = np.array(belief)
    truth = np.array([g.outcome_probs(ANA, action, c, t=steps, contacts=contacts, anchored=refused_discount).values for c in CLASSES])
    euros = g.outcome_values(ANA, action).values
    total = 0.0
    for j, outcome in enumerate(g.OUTCOMES):
        chance = b @ truth[:, j]
        if chance == 0:
            continue
        if outcome in ("upgrade", "renew", "churn"):                       # the journey ends
            total += chance * euros[j]
            continue
        nxt = (contacts + SALES[action], steps + 1, refused_discount or (outcome == "responded" and g.ACTIONS.loc[action, "offer"] == "discount"))
        if outcome == "responded" and g.ACTIONS.loc[action, "offer"] == "survey":
            for k in range(3):                                             # a survey answer reveals the class
                if b[k] * truth[k, j] > 0:
                    known = tuple(float(i == k) for i in range(3))
                    total += b[k] * truth[k, j] * (euros[j] + GAMMA * situation_value(known, *nxt))
        else:
            after = b * truth[:, j]
            total += chance * (euros[j] + GAMMA * situation_value(tuple(after / after.sum()), *nxt))
    return total


def situation_value(belief, contacts, steps, refused_discount):
    if steps == 3:
        return float(np.array(belief) @ end_by_class)                      # step 8
    return max(action_value(belief, contacts, steps, refused_discount, a) for a in ACTIONS)


first = pd.Series({a: action_value(tuple(belief0), 0, 0, False, a) for a in ACTIONS}).sort_values(ascending=False)
check("value of every first action", first.sort_index().values, Q(state0).sort_index().values)
first.round(1).to_frame("value of starting with this action (€)")
""")

code(r"""
print(f"best first action        : {first.idxmax()}, worth €{first.max():.1f}")
print(f"calling now, not later   : €{first.max():.1f} − €{first['no_contact']:.1f} (wait one step, then act well) = €{first.max() - first['no_contact']:.1f}")
print(f"our 'always call' value  : €{value_first_call:.1f}")
for label, b, k in [("after one no", belief1, 1), ("after two noes", belief2, 2)]:
    best = max(ACTIONS, key=lambda a: action_value(tuple(b), k, k, False, a))
    print(f"best action {label:<15}: {best}")
""")

md(r"""
The call is the best first action, and along the path we followed (one no, then two) it stays the best. So the values of
steps 9 and 10 were the values of the best action, as assumed.

Read the "no contact" row with care. It is the value of doing nothing **now** and then acting as well as possible in
the two steps that remain, which means calling later. So the gap between the first two rows is what calling now adds
over calling one step later. It is **not** what the calls add over leaving Ana alone. Step 12 computes that.

The top value in the table is **the optimum for Ana**: the most that any policy can expect from her without seeing her
class. Averaged over all customers, it is the yardstick that every method in parts 3 to 7 is graded against.

## Step 12. What do the calls add, against leaving her alone?

Everything so far gave **totals**: what Ana is worth over the journey under a policy. A total is not a gain, because Ana
has a **baseline**: left alone, she may renew by herself, she may leave, or she may reach the end undecided and stay
anyway. The gain of an intervention is the difference from that baseline.

So we follow Ana twice through the three steps, for each hidden class: **never contacted**, and **called at every
step** until she decides. No contact needs one more parameter and reuses one formula:

| without contact, at each step | promoter | passive | detractor |
|---|---|---|---|
| she renews by herself, worth 12 × €45 × 45% = €243 with no cost | 5% | 2% | 0% |

and she leaves with the "about to leave" chance of step 4, with 0 contacts.
""")

code(r"""
SELF_RENEW = np.array([0.05, 0.02, 0.0])
RENEW_EUROS = MONTHS * fee * MARGIN


def follow(called):
    # For each class: where Ana ends after three steps, and the expected euros. Sums over all branches, nothing drawn.
    out = []
    for k in range(3):
        undecided, contract, left, euros = 1.0, 0.0, 0.0, 0.0
        for step in range(3):
            if called:
                up, no, silent, leaves = chances(contacts=step, steps=step)[k]
                gets_contract, now = up, up * euros_upgrade + (1 - up) * euros_other
            else:
                about_to_leave = S(-3.4 + 0.6 * complaints - 0.01 * tenure + LEAVE_TERM[k] + 0.35 * step)
                gets_contract, leaves = SELF_RENEW[k], about_to_leave
                now = gets_contract * RENEW_EUROS
            contract += undecided * gets_contract
            left += undecided * leaves
            euros += undecided * GAMMA ** step * now
            undecided *= 1 - gets_contract - leaves
        euros += undecided * GAMMA ** 3 * end_by_class[k]
        stays = undecided * END_STAY[k]
        out.append([contract, left, undecided, contract + stays, euros])
    return np.array(out)


ROWS = ["ends on a new 12-month contract", "leaves during the journey", "still undecided at the end",
        "still a customer a year later", "expected euros"]
alone, called = follow(False), follow(True)


def package_follow(action):          # the same journey, with the package's chances and euros
    out = []
    for k, c in enumerate(CLASSES):
        undecided, euros = 1.0, 0.0
        for step in range(3):
            p = g.outcome_probs(ANA, action, c, t=step, contacts=step * (action != "no_contact"))
            euros += undecided * GAMMA ** step * (p @ g.outcome_values(ANA, action))
            undecided *= p["responded"] + p["no_response"]
        out.append(euros + undecided * GAMMA ** 3 * g.end_value(ANA, c))
    return np.array(out)


check("euros per class, never contacted", alone[:, 4], package_follow("no_contact"))
check("euros per class, called at every step", called[:, 4], package_follow(CALL))

fmt = lambda v, r: f"€{v:.1f}" if r == 4 else f"{v:.0%}"
by_class = pd.DataFrame({(c, col): [fmt(m[k, r], r) for r in range(5)]
                         for k, c in enumerate(CLASSES) for col, m in [("alone", alone), ("called", called)]}, index=ROWS)
by_class
""")

md(r"""
That table is the truth for each class. DemoTel does not know the class, so, as in step 5, it weights the three classes
by its starting belief:
""")

code(r"""
exp_alone, exp_called = belief0 @ alone, belief0 @ called
for r, name in enumerate(ROWS):
    diff = exp_called[r] - exp_alone[r]
    change = f"{diff:+.1f} €" if r == 4 else f"{diff * 100:+.0f} points"
    print(f"{name:<34} alone {fmt(exp_alone[r], r):>7}   called {fmt(exp_called[r], r):>7}   change {change}")

check("calling at every step is the value of step 10", exp_called[4], value_first_call)
print(f"\nwhat the calls add over leaving her alone: €{exp_called[4]:.1f} − €{exp_alone[4]:.1f} = €{exp_called[4] - exp_alone[4]:.1f}")
""")

md(r"""
Three things to read in these numbers:

- **The baseline is not zero.** Left alone, Ana is still a customer a year later more than half the time. An evaluation
  that credits the calls with every renewal would overstate them several times over.
- **The gain has two sides.** The calls secure many more contracts, and they also make more customers leave during the
  journey: each contact adds to the leaving score, and a refused offer puts some customers off.
- **It depends on the class.** The calls help a promoter and a passive. For a detractor they make things worse: far more
  leave, and almost none accept. That is why knowing the class is worth money, and why a survey can be a good first move
  for other customers (part 2).

## What to keep

| | |
|---|---|
| **The simulated world** | draws a hidden class once, then at each step computes chances from formulas and draws one outcome |
| **The state** | sales contacts so far and steps passed (and, for discounts, whether one was refused). It changes the chances |
| **The class** | never changes in this case; it changes every chance |
| **DemoTel's belief** | starts from what it can see, and moves after each outcome by Bayes' rule |
| **Two sets of chances** | the truth for her class, used to draw outcomes; what DemoTel expects, used to value actions |
| **The value of an action** | a sum over its branches: chance × (euros now + 0.95 × what comes next), computed from the end backwards |

Where to go next: part 1 has all eight actions and all four example customers; part 2 draws these sums as decision trees
and shows where the best first action is **not** the one that earns most now.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "walkthrough_one_customer_by_hand.ipynb")
