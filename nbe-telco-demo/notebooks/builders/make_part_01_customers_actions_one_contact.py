"""Builds notebooks/part_01_customers_actions_one_contact.ipynb. Then execute it:

    python notebooks/builders/make_part_01_customers_actions_one_contact.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/part_01_customers_actions_one_contact.ipynb
"""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Part 1: customers, actions and one contact

**DemoTel is a fictional telecom operator.** All numbers here are invented for teaching.

**The use case.** Some DemoTel customers are close to the end of their contract.
DemoTel can contact them (app notification, email, SMS or phone call) to keep them,
and ideally to sell them an upgrade. Every contact costs money, and too many contacts tire the customer.

This first part only looks at **one single contact**: for a given customer and a given action,
what can happen, with which probability, and how many euros does it bring?
Sequences of contacts come in part 2.

All the code lives in the package `nbe_demo`. We print the source of the important functions so you can read them here.
""")

code('import inspect\nimport numpy as np\nimport pandas as pd\nfrom IPython.display import Markdown, display\n\nfrom nbe_demo import generator as g\n\npd.set_option("display.precision", 3)\n\ndef show(fn):\n    """Print the source code of a function."""\n    display(Markdown(f"```python\\n{inspect.getsource(fn)}```"))')

md(r"""
## 1. The customers

Each customer is described by variables that DemoTel can see in its systems:

| variable | meaning |
|---|---|
| `segment` | value segment: low, mid or high |
| `monthly_fee` | what the customer pays per month, in euros |
| `tenure_months` | how long the customer has been with DemoTel |
| `n_services` | number of services (mobile, internet, TV, ...) |
| `data_gb` | mobile data used per month |
| `device_age_months` | age of the customer's phone |
| `complaints_90d` | complaints in the last 90 days |
| `app_active` | whether the customer uses the DemoTel app |

We start with four hand-made customers, so that we can follow them by name.
""")

code(r"""
customers = g.example_customers()
customers
""")

md(r"""
Ana and Bruno are identical except for one thing: Ana uses the app, Bruno does not.
Carla pays less, uses little data, and has complained twice recently.
Diogo has an old phone and one complaint; we will meet him properly in part 2.

The last three columns are **derived** from the others:

- `needs_speed`: more than 40 GB per month, so a faster plan is useful.
- `needs_device`: a phone older than 30 months, so a new one is attractive.
- `price_sensitivity`: higher for the low segment and for customers who complain, lower for the high segment.
""")

md(r"""
## 2. What DemoTel cannot see: how happy the customer is

Each customer also has a **satisfaction class**, in the style of the Net Promoter Score
(a widely used 0 to 10 question, *"How likely are you to recommend us to a friend?"*):

| answer | class | typical behaviour in our simulator |
|---|---|---|
| 9 or 10 | **promoter** | answers contacts, rarely leaves, likes upgrades, would often renew anyway |
| 7 or 8 | **passive** | in between |
| 0 to 6 | **detractor** | answers less, leaves more, refuses upgrades, can be kept with a strong discount |

**DemoTel does not see this class.** It can only guess it from what it sees: complaints make "detractor" more likely,
a long tenure makes "promoter" more likely. The guess is a probability for each class, called the **prior**.
""")

code(r"""
show(g.class_prior)
""")

code(r"""
pd.DataFrame({name: g.class_prior(c) for name, c in customers.iterrows()})
""")

md(r"""
For Ana, DemoTel's best guess is "promoter" (49%), but it could be wrong half of the time.
For Carla, with two complaints, "detractor" is the most likely class (47%).

In the simulator, each customer's **true** class is drawn from this prior. Here are 8 random customers:
what DemoTel sees, its guess, and the truth that it does not see.
""")

code(r"""
rng = np.random.default_rng(42)
population = g.make_customers(8, seed=1)
prior = population.apply(g.class_prior, axis=1).add_prefix("P_")
true_class = population.apply(lambda c: g.sample_class(c, rng), axis=1).rename("true_class (hidden)")
pd.concat([population[["segment", "tenure_months", "complaints_90d"]], prior, true_class], axis=1)
""")

md(r"""
## 3. The actions

An action is not just a name. It is described by variables: a **channel**, an **offer**,
a **discount** and a **contact cost**. Describing actions by variables is what will later let a model
say something about an action it has never seen.
""")

code(r"""
g.ACTIONS
""")

md(r"""
What does the customer actually receive? One example message per action:

| action | what the customer receives |
|---|---|
| `no_contact` | Nothing. DemoTel waits. |
| `app_survey` | App notification: *"How likely are you to recommend DemoTel to a friend? Answer from 0 to 10."* No offer, just the question. |
| `email_renewal` | Email: *"Your DemoTel contract ends soon. Renew in one click and keep your current plan."* |
| `sms_discount_10` | SMS: *"DemoTel: renew now and get 10% off your monthly fee for 12 months. Reply YES to accept."* |
| `email_speed_up` | Email: *"Renew with a faster plan for only 8 € more per month."* |
| `call_speed_up` | Phone call: *"If you renew today, I can move you to a faster plan for 8 € more per month."* |
| `call_device` | Phone call: *"If you renew today, you get a new smartphone for 10 € more per month."* |
| `call_discount_30` | Phone call: *"We would like to keep you. Renew today and pay 30% less every month for a year."* |

A few things to notice:

- A **phone call** costs 4 €, an app notification or an email only 0.10 €.
- `app_survey` sells nothing. Its only effect: if the customer answers, DemoTel **learns the class**.
- `call_discount_30` is the most aggressive offer: 30% off the monthly fee for a year.
""")

md(r"""
## 4. What can happen after one contact

After a contact, exactly one of five **outcomes** happens:

| outcome | meaning | ends the journey? |
|---|---|---|
| `upgrade` | renews and takes the upgrade | yes |
| `renew` | renews without change (possibly with the discount) | yes |
| `responded` | answers, but does not decide yet (or answers the survey) | no |
| `no_response` | does not answer | no |
| `churn` | leaves DemoTel | yes |

The probabilities come from a small tree:

```
contact ─┬─ responds (p_r) ─┬─ accepts (p_a) ──────────> upgrade or renew
         │                  └─ refuses ─┬─ stays ──────> responded
         │                              └─ annoyed (b) > churn     (upsell to an unhappy customer)
         └─ no response ────┬─ leaves (p_c) ───────────> churn
                            └─ stays ──────────────────> no_response
```

Each branch is a small function. All of them take the **class** as an input:
the simulator knows it, even if DemoTel does not.

### 4a. Does the customer respond?
""")

code(r"""
show(g.p_respond)
""")

code(r"""
print("base response by channel:", g.BASE_RESPONSE)
print("class factor (promoter, passive, detractor):", g.CLASS_RESPONSE)
ana, bruno, carla = (customers.loc[n] for n in ["Ana", "Bruno", "Carla"])
pd.DataFrame({cls: [g.p_respond(ana, a, cls) for a in g.ACTIONS.index] for cls in g.CLASSES},
             index=g.ACTIONS.index).rename_axis("Ana: P(respond)")
""")

md(r"""
A promoter answers 30% more often than average, a detractor 40% less often.
Ana answers the app survey much more often than Bruno would, because she uses the app (×1.6 instead of ×0.3).
That difference will matter in part 2.

### 4b. If the customer responds, do they accept?

We use the **logistic function** $\sigma(x) = 1 / (1 + e^{-x})$, which turns any score $x$ into a probability between 0 and 1.
Each class adds its own term to the score.
""")

code(r"""
show(g.p_accept)
""")

code(r"""
pd.DataFrame({cls: [g.p_accept(ana, a, cls) for a in g.ACTIONS.index] for cls in g.CLASSES},
             index=g.ACTIONS.index).drop("no_contact").rename_axis("Ana: P(accept | responds)")
""")

md(r"""
The same offer, to the same Ana, is accepted very differently depending on how happy she is.
Compare the speed upgrade for a promoter and for a detractor, and the 30% discount for both.

### 4c. If the customer does not respond, do they leave?
""")

code(r"""
show(g.p_churn)
""")

code(r"""
pd.DataFrame({name: [g.p_churn(c, cls) for cls in g.CLASSES] for name, c in customers.iterrows()},
             index=g.CLASSES).rename_axis("P(churn | no response)")
""")

md(r"""
### 4d. Putting it together
""")

code(r"""
show(g.outcome_probs)
""")

code(r"""
probs = pd.DataFrame({a: g.outcome_probs(ana, a, "promoter") for a in g.ACTIONS.index}).T
probs["sum"] = probs.sum(axis=1)
probs.rename_axis("Ana if she is a promoter")
""")

code(r"""
probs = pd.DataFrame({a: g.outcome_probs(ana, a, "detractor") for a in g.ACTIONS.index}).T
probs["sum"] = probs.sum(axis=1)
probs.rename_axis("Ana if she is a detractor")
""")

md(r"""
Every row sums to 1. Compare the two tables: the speed upgrade call is a success with a promoter
and a failure with a detractor, who may even leave because of it.

## 5. How many euros is each outcome worth?

- A **renewal** is worth 12 months × monthly fee × 45% margin, minus the discount given.
- An **upgrade** adds a higher fee (+8 € for speed, +10 € for a device), minus the cost of the upgrade
  (15 € for speed, 120 € for a subsidised device).
- **responded, no_response, churn** are worth 0 € now. Their future value comes in part 2.
- The **contact cost** is paid whatever happens.

The euros do not depend on the class: only the probabilities do.
""")

code(r"""
show(g.outcome_values)
""")

code(r"""
values = pd.DataFrame({a: g.outcome_values(ana, a) for a in g.ACTIONS.index}).T
# hide the outcomes an action cannot produce, to keep the table readable
possible = pd.DataFrame({a: g.outcome_probs(ana, a, "passive") for a in g.ACTIONS.index}).T > 0
values.where(possible).rename_axis("Ana: euros per outcome")
""")

md(r"""
For Ana (45 €/month), a plain renewal is worth 243 € before the contact cost,
a renewal with the 30% discount only 81 €, and a speed upgrade 271 €.
The table already subtracts the contact cost (4 € for a call).
The 30% discount gives away two thirds of the margin.

## 6. Expected euros of one contact

The expected euros of an action is the sum over outcomes of probability × value:

$$ r(\text{customer}, \text{action}) = \sum_{\text{outcome}} P(\text{outcome}) \times \text{euros}(\text{outcome}) $$

This is the **immediate effect**: what one contact brings right now, ignoring what could happen next.

DemoTel does not know the class, so what it can compute is the **average over the classes, weighted by the prior**:

$$ r_{\text{seen}} = \sum_{\text{class}} P(\text{class}) \times r(\text{customer}, \text{action}, \text{class}) $$
""")

code(r"""
def immediate_table(customer):
    t = pd.DataFrame({cls: [g.expected_euros(customer, a, cls) for a in g.ACTIONS.index] for cls in g.CLASSES},
                     index=g.ACTIONS.index)
    t["seen by DemoTel"] = [g.expected_euros(customer, a) for a in g.ACTIONS.index]
    return t.round(1)

immediate_table(ana)
""")

code(r"""
immediate_table(ana).idxmax().rename("Ana: best action now")
""")

md(r"""
If DemoTel knew Ana's class, it would call her with the speed upgrade if she is a promoter or a passive,
and with the 30% discount if she is a detractor. Not knowing, it calls with the speed upgrade:
the right choice on average, and a waste with a detractor.
""")

code(r"""
immediate_table(carla)
""")

md(r"""
For Carla, the 30% discount call is the best immediate action whatever her class.

Three things to take away:

1. **The best action depends on the customer**, and partly on something DemoTel cannot see.
2. **`app_survey` is worth −0.10 € now**, for every customer and every class. A model that only looks at the
   immediate effect will never choose it. Yet it is the only action that tells DemoTel the class,
   and the class changes which action is best. Part 2 shows when asking first pays off.
3. **Doing nothing is not worth zero.** A customer who does not renew may stay anyway, month-to-month at full price.
   The table below shows that value for the year after the journey. A happy Ana who is left alone is worth about 207 €;
   a happy Ana who takes the 30% discount brings 77 €. Part 2 uses this.
""")

code(r"""
show(g.end_value)
""")

code(r"""
pd.DataFrame({cls: [g.end_value(c, cls) for _, c in customers.iterrows()] for cls in g.CLASSES},
             index=customers.index).round(1).rename_axis("value if undecided after the journey")
""")

md(r"""
## 7. Check: does the simulator respect the probabilities?

The simulator first draws the hidden class from the prior, then draws an outcome. If we do this many times for Ana,
the observed frequencies should match what DemoTel computes as the average over classes.
""")

code(r"""
def simulate_once(customer, action, rng):
    cls = g.sample_class(customer, rng)
    return g.simulate_contact(customer, action, cls, rng)

draws = pd.Series([simulate_once(ana, "call_speed_up", rng) for _ in range(20_000)])
pd.DataFrame({
    "probability seen by DemoTel": g.outcome_probs_seen(ana, "call_speed_up"),
    "observed frequency": draws.value_counts(normalize=True).reindex(g.OUTCOMES, fill_value=0),
})
""")

md(r"""
The frequencies agree with the probabilities to about two decimals. This is also an automated test in `tests/`.

## Questions for you

1. Ana and Bruno differ only in `app_active`. Which numbers in this notebook change between them, and why only those?
2. For Ana, the speed upgrade call is worth about 94 € on average, but under 1 € if she is a detractor.
   How much would DemoTel gain from knowing her class before calling? (Hint: compare the best action per class
   with the action it would choose without knowing.)
3. Why does a 30% discount make sense for Carla but destroy value for a happy Ana?

**Next (part 2):** how the customer's *state* changes after each outcome (number of contacts, the class if
the survey was answered, a refused discount), and a full journey of up to three contacts.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "part_01_customers_actions_one_contact.ipynb")
