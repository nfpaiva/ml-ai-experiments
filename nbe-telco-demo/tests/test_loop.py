"""NBE spec (spec.py) and the scripted improvement agent (agent.py)."""
import numpy as np
import pandas as pd
import pytest

from nbe_demo import agent as ag, events as ev, spec as sp


def test_spec_v1_means_every_flaw_on():
    assert sp.settings(sp.SPEC_V1, sp.PROCESS_V1) == {**ev.FLAWS, **ev.OPTIONS}


def test_apply_makes_a_new_version_and_leaves_the_old_one():
    new = sp.apply(sp.SPEC_V1, [("append", "journeys.fault.blocks", "sales"), ("append", "journeys.fault.blocks", "sales")])
    assert new["version"] == sp.SPEC_V1["version"] + 1
    assert new["journeys"]["fault"]["blocks"] == ["sales"]
    assert sp.SPEC_V1["journeys"]["fault"]["blocks"] == []
    assert "+    blocks: [sales]" in sp.diff(sp.SPEC_V1, new)


def test_playbook_changes_map_to_one_setting_each():
    keys = []
    for play in ag.PLAYBOOK.values():
        card = pd.Series(play)
        ch = ag.changes(card, sp.SPEC_V1, sp.PROCESS_V1)
        assert len(ch) == 1
        keys += list(ch)
    assert set(keys) == set(ev.FLAWS) | set(ev.OPTIONS)


def test_override_for_everyone_equals_the_global_setting():
    n = 1_500
    everyone = np.ones(n, bool)
    a = ev.simulate(n, seed=3, overrides=[({"no_stock_check": False}, everyone)])
    b = ev.simulate(n, seed=3, flaws={"no_stock_check": False})
    pd.testing.assert_frame_equal(a.log, b.log)


@pytest.fixture(scope="module")
def mined():
    past = ev.simulate(20_000, seed=0)
    return ag.mine(past.log, past.customers)


def test_agent_finds_the_planted_flaws(mined):
    _, _, findings = mined
    cards = ag.propose(findings)
    fixed = set()
    for _, card in cards[cards["testable"]].iterrows():
        fixed |= set(ag.changes(card, sp.SPEC_V1, sp.PROCESS_V1))
    assert set(ev.FLAWS) <= fixed


def test_triggers_are_not_changed_by_the_treatment(mined):
    _, _, findings = mined
    cards = ag.propose(findings)
    cards = cards[cards["testable"]]
    n = 6_000
    base = ag.customer_metrics(ev.simulate(n, seed=4))
    for _, card in cards.iterrows():
        settings = {**sp.settings(sp.SPEC_V1, sp.PROCESS_V1), **ag.changes(card, sp.SPEC_V1, sp.PROCESS_V1)}
        treated = ag.customer_metrics(ev.simulate(n, seed=4, flaws=settings))
        col = f"trigger_{card['trigger']}"
        # churn before the trigger can differ only through the change itself, which acts after it
        assert (base[col] == treated[col]).mean() > 0.998, card["title"]


def test_evaluate_returns_a_decision_per_card(mined):
    _, _, findings = mined
    cards = ag.propose(findings)
    cards = cards[cards["testable"]]
    world, masks = ag.run_experiments(cards, sp.SPEC_V1, sp.PROCESS_V1, n=8_000, seed=5)
    res = ag.evaluate(world, cards, masks)
    assert list(res.index) == list(cards.index)
    assert res["decision"].isin(["promote", "roll back", "no clear effect: roll back", "stopped"]).all()
    assert (res["treated"] < res["triggered"]).all()
