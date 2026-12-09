"""Event log simulator (events.py) and journey mining (journeys.py)."""
import numpy as np
import pandas as pd
import pytest

from nbe_demo import events as ev, journeys as jm

N = 3_000
NO_FLAWS = {f: False for f in ev.FLAWS}


@pytest.fixture(scope="module")
def world():
    return ev.simulate(N, seed=0)


@pytest.fixture(scope="module")
def fixed():
    return ev.simulate(N, seed=0, flaws=NO_FLAWS)


@pytest.fixture(scope="module")
def cut(world):
    return jm.cut(world.log)


def test_same_seed_same_log(world):
    again = ev.simulate(N, seed=0)
    pd.testing.assert_frame_equal(world.log, again.log)


def test_flaws_do_not_change_customers_or_faults(world, fixed):
    pd.testing.assert_frame_equal(world.customers, fixed.customers)
    # a fault that starts while another is open is absorbed by it, so a fix can change which faults
    # happen; the faults in both runs must be the same faults
    both = world.faults.merge(fixed.faults, on=["customer_id", "start"], suffixes=("", "_fixed"))
    assert len(both) >= 0.97 * len(world.faults)
    assert (both["kind"] == both["kind_fixed"]).all()
    assert (both["coverage_mention"] == both["coverage_mention_fixed"]).all()


def test_log_is_ordered_and_every_activity_has_a_system(world):
    log = world.log
    assert log["system"].notna().all()
    assert (log.groupby("customer_id")["day"].diff().dropna() >= 0).all()
    assert log["day"].between(0, ev.DAYS).all()


def test_nothing_after_churn(world):
    log = world.log
    churn = log[log["activity"] == "churn"].groupby("customer_id")["day"].min()
    after = log["customer_id"].map(churn)
    assert not (log["day"] > after).any()


def test_planted_flaws_show_only_when_switched_on(world, fixed):
    acts = world.log["activity"].value_counts()
    acts_fixed = fixed.log["activity"].value_counts()
    assert acts.get("store_no_stock", 0) > 0 and acts_fixed.get("store_no_stock", 0) == 0
    assert acts.get("mesh_offer", 0) == 0 and acts_fixed.get("mesh_offer", 0) > 0
    assert acts.get("apology_sent", 0) == 0 and acts_fixed.get("apology_sent", 0) > 0
    assert (world.log["trigger"] == "score").any() and not (fixed.log["trigger"] == "score").any()
    assert (fixed.faults["offers_during"] == 0).all()


def test_fixing_all_flaws_pays(world, fixed):
    assert ev.value_per_customer(fixed).mean() > ev.value_per_customer(world).mean()


def test_every_event_in_exactly_one_journey(world, cut):
    log, J = cut
    assert len(log) == len(world.log)
    assert (log["journey_id"] > 0).all()
    assert set(log["journey_id"]) == set(J.index)
    assert (J["end"] >= J["start"]).all()
    # a journey belongs to one customer
    assert (log.groupby("journey_id")["customer_id"].nunique() == 1).all()


def test_fault_journeys_match_the_faults(world, cut):
    _, J = cut
    n_fault_journeys = (J["journey"] == "fault").sum()
    assert abs(n_fault_journeys - len(world.faults)) <= 0.02 * len(world.faults) + 2
    fault_j = J[J["journey"] == "fault"]
    assert (fault_j["variant"].map(lambda v: v[0]) == "care_call").mean() > 0.99


def test_variants_shares_sum_to_one(cut):
    _, J = cut
    v = jm.variants(J, "fault", top=None)
    assert v["journeys"].sum() == (J["journey"] == "fault").sum()
    assert np.isclose(v["share"].sum(), 1.0)


def test_dfg_counts_every_step(cut):
    log, J = cut
    m = jm.dfg(log, "fault")
    n_events = (log["journey"] == "fault").sum()
    n_journeys = (J["journey"] == "fault").sum()
    assert m.to_numpy().sum() == n_events + n_journeys     # each event has one successor, plus one start per journey


def test_journey_state_uses_only_the_past(cut):
    log, J = cut
    day = 60.0
    full = jm.journey_state(log, J, day)
    past = log[log["day"] <= day]
    truncated = jm.journey_state(past, J, day)
    cols = ["days_open", "last_activity", "care_calls", "handoffs", "promises_pending", "coverage_mention", "nbe_offers_28d"]
    pd.testing.assert_frame_equal(full[cols], truncated[cols])


def test_overlay_counts_offers_inside_faults(cut):
    log, J = cut
    ov = jm.overlay(log, J, inside="fault", of="sales")
    faults = J[J["journey"] == "fault"]
    assert list(ov.index) == list(faults.index)
    offers = log[log["activity"] == "offer_sent"]
    for jid in faults.index[:200]:
        f = faults.loc[jid]
        mine = offers[(offers["customer_id"] == f["customer_id"]) & offers["day"].between(f["start"], f["end"])]
        assert ov.loc[jid].get("offer_sent", 0) == len(mine)
