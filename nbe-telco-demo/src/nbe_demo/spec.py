"""NBE written as a versioned spec: journeys, state, actions, policy and experiments.

If NBE's logic lives in config, most improvements are reviewable diffs rather than code: a guardrail,
a new state variable computed from data DemoTel already has, a new action executed by a team that
already exists. The improvement agent (agent.py) proposes such diffs; people approve them.

Process fixes are not NBE's to make. They live in the process owners' settings (PROCESS_V1) and reach
them as tickets.

``settings`` translates a spec and the process settings into the simulator's settings
(events.FLAWS and events.OPTIONS), so a change to the spec changes what happens to simulated customers.
"""
from __future__ import annotations

import copy
import difflib

SPEC_V1 = {
    "version": 1,
    "journeys": {
        "fault": {"trigger": "care call about the internet", "goal": "fault fixed", "blocks": []},
        "sales": {"trigger": "propensity score fires, or the calendar", "goal": "upgrade sold", "blocks": []},
        "drift": {"trigger": "data usage drops by half", "goal": "customer stays", "blocks": []},
    },
    "state": {
        "open_journeys": {"from": "event log, journeys.cut"},
        "days_open": {"from": "first event of the open journey"},
        "promises_pending": {"from": "referrals, bookings and shipments not yet done"},
        "upgrade_score": {"from": "propensity model; fires after a care call about the internet"},
    },
    "actions": {
        "upgrade_offer": {"channel": "app or email", "cost_eur": 0.05, "executor": "campaign engine",
                          "eligible_when": "upgrade_score fires, or calendar and data_gb >= 30"},
    },
    "policy": {"calendar_every_days": 14, "calendar_max_offers": 6, "exploration_share": 0.0},
    "experiments": {},
}

PROCESS_V1 = {
    "care": {"stock_check_before_referral": False},
    "field": {"rebook_after_no_show": "customer calls"},
}


def settings(spec: dict, process: dict = PROCESS_V1) -> dict:
    """The simulator settings that a spec and the process settings imply."""
    actions, state = spec["actions"], spec["state"]
    return {
        "no_stock_check": not process["care"]["stock_check_before_referral"],
        "no_proactive_rebooking": "apology_and_rebook" not in actions,
        "sell_during_fault": "sales" not in spec["journeys"]["fault"]["blocks"],
        "ignore_coverage_signal": not ("coverage_mention" in state and "mesh_offer" in actions),
        "drift_retention_call": "retention_call" in actions,
    }


def apply(doc: dict, ops: list[tuple]) -> dict:
    """A new version of a spec (or process settings) with the operations applied.

    ops: ("set", "a.b.c", value) sets a key; ("append", "a.b", value) appends to a list.
    """
    out = copy.deepcopy(doc)
    for op, path, value in ops:
        *parents, key = path.split(".")
        node = out
        for p in parents:
            node = node.setdefault(p, {})
        if op == "set":
            node[key] = copy.deepcopy(value)
        elif op == "append":
            node.setdefault(key, [])
            if value not in node[key]:
                node[key].append(value)
        else:
            raise ValueError(op)
    if "version" in out:
        out["version"] = doc["version"] + 1
    return out


def to_text(doc, indent: int = 0) -> str:
    """A YAML-like rendering, for reading and for diffs (no YAML library needed)."""
    pad = "  " * indent
    lines = []
    for k, v in doc.items():
        if isinstance(v, dict):
            if v:
                lines.append(f"{pad}{k}:")
                lines.append(to_text(v, indent + 1))
            else:
                lines.append(f"{pad}{k}: {{}}")
        elif isinstance(v, list):
            lines.append(f"{pad}{k}: [{', '.join(map(str, v))}]")
        else:
            lines.append(f"{pad}{k}: {v}")
    return "\n".join(lines)


def diff(old: dict, new: dict, name: str = "nbe_spec") -> str:
    """Unified diff between two versions, as a reviewer would read it."""
    a, b = to_text(old).splitlines(), to_text(new).splitlines()
    va = f"v{old['version']}" if "version" in old else "now"
    vb = f"v{new['version']}" if "version" in new else "proposed"
    return "\n".join(difflib.unified_diff(a, b, f"{name} {va}", f"{name} {vb}", lineterm="", n=1))
