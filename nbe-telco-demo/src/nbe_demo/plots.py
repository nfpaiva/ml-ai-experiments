"""Plots for the notebooks. Static matplotlib, readable on GitHub."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# reference categorical palette, slots 1 and 2 (validated as a pair), and text inks
SEQUENCE_COLOR = "#257de0"   # blue: value in sequence
IMMEDIATE_COLOR = "#f47230"  # orange: value now
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e5e5e5"


def _style(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_2, length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_action_values(values: dict[str, pd.DataFrame], ncols: int = 2):
    """Small multiples: for each customer, each first action's value now vs in sequence.

    values: {customer name: DataFrame with columns 'immediate' and 'sequence', one row per action}.
    """
    names = list(values)
    nrows = int(np.ceil(len(names) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.2 * ncols, 3.6 * nrows), squeeze=False)
    xmin = min(0, min(v.values.min() for v in values.values()))
    xmax = max(v.values.max() for v in values.values()) * 1.25
    for ax, name in zip(axes.flat, names):
        df = values[name]
        y = np.arange(len(df))[::-1]
        h = 0.36
        ax.barh(y + h / 2 + 0.02, df["sequence"], height=h, color=SEQUENCE_COLOR, label="in sequence (true value)")
        ax.barh(y - h / 2 - 0.02, df["immediate"], height=h, color=IMMEDIATE_COLOR, label="now (one contact)")
        ax.set_yticks(y, df.index, color=TEXT)
        ax.set_xlim(xmin, xmax)
        ax.axvline(0, color=TEXT_2, linewidth=0.8)
        best_seq, best_now = df["sequence"].idxmax(), df["immediate"].idxmax()
        for action, col, dy, tag in [(best_seq, "sequence", h / 2 + 0.02, "best in sequence"),
                                     (best_now, "immediate", -h / 2 - 0.02, "best now")]:
            i = list(df.index).index(action)
            v = df.loc[action, col]
            ax.text(v + (xmax - xmin) * 0.01, y[i] + dy, f"{v:.0f} €  {tag}", va="center", fontsize=8.5, color=TEXT)
        ax.set_title(name, loc="left", color=TEXT, fontsize=11, fontweight="bold")
        ax.set_xlabel("euros per customer", color=TEXT_2, fontsize=9)
        _style(ax)
    for ax in axes.flat[len(names):]:
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def plot_plan_tree(plan: pd.DataFrame, first_action: str, value: float, title: str = "", ax=None):
    """One decision, its branches, and the best next action on each branch.

    plan: output of dp.plan_after (index = branch, columns probability, euros_now, next_action, value_after).
    """
    plan = plan.sort_values("probability", ascending=False)
    n = len(plan)
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 0.75 * n + 1.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.6, n - 0.4)
    ax.axis("off")
    ys = np.arange(n)[::-1]
    root_y = ys.mean()
    box = dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor=SEQUENCE_COLOR, linewidth=1.5)
    ax.text(0.1, root_y, f"{first_action}\nworth {value:.1f} €", ha="left", va="center", fontsize=10,
            color=TEXT, fontweight="bold", bbox=box)
    for y, (branch, r) in zip(ys, plan.iterrows()):
        ends = r.next_action == "(journey ends)"
        color = TEXT_2 if ends else SEQUENCE_COLOR
        ax.plot([1.65, 3.6], [root_y, y], color=color, linewidth=1.2 + 4 * r.probability, solid_capstyle="round")
        ax.text(3.7, y, f"{branch}", ha="left", va="center", fontsize=9.5, color=TEXT)
        ax.text(5.45, y, f"p = {r.probability:.2f}", ha="left", va="center", fontsize=9, color=TEXT_2)
        now = f"{r.euros_now:+.1f}" if abs(r.euros_now) < 10 else f"{r.euros_now:+.0f}"
        if ends:
            txt = f"{now} €, journey ends"
        else:
            txt = f"{now} € now  →  then {r.next_action}  (worth {r.value_after:.0f} €)"
        ax.text(6.45, y, txt, ha="left", va="center", fontsize=9, color=TEXT if not ends else TEXT_2)
    if title:
        ax.set_title(title, loc="left", color=TEXT, fontsize=11, fontweight="bold")
    return ax


METHOD_COLORS = {"Thompson sampling": "#257de0", "epsilon-greedy (10% random)": "#f47230", "greedy (no exploration)": "#00b894"}


def plot_bandit_runs(runs: dict, window: int = 250):
    """Two panels: cumulative regret, and share of exploration (rolling window). runs: {method: [run DataFrames]}."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for name, dfs in runs.items():
        color = METHOD_COLORS.get(name, TEXT_2)
        cum = np.mean([d["regret"].cumsum().to_numpy() for d in dfs], axis=0)
        expl = np.mean([d["explored"].rolling(window, min_periods=1).mean().to_numpy() for d in dfs], axis=0)
        x = np.arange(1, len(cum) + 1)
        axes[0].plot(x, cum, color=color, linewidth=2)
        axes[0].text(x[-1] * 1.01, cum[-1], name, color=TEXT, fontsize=9, va="center")
        axes[1].plot(x, 100 * expl, color=color, linewidth=2, label=name)
    axes[0].set_title("Cumulative regret (euros)", loc="left", color=TEXT, fontsize=11, fontweight="bold")
    axes[1].set_title(f"Exploration: % of choices not the current best guess (last {window})", loc="left",
                      color=TEXT, fontsize=11, fontweight="bold")
    for ax in axes:
        ax.set_xlabel("customers so far", color=TEXT_2, fontsize=9)
        _style(ax)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    axes[0].set_xlim(0, len(cum) * 1.35)
    axes[1].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def plot_ope(results: dict, truth: dict):
    """One panel per target policy: each estimator's estimate and 95% interval, and the true value (dashed).

    results: {policy name: DataFrame from ope.summarise}; truth: {policy name: true value}.
    """
    names = list(results)
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 3.2), sharey=True, squeeze=False)
    for ax, name in zip(axes[0], names):
        df = results[name]
        y = np.arange(len(df))[::-1]
        ax.hlines(y, df["low (2.5%)"], df["high (97.5%)"], color=SEQUENCE_COLOR, linewidth=2)
        ax.plot(df["estimate"], y, "o", color=SEQUENCE_COLOR, markersize=7,
                markeredgecolor="white", markeredgewidth=1.5)
        ax.axvline(truth[name], color=TEXT, linestyle="--", linewidth=1)
        ax.text(truth[name], len(df) - 0.4, f" truth {truth[name]:.0f} €", color=TEXT, fontsize=8.5, va="bottom")
        ax.set_yticks(y, df.index, color=TEXT)
        ax.set_title(name, loc="left", color=TEXT, fontsize=10.5, fontweight="bold", pad=14)
        ax.set_xlabel("estimated value per customer (€)", color=TEXT_2, fontsize=9)
        _style(ax)
    fig.tight_layout()
    return fig


def plot_policy_values(values: pd.Series, optimal: float, highlight: str = "", title: str = "", ax=None):
    """Horizontal bars: each policy's value as a share of the optimum. One highlighted bar."""
    values = values.sort_values()
    if ax is None:
        _, ax = plt.subplots(figsize=(7.5, 0.45 * len(values) + 0.8))
    colors = [SEQUENCE_COLOR if name == highlight else "#b8c4d6" for name in values.index]
    share = 100 * values / optimal
    ax.barh(values.index, share, color=colors, height=0.6)
    for y, (s, v) in enumerate(zip(share, values)):
        ax.text(s + 1, y, f"{s:.0f}%  ({v:.0f} EUR)", va="center", color=TEXT, fontsize=9)
    ax.axvline(100, color=TEXT_2, linewidth=1, linestyle=":")
    ax.set_xlim(0, 125)
    ax.set_xlabel("% of the optimal value per customer", color=TEXT_2)
    ax.tick_params(axis="y", labelcolor=TEXT)
    _style(ax)
    if title:
        ax.set_title(title, loc="left", color=TEXT, fontsize=11)
    return ax
