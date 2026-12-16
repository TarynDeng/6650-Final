"""Two summary figures for the paper, drawn from the report tables.

* exposure_vs_timing: each agent against its fixed-exposure twin, at the
  training fee and with the same models re-evaluated without fees
  (Experiment 1, training stocks);
* fee_curves: mean test return of every method at fees of 0 to 0.5%.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .ext_jobs import ALGOS  # noqa: E402
from .ext_plots import COLORS, LABELS, _save  # noqa: E402

GRAY = "#8a8a8a"


def _style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def _exposure(root: Path, train: list) -> pd.DataFrame:
    """Mean share in stock and return per method and fee (seeds averaged per stock-year)."""
    d = pd.read_csv(root / "exp1" / "fee_sensitivity.csv")
    d = d[(d["split"] == "test") & d["eval_ticker"].isin(train)]
    sy = d.groupby(["method", "fee", "eval_ticker", "year"])[["avg_position", "terminal_return"]].mean()
    return sy.groupby(["method", "fee"]).mean()


def _exposure_panel(ax, agg: pd.DataFrame, fee: float, title: str, label_line: bool) -> None:
    bh = agg.loc[("buy_and_hold", fee), "terminal_return"] * 100
    ax.plot([0, 1], [0, bh], ls="--", color=GRAY, lw=1)
    ax.scatter(1, bh, marker="D", s=30, color=GRAY, zorder=3)
    ax.annotate("Buy-and-hold", (1, bh), xytext=(-4, 6), textcoords="offset points",
                ha="right", fontsize=8, color=GRAY)
    for a in ALGOS:
        tx, ty = agg.loc[(f"fixed_{a}", fee)] * [1, 100]
        x, y = agg.loc[(a, fee)] * [1, 100]
        c = COLORS[a]
        ax.annotate("", (x, y), (tx, ty), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.4,
                                                          shrinkA=4, shrinkB=4))
        ax.scatter(tx, ty, marker="s", s=28, facecolor="white", edgecolor=c, lw=1.4, zorder=3)
        ax.scatter(x, y, s=34, color=c, zorder=3)
        ax.annotate(LABELS[a], (x, y), xytext=(5, -10), textcoords="offset points",
                    fontsize=8, color=c)
    ax.set(xlim=(0.2, 1.05), ylim=(-1, 14),
           xlabel="Mean Share of the Portfolio in Stock")
    ax.set_title(title, fontsize=12, fontweight="normal", color="black")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    _style(ax)
    if label_line:
        _line_label(ax, 0.9, bh, "constant share of stock")


def _line_label(ax, x: float, bh: float, text: str) -> None:
    """Write text along the line from (0, 0) to (1, bh), just below it."""
    fig = ax.figure
    fig.canvas.draw()
    p0, p1 = ax.transData.transform([(0, 0), (1, bh)])
    angle = np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
    ax.text(x, x * bh - 0.6, text, color=GRAY, fontsize=7.5, rotation=angle,
            rotation_mode="anchor", ha="center", va="top")


def exposure_vs_timing(root: Path, train: list, out: Path) -> None:
    agg = _exposure(root, train)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.3), sharey=True)
    _exposure_panel(axes[0], agg, 0.001, "Fee 0.1% (as trained)", True)
    _exposure_panel(axes[1], agg, 0.0, "No fee (same models)", False)
    axes[0].set_ylabel("Mean Test Return (%)")
    handles = [plt.Line2D([], [], marker="s", ls="", mfc="white", mec="k", label="fixed-exposure twin"),
               plt.Line2D([], [], marker="o", ls="", color="k", label="RL agent")]
    axes[1].legend(handles=handles, loc="lower right", fontsize=8, frameon=False)
    _save(fig, out / "exposure_vs_timing.png")


def fee_curves(report: Path, out: Path) -> None:
    t = pd.read_csv(report / "fees_mean_return.csv")
    t = t[t["experiment"] == "exp1"].set_index("method").drop(columns="experiment")
    fees = [float(f) * 100 for f in t.columns]
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    ax.axhline(0, color="#bbbbbb", lw=0.8)
    ax.axvline(0.1, color="#808080", lw=1.5, ls=":", zorder=0)
    nudge = {"sarsa": 5, "dqn": -5, "dual_ma": 5}
    for m in ["buy_and_hold", "dual_ma", *ALGOS]:
        y = t.loc[m].to_numpy() * 100
        if m == "buy_and_hold":
            color, line_style, line_width = "#4D4D4D", "--", 1.8
        elif m == "dual_ma":
            color, line_style, line_width = "#9467BD", "--", 1.8
        else:
            color, line_style, line_width = COLORS[m], "-", 1.6
        ax.plot(fees, y, marker="o", ms=3.5, lw=line_width, color=color, ls=line_style)
        ax.annotate(LABELS[m], (fees[-1], y[-1]), xytext=(5, nudge.get(m, 0)), textcoords="offset points",
                    va="center", fontsize=8, color=color)
    ax.set(xlabel="Fee per Trade (%)", ylabel="Mean Test Return (%)", xticks=fees,
           xlim=(-0.02, 0.62), ylim=(-16, 14))
    ax.set_xticklabels([f"{f:g}" for f in fees])
    ax.text(0.1, 1.03, "Training fee (0.1%)", transform=ax.get_xaxis_transform(),
            ha="center", va="bottom", fontsize=11, fontweight="medium",
            color="#333333", clip_on=False)
    _style(ax)
    _save(fig, out / "fee_curves.png")
