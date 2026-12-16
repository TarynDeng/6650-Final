"""Figures of the walk-forward experiments, for the final report.

* learning curves: validation return during training, and training-episode
  returns, per algorithm (Experiment 1, averaged over stocks, folds, seeds);
* stock-specific vs shared training (RQ2) and seen vs unseen stocks (RQ3);
* mean return by market regime;
* return against market exposure, and return against maximum drawdown.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter, MultipleLocator, PercentFormatter  # noqa: E402

from .ext_jobs import ALGOS, _features  # noqa: E402
from .ext_stats import regimes, stock_years  # noqa: E402
from .universe import UNIVERSE_DIR  # noqa: E402

COLORS = {"qlearning": "#0072B2", "sarsa": "#009E73", "dqn": "#D55E00", "ppo": "#E69F00",
          "dual_ma": "#555555", "buy_and_hold": "#aaaaaa"}
LABELS = {"qlearning": "Q-learning", "sarsa": "SARSA", "dqn": "DQN", "ppo": "PPO",
          "dual_ma": "Dual MA", "buy_and_hold": "Buy-and-hold"}


def _save(fig, path: Path, rect=None) -> None:
    fig.tight_layout(rect=rect)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def learning_curves(root: Path, out: Path) -> None:
    from .ext_report import load_logs

    df = load_logs(root, "exp1")
    if df is None:
        return
    df["algo"] = df["run"].str.split("_").str[0]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.3))
    for algo in ALGOS:
        d = df[df["algo"] == algo]
        val = d.dropna(subset=["eval_return"]).groupby("env_step")["eval_return"].mean()
        axes[0].plot(val.index, val.values, label=LABELS[algo], color=COLORS[algo])
        tr = d.dropna(subset=["train_return"])
        tr = tr[tr["complete"].astype(bool)].copy()  # the last episode is cut by the step budget
        tr["bucket"] = (tr["env_step"] // 5000) * 5000
        tr = tr.groupby("bucket")["train_return"].mean()
        axes[1].plot(tr.index, tr.values, label=LABELS[algo], color=COLORS[algo])
    for ax in axes:
        ax.set_xlim(0, 100_000)
        ax.xaxis.set_major_locator(MultipleLocator(20_000))
        ax.xaxis.set_major_formatter(
            FuncFormatter(lambda value, _: "0" if value == 0 else f"{value / 1_000:.0f}K")
        )
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_xlabel("Environment Steps")
        ax.grid(axis="y", color="0.88", linewidth=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=10)
    axes[0].set_ylabel("Mean Return (%)")
    axes[0].set_title("Greedy return on the validation year", fontsize=12,
                      fontweight="normal", color="black")
    axes[1].set_title("Training-episode return (exploring)", fontsize=12,
                      fontweight="normal", color="black")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.015),
               ncol=4, frameon=False, fontsize=10)
    _save(fig, out / "learning_curves.png", rect=(0, 0.10, 1, 1.0))


def _bars(ax, table: pd.DataFrame, group: str, title: str) -> None:
    pivot = table.pivot_table(index="method", columns=group, values="terminal_return")
    pivot = pivot.reindex([m for m in (*ALGOS, "dual_ma", "buy_and_hold") if m in pivot.index])
    pivot.index = [LABELS.get(m, m) for m in pivot.index]
    pivot.plot.bar(ax=ax, rot=0)
    ax.axhline(0, color="black", lw=0.8)
    ax.set(title=title, ylabel="mean test return", xlabel="")


def training_comparison(exp1, exp2: dict, train: list, unseen: list, out: Path) -> None:
    frames = [stock_years(exp1[exp1["eval_ticker"].isin(train)]).assign(training="stock-specific")]
    unseen_frames = []
    for budget, df in exp2.items():
        frames.append(stock_years(df[df["eval_ticker"].isin(train)]).assign(training=f"shared ({budget})"))
        unseen_frames.append(stock_years(df[df["eval_ticker"].isin(unseen)])
                             .assign(training=f"shared ({budget})"))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    _bars(axes[0], pd.concat(frames), "training", "Training stocks (seen), test years")
    if unseen_frames:
        _bars(axes[1], pd.concat(unseen_frames), "training", "Unseen stocks, zero-shot")
    _save(fig, out / "seen_vs_unseen.png")


def regime_bars(exp1, train: list, out: Path) -> None:
    sy = stock_years(exp1[exp1["eval_ticker"].isin(train)])
    reg = regimes({t: _features(t, str(UNIVERSE_DIR)) for t in train}, sorted(sy["year"].unique()))
    sy = sy.merge(reg, on=["eval_ticker", "year"])
    n = sy.drop_duplicates(["eval_ticker", "year"])["regime"].value_counts()
    sy["regime"] = sy["regime"].map(lambda r: f"{r} ({n[r]})")
    fig, ax = plt.subplots(figsize=(8, 4))
    _bars(ax, sy, "regime", "Mean test return by market regime (stock-years)")
    _save(fig, out / "by_regime.png")


def scatters(exp1, train: list, out: Path) -> None:
    sy = stock_years(exp1[exp1["eval_ticker"].isin(train)])
    agg = sy.groupby("method")[["terminal_return", "avg_position", "max_drawdown"]].mean()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for m, row in agg.iterrows():
        c = COLORS.get(m, "#7b2cbf")
        axes[0].scatter(row["avg_position"], row["terminal_return"], color=c)
        axes[0].annotate(LABELS.get(m, m), (row["avg_position"], row["terminal_return"]), fontsize=8)
        axes[1].scatter(row["max_drawdown"], row["terminal_return"], color=c)
        axes[1].annotate(LABELS.get(m, m), (row["max_drawdown"], row["terminal_return"]), fontsize=8)
    axes[0].set(title="Return vs. market exposure", xlabel="Mean Share in Stock", ylabel="Mean Return")
    axes[1].set(title="Return vs. maximum drawdown", xlabel="Mean Max Drawdown")
    _save(fig, out / "return_vs_exposure_drawdown.png")


def make_figures(root: Path, exp1, exp2: dict, train: list, unseen: list, out: Path) -> None:
    learning_curves(root, out)
    training_comparison(exp1, exp2, train, unseen, out)
    regime_bars(exp1, train, out)
    scatters(exp1, train, out)
    from .ext_paper_figs import exposure_vs_timing, fee_curves
    if (root / "exp1" / "fee_sensitivity.csv").exists():
        exposure_vs_timing(root, train, out)
        fee_curves(out.parent, out)
