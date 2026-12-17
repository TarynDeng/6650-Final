"""Experiment 4 table, appendix table and figure for the paper.

    python paper/exp4_assets.py

Reads the group-level summary of the beat-buy-and-hold study
(paper/data/exp4_methods.csv and exp4_comparisons.csv, transcribed from
results_bh/summary/summary.md; the stock-level results stay with the CRSP
data, which WRDS licenses) and writes

    paper/tables/rq4.tex            main results (Table 3)
    paper/tables/exp4_activity.tex  exposure, trading and drawdown (Appendix B)
    paper/figures/exp4_exposure.png return against exposure (Figure 4)
"""

from __future__ import annotations

import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ext_plots import COLORS, LABELS  # noqa: E402

DATA = ROOT / "paper" / "data"
GROUPS = {"low": r"Low beta ($\beta < 0.8$)", "high": r"High beta ($\beta \geq 0.8$)"}
FIG_GROUPS = {"low": "Low beta", "high": "High beta"}
ROLES = {"train": "training stocks", "unseen": "unseen stocks"}
AGENTS = {"dqn": "DQN", "ppo": "PPO", "ens_dqn": "DQN ensemble", "ens_ppo": "PPO ensemble"}
GRAY = "#8a8a8a"


def rounded(x: float, digits: int = 1) -> Decimal:
    """Round half away from zero, as the printed summary would be rounded by hand."""
    return Decimal(repr(round(float(x), 6))).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)


def num(x: float, digits: int = 1) -> str:
    """Signed number in math mode with a real minus sign; no sign on zero."""
    d = rounded(x, digits)
    return f"${abs(d):.{digits}f}$" if d == 0 else f"${d:+.{digits}f}$"


def diff(row) -> str:
    """Paired difference in points with its interval, bold when the interval excludes zero."""
    text = f"{num(row.mean_diff_pp)} [{num(row.ci_low_pp)}, {num(row.ci_high_pp)}]"
    return rf"\textbf{{\boldmath {text}}}" if row.ci_low_pp > 0 or row.ci_high_pp < 0 else text


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    m = pd.read_csv(DATA / "exp4_methods.csv").set_index(["group", "role", "method"])
    c = pd.read_csv(DATA / "exp4_comparisons.csv").set_index(["group", "role", "method", "versus"])
    return m, c


def main_table(m: pd.DataFrame, c: pd.DataFrame) -> str:
    rows = []
    for g, glabel in GROUPS.items():
        n = {r: int(m.loc[(g, r, "buy_and_hold"), "n_stock_years"]) for r in ROLES}
        rows.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{{glabel}}}: {n['train']} and {n['unseen']} "
                    r"stock-years} \\")
        for meth, label in [("buy_and_hold", "Buy-and-hold"), ("dual_ma", "Dual MA (5/20)"), *AGENTS.items()]:
            cells = [rf"\quad {label}"]
            for r in ROLES:
                cells.append(num(100 * m.loc[(g, r, meth), "mean_return"]))
                if meth == "buy_and_hold":
                    cells += ["", ""]
                    continue
                cells.append(diff(c.loc[(g, r, meth, "buy_and_hold")]))
                key = (g, r, meth, f"fixed_{meth}")
                cells.append(diff(c.loc[key]) if key in c.index else "--")
            rows.append(" & ".join(cells) + r" \\")
        if g == "low":
            rows.append(r"\addlinespace")
    head = (r"& \multicolumn{3}{c}{Training stocks} & \multicolumn{3}{c}{Unseen stocks} \\"
            "\n" r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}" "\n"
            r"Method & Return (\%) & \shortstack[c]{$\Delta$ vs.\\Buy-and-Hold (pp)} & "
            r"\shortstack[c]{$\Delta$ vs.\\Fixed (pp)} & Return (\%) & "
            r"\shortstack[c]{$\Delta$ vs.\\Buy-and-Hold (pp)} & \shortstack[c]{$\Delta$ vs.\\Fixed (pp)} \\")
    caption = (r"Experiment~4, one shared model per beta group trained on its 12 training stocks for "
               r"1{,}000{,}000 weekly decisions (3 seeds), test years 2020--2025. Left: the training stocks "
               r"in the test years. Right: the 6 unseen stocks of each group. Stocks acquired or delisted "
               r"before the end of 2025 have fewer test years, so the counts fall short of 72 and 36. "
               r"Ensembles combine the three seeds, and every agent and ensemble is compared with its own "
               r"fixed-exposure baseline. Returns are percentages; $\Delta$ columns are paired differences "
               r"in percentage points (pp) with 95\% year-cluster intervals; bold intervals exclude zero.")
    return "\n".join([r"\begin{table}[tbp]", r"\centering", rf"\caption{{{caption}}}",
                      r"\label{tab:rq4}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
                      r"\begin{adjustbox}{max width=\linewidth}",
                      r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule", head, r"\midrule", *rows,
                      r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}", ""])


def activity_table(m: pd.DataFrame) -> str:
    methods = [("buy_and_hold", "Buy-and-hold"), ("dual_ma", "Dual MA (5/20)"), ("dqn", "DQN"),
               ("fixed_dqn", "Fixed (DQN)"), ("ppo", "PPO"),
               ("fixed_ppo", "Fixed (PPO)"), ("ens_dqn", "DQN ensemble"),
               ("ens_ppo", "PPO ensemble")]
    rows = []
    for g, glabel in GROUPS.items():
        rows.append(rf"\multicolumn{{9}}{{@{{}}l}}{{\textit{{{glabel}}}}} \\")
        for meth, label in methods:
            cells = [rf"\quad {label}"]
            for r in ROLES:
                x = m.loc[(g, r, meth)]
                cells += [f"{rounded(100 * x.mean_exposure, 0)}", f"{rounded(x.trades_per_year)}",
                          f"{rounded(x.fees, 0)}", f"{rounded(100 * x.max_drawdown)}"]
            rows.append(" & ".join(cells) + r" \\")
        if g == "low":
            rows.append(r"\addlinespace")
    sub = (r"\makecell[r]{Exposure\\(\%)} & Trades & \makecell[r]{Fees\\(\$)} & "
           r"\makecell[r]{Max. draw-\\down (\%)}")
    head = (r"& \multicolumn{4}{c}{Training stocks} & \multicolumn{4}{c}{Unseen stocks} \\"
            "\n" r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}" "\n" rf"Method & {sub} & {sub} \\")
    caption = (r"Experiment~4: mean stock exposure, trades and fees per year, and maximum drawdown within "
               r"the year, per stock-year (seeds averaged). Fixed: the agent's fixed-exposure baseline, "
               r"which buys once and holds.")
    return "\n".join([r"\begin{table}[!htbp]", r"\centering", rf"\caption{{{caption}}}",
                      r"\label{tab:exp4activity}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
                      r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule", head, r"\midrule", *rows,
                      r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])


def _panel(ax, m: pd.DataFrame, g: str, r: str) -> None:
    bh = 100 * m.loc[(g, r, "buy_and_hold"), "mean_return"]
    ax.plot([0, 1], [0, bh], ls="--", color=GRAY, lw=1)
    ax.scatter(1, bh, marker="D", s=30, color=GRAY, zorder=3)
    ax.annotate("Buy-and-hold", (1, bh), xytext=(-4, 6), textcoords="offset points", ha="right",
                fontsize=8, color=GRAY)
    ma = m.loc[(g, r, "dual_ma")]
    ax.scatter(ma.mean_exposure, 100 * ma.mean_return, marker="^", s=30, color=COLORS["dual_ma"], zorder=3)
    ax.annotate("Dual MA", (ma.mean_exposure, 100 * ma.mean_return), xytext=(5, -3),
                textcoords="offset points", fontsize=8, color=COLORS["dual_ma"])
    for a in ("dqn", "ppo"):
        t, x = m.loc[(g, r, f"fixed_{a}")], m.loc[(g, r, a)]
        c = COLORS[a]
        ax.annotate("", (x.mean_exposure, 100 * x.mean_return), (t.mean_exposure, 100 * t.mean_return),
                    arrowprops=dict(arrowstyle="-|>", color=c, lw=1.4, shrinkA=4, shrinkB=4))
        ax.scatter(t.mean_exposure, 100 * t.mean_return, marker="s", s=28, facecolor="white",
                   edgecolor=c, lw=1.4, zorder=3)
        ax.scatter(x.mean_exposure, 100 * x.mean_return, s=34, color=c, zorder=3)
        ax.annotate(LABELS[a], (x.mean_exposure, 100 * x.mean_return), xytext=(-6, 5),
                    textcoords="offset points", ha="right", fontsize=8, color=c)
    n = int(m.loc[(g, r, "buy_and_hold"), "n_stock_years"])
    ax.set_title(f"{FIG_GROUPS[g]}, {ROLES[r]} ({n} stock-years)", fontsize=10.5, color="black")
    ax.set_xlim(0.25, 1.05)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.axhline(0, color="#cccccc", lw=0.8, zorder=0)
    ax.set_axisbelow(True)


def figure(m: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(8, 6.2), sharex=True)
    for i, g in enumerate(GROUPS):
        for j, r in enumerate(ROLES):
            _panel(axes[i, j], m, g, r)
        lo = min(axes[i, 0].get_ylim()[0], axes[i, 1].get_ylim()[0])
        hi = max(axes[i, 0].get_ylim()[1], axes[i, 1].get_ylim()[1])
        for ax in axes[i]:
            ax.set_ylim(lo, hi + 1)
        axes[i, 0].set_ylabel("Mean Test Return (%)")
    for ax in axes[1]:
        ax.set_xlabel("Mean Stock Exposure")
    handles = [plt.Line2D([], [], marker="s", ls="", mfc="white", mec="k", label="fixed-exposure baseline"),
               plt.Line2D([], [], marker="o", ls="", color="k", label="RL agent")]
    axes[1, 1].legend(handles=handles, loc="lower right", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    m, c = load()
    (ROOT / "paper" / "tables" / "rq4.tex").write_text(main_table(m, c))
    (ROOT / "paper" / "tables" / "exp4_activity.tex").write_text(activity_table(m))
    figure(m, ROOT / "paper" / "figures" / "exp4_exposure.png")
    print("Wrote tables/rq4.tex, tables/exp4_activity.tex, figures/exp4_exposure.png")


if __name__ == "__main__":
    main()
