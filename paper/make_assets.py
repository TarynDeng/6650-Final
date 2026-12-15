"""Write the paper's result tables and figure from results_ext/report/.

    python experiments/run_extension.py --stage report   # first, if results changed
    python paper/make_assets.py

Creates paper/tables/rq1.tex, paper/tables/rq23.tex and
paper/figures/ (learning curves, exposure vs timing, fee curves). Every number comes from the report CSVs.
"""

import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "results_ext" / "report"
OUT = ROOT / "paper"
ALGOS = {"qlearning": "Q-learning", "sarsa": "SARSA", "dqn": "DQN", "ppo": "PPO"}
BASES = {"buy_and_hold": "Buy-and-hold", "dual_ma": "Dual MA (5/20)"}


def pct(x: float, digits: int = 1) -> str:
    """Signed percent in math mode (a real minus sign); '--' when missing."""
    return "--" if pd.isna(x) else f"${100 * x:+.{digits}f}$"


def interval(row) -> str:
    return f"[{pct(row.ci_low)}, {pct(row.ci_high)}]"


def diff(row) -> str:
    """Paired difference in points with its 95% interval, bold when it excludes zero."""
    text = f"{pct(row.mean_diff)} {interval(row)}"
    return rf"\textbf{{\boldmath {text}}}" if row.ci_low > 0 or row.ci_high < 0 else text


def _table(caption: str, label: str, spec: str, header: str, rows: list[str]) -> str:
    return "\n".join([r"\begin{table}[t]", r"\centering", rf"\caption{{{caption}}}",
                      rf"\label{{{label}}}", r"\footnotesize", r"\setlength{\tabcolsep}{3.5pt}",
                      rf"\begin{{tabular}}{{{spec}}}", r"\toprule", header, r"\midrule", *rows,
                      r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])


def rq1_table() -> str:
    s = pd.read_csv(REP / "rq1_summary.csv", index_col="method")
    vs = pd.read_csv(REP / "rq1_vs_baselines.csv")
    fees = pd.read_csv(REP / "fees_vs_fixed.csv")
    fees = fees[(fees["experiment"] == "exp1") & (fees["fee"] == 0.0)].set_index("a")
    rows = []
    for m, name in {**BASES, **ALGOS}.items():
        r = s.loc[m]
        twin = vs[(vs["a"] == m) & (vs["b"] == f"fixed_{m}")]
        twin_txt = diff(twin.iloc[0]) if len(twin) else "--"
        free_txt = diff(fees.loc[m]) if m in fees.index else "--"
        spread = "--" if pd.isna(r.seed_std) else f"{100 * r.seed_std:.1f}"
        rows.append(f"{name} & {pct(r.terminal_return)} {interval(r)} & ${r.sharpe:.2f}$ & "
                    f"{100 * r.avg_position:.0f} & {r.total_fees:.0f} & {spread} & "
                    f"{twin_txt} & {free_txt} \\\\")
    return _table(
        r"Experiment~1, one model per stock: test years 2020--2025 on the 20 training stocks "
        r"(120 stock-years, seeds averaged). Returns are percentages; paired differences in the "
        r"$\Delta$ columns are percentage points (pp), all with 95\% year-cluster intervals; "
        r"bold intervals exclude zero. Exposure is in percent, fees in dollars per year, and "
        r"seed SD is in percentage points (pp). The last two "
        r"columns compare each agent with its fixed-exposure twin at the training fee (0.1\%) "
        r"and with the same trained models re-evaluated without fees.",
        "tab:rq1", "lrrrrrrr",
        r"Method & Return (\%) [95\% CI] & Sharpe & Exposure (\%) & Fees (\$) & "
        r"Seed SD (pp) & $\Delta$ vs. Fixed (pp) & $\Delta$ vs. Twin, 0\% Fee (pp) \\", rows)


def rq23_table() -> str:
    s2 = pd.read_csv(REP / "rq2_summary.csv").set_index(["training", "method"])
    d2 = pd.read_csv(REP / "rq2_shared_minus_specific.csv")
    d2 = d2[d2["metric"] == "terminal_return"]
    s3 = pd.read_csv(REP / "rq3_summary.csv").set_index(["training", "method"])
    v3 = pd.read_csv(REP / "rq3_vs_baselines.csv")
    rows = []
    for budget, label in (("per_model", "100k"), ("total", "2M")):
        for m, name in ALGOS.items():
            seen = s2.loc[(f"shared_{budget}", m)]
            gap = d2[d2["a"] == f"{m} shared_{budget}"].iloc[0]
            unseen = s3.loc[(f"shared_{budget}", m)]
            pair = v3[(v3["training"] == f"shared_{budget}") & (v3["a"] == m)].set_index("b")
            rows.append(f"{name}, {label} & {pct(seen.terminal_return)} & {diff(gap)} & "
                        f"{pct(unseen.terminal_return)} & {diff(pair.loc['buy_and_hold'])} & "
                        f"{diff(pair.loc[f'fixed_{m}'])} \\\\")
        if budget == "per_model":
            rows.append(r"\addlinespace")
    bh_seen = s2.loc[("stock_specific", "buy_and_hold")].terminal_return
    bh_unseen = s3.loc[("shared_per_model", "buy_and_hold")].terminal_return
    ma_seen = s2.loc[("stock_specific", "dual_ma")].terminal_return
    ma_unseen = s3.loc[("shared_per_model", "dual_ma")].terminal_return
    rows += [r"\midrule", f"Buy-and-hold & {pct(bh_seen)} & & {pct(bh_unseen)} & & \\\\",
             f"Dual MA (5/20) & {pct(ma_seen)} & & {pct(ma_unseen)} & & \\\\"]
    return _table(
        r"Experiments~2 and~3, one shared model for the 20 training stocks, trained for 100{,}000 "
        r"steps (the budget of one stock-specific model) or 2{,}000{,}000 (all 20 together). "
        r"Left: the 20 training stocks (120 stock-years), and the paired difference from the "
        r"stock-specific models of Table~\ref{tab:rq1}. Right: the 10 unseen stocks (60 "
        r"stock-years), and paired differences from buy-and-hold and from the fixed-exposure "
        r"twin. Returns are percentages; all $\Delta$ columns report percentage-point "
        r"differences (pp), with 95\% year-cluster intervals; bold intervals exclude zero.",
        "tab:rq23", "lrrrrr",
        r"& \multicolumn{2}{c}{Training stocks (RQ2)} & \multicolumn{3}{c}{Unseen stocks (RQ3)} \\"
        "\n" r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}"
        "\n" r"Shared model & Return (\%) [95\% CI] & $\Delta$ vs. Individual (pp) & "
        r"Return (\%) [95\% CI] & $\Delta$ vs. Buy-and-Hold (pp) & $\Delta$ vs. Fixed (pp) \\",
        rows)


def main() -> None:
    (OUT / "tables").mkdir(exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)
    (OUT / "tables" / "rq1.tex").write_text(rq1_table())
    (OUT / "tables" / "rq23.tex").write_text(rq23_table())
    figs = ["learning_curves", "exposure_vs_timing", "fee_curves"]
    for f in figs:
        shutil.copy(REP / "figures" / f"{f}.png", OUT / "figures" / f"{f}.png")
    print("Wrote paper/tables/rq1.tex, paper/tables/rq23.tex and", ", ".join(f"{f}.png" for f in figs))


if __name__ == "__main__":
    main()
