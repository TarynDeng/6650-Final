"""Summary of the beat-buy-and-hold study.

Unit: a stock-year (one stock in one test year), after averaging seeds. Each
method is compared with buy-and-hold on the same stock-years: the mean
difference in terminal return (percentage points), how many stock-years it
won, and a 95% interval that resamples whole test years (stocks in one year
share the market's move, so they are not independent samples). Each agent is
also compared with its fixed-exposure twin, which shows whether a gain came
from timing or only from holding a different average share.

Splits by beta group and by role ("train" stocks in unseen years, "unseen"
stocks never trained on).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .ext_stats import year_cluster_ci

KEYS = ["method", "group", "role", "stock", "year"]
METRICS = ["terminal_return", "stock_return", "excess_log", "avg_position", "n_trades", "total_fees",
           "sharpe", "max_drawdown"]


def load_rows(results_dir: str) -> pd.DataFrame:
    root = Path(results_dir)
    files = sorted((root / "runs").glob("*.csv")) + sorted((root / "post").glob("*.csv"))
    frames = [pd.read_csv(f, dtype={"stock": str}) for f in files if f.stat().st_size > 1]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def stock_years(rows: pd.DataFrame) -> pd.DataFrame:
    test = rows[rows["split"] == "test"]
    out = test.groupby(KEYS)[METRICS].mean()
    out["n_seeds"] = test.groupby(KEYS).size()
    return out.reset_index()


def compare(sy: pd.DataFrame, a: str, b: str, by=("group", "role")) -> pd.DataFrame:
    """``a - b`` in terminal return on the stock-years both methods cover."""
    idx = [*by, "stock", "year"]
    left = sy[sy["method"] == a].set_index(idx)["terminal_return"]
    right = sy[sy["method"] == b].set_index(idx)["terminal_return"]
    d = (left - right).dropna().rename("diff").reset_index()
    rows = []
    for key, g in d.groupby(list(by)):
        lo, hi = year_cluster_ci(g["diff"], g["year"]) if len(g) > 1 else (float("nan"),) * 2
        rows.append({**dict(zip(by, key, strict=True)), "method": a, "versus": b,
                     "mean_diff_pp": 100 * g["diff"].mean(), "ci_low_pp": 100 * lo, "ci_high_pp": 100 * hi,
                     "wins": int((g["diff"] > 0).sum()), "n_stock_years": len(g)})
    return pd.DataFrame(rows)


def method_table(sy: pd.DataFrame, by=("group", "role")) -> pd.DataFrame:
    agg = sy.groupby([*by, "method"]).agg(
        mean_return=("terminal_return", "mean"), mean_exposure=("avg_position", "mean"),
        trades_per_year=("n_trades", "mean"), fees=("total_fees", "mean"),
        max_drawdown=("max_drawdown", "mean"), n_stock_years=("terminal_return", "size"))
    return agg.reset_index()


def comparisons(sy: pd.DataFrame) -> pd.DataFrame:
    methods = sorted(set(sy["method"]) - {"buy_and_hold"})
    parts = [compare(sy, m, "buy_and_hold") for m in methods]
    parts += [compare(sy, m, f"fixed_{m}") for m in methods
              if not m.startswith("fixed_") and f"fixed_{m}" in set(sy["method"])]
    return pd.concat([p for p in parts if len(p)], ignore_index=True)


def write_report(results_dir: str) -> pd.DataFrame:
    rows = load_rows(results_dir)
    if rows.empty:
        raise SystemExit(f"no results under {results_dir}")
    sy = stock_years(rows)
    out = Path(results_dir) / "summary"
    out.mkdir(parents=True, exist_ok=True)
    sy.to_csv(out / "stock_years.csv", index=False)
    table, comp = method_table(sy), comparisons(sy)
    table.to_csv(out / "methods.csv", index=False)
    comp.to_csv(out / "comparisons.csv", index=False)
    lines = ["# Beat buy-and-hold: summary", "",
             "Test stock-years, seeds averaged. Differences in percentage points of terminal return.", "",
             "## Methods", "", table.round(4).to_markdown(index=False), "",
             "## Against buy-and-hold and against each agent's fixed-exposure twin", "",
             comp.round(2).to_markdown(index=False), ""]
    (out / "summary.md").write_text("\n".join(lines))
    return comp
