"""Summary statistics for the walk-forward experiments.

Unit of analysis: a stock-year (one stock in one test year), after averaging
the seeds. Seeds measure training randomness only and are never counted as
independent samples. Stocks in the same year share the market's move, so
confidence intervals resample whole test years (a cluster bootstrap): with
six test years they are rough, and are reported as such.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .walkforward import market_regime

METRICS = ["terminal_return", "sharpe", "max_drawdown", "ann_volatility", "avg_position",
           "total_fees", "turnover", "n_trades"]
KEYS = ["method", "eval_ticker", "year"]


def stock_years(df: pd.DataFrame, by=()) -> pd.DataFrame:
    """Seed-averaged metrics per (method, stock, test year), plus the seed spread."""
    keys = list(dict.fromkeys([*by, *KEYS]))
    test = df[df["split"] == "test"]
    out = test.groupby(keys)[METRICS].mean()
    out["seed_std"] = test.groupby(keys)["terminal_return"].std()
    out["n_seeds"] = test.groupby(keys).size()
    return out.reset_index()


def year_cluster_ci(values: pd.Series, years: pd.Series, n_boot: int = 10_000, seed: int = 0):
    """95% interval of the mean, resampling test years with all their stocks."""
    frame = pd.DataFrame({"v": np.asarray(values, float), "y": np.asarray(years)})
    groups = [g["v"].to_numpy() for _, g in frame.groupby("y")]
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        means.append(np.concatenate([groups[i] for i in pick]).mean())
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summary(sy: pd.DataFrame, by=("method",)) -> pd.DataFrame:
    """Mean metrics per method over stock-years, with a year-cluster interval of the return."""
    rows = []
    for key, g in sy.groupby(list(by)):
        lo, hi = year_cluster_ci(g["terminal_return"], g["year"])
        row = dict(zip(by, key if isinstance(key, tuple) else (key,), strict=True))
        row.update({m: g[m].mean() for m in METRICS})
        row.update({"median_return": g["terminal_return"].median(), "ci_low": lo, "ci_high": hi,
                    "seed_std": g["seed_std"].mean(), "n_stock_years": len(g),
                    "n_stocks": g["eval_ticker"].nunique()})
        rows.append(row)
    return pd.DataFrame(rows)


def paired(sy_a: pd.DataFrame, sy_b: pd.DataFrame, label_a: str, label_b: str,
           metric: str = "terminal_return") -> dict:
    """``a - b`` stock-year by stock-year on the stock-years both cover."""
    a = sy_a.set_index(["eval_ticker", "year"])[metric]
    b = sy_b.set_index(["eval_ticker", "year"])[metric]
    d = (a - b).dropna()
    years = d.index.get_level_values("year")
    lo, hi = year_cluster_ci(d.to_numpy(), years) if len(d) else (np.nan, np.nan)
    yearly = d.groupby(level="year").mean()
    return {"a": label_a, "b": label_b, "metric": metric, "mean_diff": d.mean(), "ci_low": lo,
            "ci_high": hi, "a_wins": int((d > 0).sum()), "n_stock_years": len(d),
            "years_a_ahead": int((yearly > 0).sum()), "n_years": len(yearly)}


def regimes(features_by_ticker: dict, years) -> pd.DataFrame:
    """Up / down / sideways label of each stock-year from its own price change."""
    rows = []
    for ticker, f in features_by_ticker.items():
        for y in years:
            closes = f["Close"][f.index.year <= y]
            start = closes[closes.index.year < y].iloc[-1]
            ret = float(closes.iloc[-1] / start - 1.0)
            rows.append({"eval_ticker": ticker, "year": y, "price_return": ret,
                         "regime": market_regime(ret)})
    return pd.DataFrame(rows)
