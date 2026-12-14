"""Trading metrics for one evaluation episode (one stock-year).

All metrics use the daily portfolio values V_0 .. V_T of ``run_policy``:

* cumulative return ``V_T / V_0 - 1``;
* annualized volatility: std of daily log returns times sqrt(252);
* Sharpe ratio: mean / std of daily log returns times sqrt(252), with a
  zero risk-free rate (NaN when the portfolio never moves, e.g. all cash);
* maximum drawdown: the largest fall from a running peak, ``max(1 - V/peak)``;
* turnover: total traded value divided by the mean portfolio value;
* exposure (``avg_position``) and fees come from ``run_policy`` itself.
"""

from __future__ import annotations

import numpy as np

TRADING_DAYS = 252


def daily_log_returns(values) -> np.ndarray:
    v = np.asarray(values, dtype=float)
    return np.diff(np.log(v))


def annualized_volatility(values) -> float:
    r = daily_log_returns(values)
    return float(r.std(ddof=1) * np.sqrt(TRADING_DAYS)) if len(r) > 1 else float("nan")


def sharpe_ratio(values) -> float:
    r = daily_log_returns(values)
    sd = r.std(ddof=1) if len(r) > 1 else 0.0
    if sd < 1e-12:
        return float("nan")
    return float(r.mean() / sd * np.sqrt(TRADING_DAYS))


def max_drawdown(values) -> float:
    v = np.asarray(values, dtype=float)
    return float(np.max(1.0 - v / np.maximum.accumulate(v)))


def episode_metrics(result: dict) -> dict:
    """Extra metrics for a ``run_policy`` result."""
    values = result["values"]
    return {"sharpe": sharpe_ratio(values), "max_drawdown": max_drawdown(values),
            "ann_volatility": annualized_volatility(values),
            "turnover": float(result.get("traded_value", 0.0) / np.mean(values))}
