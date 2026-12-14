"""Walk-forward folds: features with the open price and the MA signal, split by year.

Fold for test year T (``WalkForwardConfig``):
    * train: trading days of years ``first_train_year`` .. T-2;
    * val:   the last trading day of T-2, then the trading days of T-1;
    * test:  the last trading day of T-1, then the trading days of T.

The extra first day of the validation and test windows is the decision day:
the first order is decided at that close and fills at the year's first
open, so an evaluation covers the whole calendar year.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import compute_market_features, load_price_data
from .ext_config import BaselineConfig, WalkForwardConfig


def add_ma_signal(features: pd.DataFrame, prices: pd.DataFrame, cfg: BaselineConfig) -> pd.DataFrame:
    """``ma_signal`` = sign(MA_short - MA_long) of closes up to and including each day."""
    close = prices["Close"].astype(float)
    diff = close.rolling(cfg.ma_short).mean() - close.rolling(cfg.ma_long).mean()
    out = features.copy()
    out["ma_signal"] = np.sign(diff.reindex(out.index)).astype(int)
    return out


def load_features(ticker: str, raw_dir: Path, wf: WalkForwardConfig | None = None,
                  bl: BaselineConfig | None = None) -> pd.DataFrame:
    """Open, Close, the three market features and the MA signal for one ticker."""
    wf, bl = wf or WalkForwardConfig(), bl or BaselineConfig()
    prices = load_price_data(ticker, wf.download_start, wf.download_end, cache_dir=raw_dir)
    return add_ma_signal(compute_market_features(prices), prices, bl)


def _years(df: pd.DataFrame, first: int, last: int) -> pd.DataFrame:
    y = df.index.year
    return df.loc[(y >= first) & (y <= last)]


def _year_with_decision_day(df: pd.DataFrame, year: int) -> pd.DataFrame:
    """The trading days of ``year``, preceded by the last trading day before it."""
    before = df.loc[df.index.year < year]
    if before.empty:
        raise ValueError(f"no trading day before {year}")
    window = pd.concat([before.iloc[[-1]], df.loc[df.index.year == year]])
    if len(window) < 200:
        raise ValueError(f"{year} has only {len(window) - 1} trading days")
    return window


def fold_splits(features: pd.DataFrame, test_year: int, wf: WalkForwardConfig | None = None) -> dict:
    """``{"train", "val", "test"}`` DataFrames for the fold that tests ``test_year``."""
    wf = wf or WalkForwardConfig()
    train = _years(features, wf.first_train_year, test_year - 2)
    if len(train) < 252:
        raise ValueError(f"fold {test_year}: only {len(train)} training days")
    return {"train": train, "val": _year_with_decision_day(features, test_year - 1),
            "test": _year_with_decision_day(features, test_year)}


def pooled(frames) -> pd.DataFrame:
    """Stack several stocks' training rows, for fitting bins and scaling on a pool."""
    return pd.concat(list(frames), ignore_index=True)


def price_return(window: pd.DataFrame) -> float:
    """Close-to-close price change over a window (first row is the decision day)."""
    return float(window["Close"].iloc[-1] / window["Close"].iloc[0] - 1.0)


def market_regime(ret: float, threshold: float = 0.10) -> str:
    """Label a stock-year by its own price change: up, down, or sideways."""
    if ret > threshold:
        return "up"
    if ret < -threshold:
        return "down"
    return "sideways"
