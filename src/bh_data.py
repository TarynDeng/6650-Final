"""Data for the beat-buy-and-hold study: beta groups, the stock sample, fold windows.

Layout of a prepared dataset (``BHDataConfig.data_dir``, built by
``experiments/build_bh_data.py``, git-ignored because CRSP prices are licensed)::

    universe_all.csv   every candidate: id, ticker, beta, group, first/last date, delisted
    universe.csv       the sampled stocks, with role "train" or "unseen"
    prices/<id>.csv    Date, Open, High, Low, Close, Volume, delisted (adjusted prices)
    market/SPY.csv     Date, Close
    market/VIX.csv     Date, Close

Beta is estimated once, on weekly returns from ``beta_start`` to ``beta_end``
(2005-2007, before the first training year), so the grouping uses no
information from any training, validation or test year.
"""

from __future__ import annotations

import json
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .bh_config import BHConfig, BHDataConfig
from .bh_features import build_features

MIN_TRAIN_ROWS = 64    # a stock needs this many training days to join a fold's pool


def config_for(data_dir: str) -> BHConfig:
    """``BHConfig`` with the first training year and test years a dataset fixes in ``dataset.json``."""
    cfg, path = BHConfig(), Path(data_dir) / "dataset.json"
    if not path.exists():
        return cfg
    meta = json.loads(path.read_text())
    changes = {k: (tuple(meta[k]) if k == "test_years" else meta[k])
               for k in ("first_train_year", "test_years") if k in meta}
    return replace(cfg, data=replace(cfg.data, **changes))


def weekly_beta(close: pd.Series, spy: pd.Series, start: str, end: str, min_weeks: int) -> float:
    """OLS beta of weekly log returns against SPY's; NaN with too few weeks."""
    both = pd.concat([close.astype(float), spy.astype(float)], axis=1, keys=["s", "m"])
    both = both.loc[start:end].dropna()
    weekly = np.log(both.resample("W-FRI").last().dropna()).diff().dropna()
    if len(weekly) < min_weeks:
        return float("nan")
    return float(np.cov(weekly["s"], weekly["m"])[0, 1] / weekly["m"].var())


def beta_group(beta: float, threshold: float) -> str | None:
    if not np.isfinite(beta):
        return None
    return "low" if beta < threshold else "high"


def sample_universe(candidates: pd.DataFrame, cfg: BHDataConfig) -> pd.DataFrame:
    """Seeded draw of train and unseen stocks within each beta group.

    ``candidates`` needs columns ``id`` and ``group``. Stocks are shuffled with
    ``sample_seed``; the first ``train_per_group`` become "train", the next
    ``unseen_per_group`` "unseen". A group with fewer stocks gives what it has.
    """
    rng = np.random.default_rng(cfg.sample_seed)
    parts = []
    for group in ("low", "high"):
        pool = candidates[candidates["group"] == group].sort_values("id").reset_index(drop=True)
        order = rng.permutation(len(pool))
        n_train, n_unseen = cfg.train_per_group, cfg.unseen_per_group
        picked = pool.iloc[order[: n_train + n_unseen]].copy()
        picked["role"] = ["train"] * min(n_train, len(picked)) + ["unseen"] * max(0, len(picked) - n_train)
        parts.append(picked)
    return pd.concat(parts, ignore_index=True)


def read_universe(data_dir: str) -> pd.DataFrame:
    return pd.read_csv(Path(data_dir) / "universe.csv", dtype={"id": str})


def _read_series(path: Path) -> pd.Series:
    return pd.read_csv(path, index_col="Date", parse_dates=True)["Close"].astype(float)


@lru_cache(maxsize=512)
def stock_features(data_dir: str, stock_id: str) -> pd.DataFrame:
    """Features of one prepared stock (cached per process)."""
    root = Path(data_dir)
    px = pd.read_csv(root / "prices" / f"{stock_id}.csv", index_col="Date", parse_dates=True)
    spy, vix = _read_series(root / "market" / "SPY.csv"), _read_series(root / "market" / "VIX.csv")
    cfg = BHConfig()
    return build_features(px.sort_index(), spy, vix, cfg.ma_short, cfg.ma_long)


def _with_decision_day(df: pd.DataFrame, year: int) -> pd.DataFrame | None:
    """Trading days of ``year`` after the last day before it; None if the stock is not there."""
    inside, before = df.loc[df.index.year == year], df.loc[df.index.year < year]
    if inside.empty or before.empty:
        return None
    return pd.concat([before.iloc[[-1]], inside])


def fold_windows(features: pd.DataFrame, test_year: int, first_train_year: int) -> dict:
    """``train`` (first_train_year..T-2), ``val`` (T-1) and ``test`` (T); a window is None if absent.

    Validation and test windows start on the last trading day before their
    year (the first decision day). A delisted stock's window ends on its
    delisting day.
    """
    y = features.index.year
    train = features.loc[(y >= first_train_year) & (y <= test_year - 2)]
    return {"train": train if len(train) >= MIN_TRAIN_ROWS else None,
            "val": _with_decision_day(features, test_year - 1),
            "test": _with_decision_day(features, test_year)}


def group_members(universe: pd.DataFrame, group: str) -> tuple[list[str], list[str]]:
    """(train ids, unseen ids) of one beta group."""
    g = universe[universe["group"] == group]
    return list(g.loc[g["role"] == "train", "id"]), list(g.loc[g["role"] == "unseen", "id"])
