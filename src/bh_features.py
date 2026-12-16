"""State features for the beat-buy-and-hold study (names in ``bh_config.FEATURES``).

Every value on day t uses prices up to and including day t's close, so the
agent never sees the day it trades into. Rows without a full history (the
longest window is 64 days) are dropped. Scaling to zero mean and unit
variance happens later, on training rows only (``BHStandardizer``).

Return-based features are divided by the stock's own 60-day volatility, so a
2% day means more for a utility than for a chip maker and one shared model
can read both groups' stocks on the same scale.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .bh_config import FEATURES
from .deep_rl import Standardizer

LOWFREQ_WINDOW = 64   # days in the Fourier window
LOWFREQ_MAX_K = 4     # frequencies 1..4 cycles per 64 days = periods of 16 days or longer


def lowfreq_share(returns: pd.Series) -> pd.Series:
    """Share of the last 64 days' return variance in slow cycles (periods >= 16 days)."""
    r = returns.to_numpy(np.float64)
    out = np.full(len(r), np.nan)
    if len(r) >= LOWFREQ_WINDOW:
        windows = np.lib.stride_tricks.sliding_window_view(r, LOWFREQ_WINDOW)
        ok = np.isfinite(windows).all(axis=1)
        power = np.abs(np.fft.rfft(np.nan_to_num(windows), axis=1))[:, 1:] ** 2
        total = power.sum(axis=1)
        share = np.where(total > 0, power[:, :LOWFREQ_MAX_K].sum(axis=1) / np.where(total > 0, total, 1), 0.0)
        out[LOWFREQ_WINDOW - 1:] = np.where(ok, share, np.nan)
    return pd.Series(out, index=returns.index)


def _stock_features(px: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    close = px["Close"].astype(float)
    logc = np.log(close)
    r = logc.diff()
    vol60 = r.rolling(60).std()
    out = pd.DataFrame(index=px.index)
    for k in range(10):
        out[f"r_lag{k}"] = r.shift(k) / vol60
    for h in (5, 20, 60):
        out[f"mom{h}"] = (logc - logc.shift(h)) / (vol60 * np.sqrt(h))
    out["speed"] = r.rolling(10).mean() / vol60
    out["accel"] = out["speed"] - out["speed"].shift(10)
    vol20 = r.rolling(20).std()
    out["vol20"] = vol20 * np.sqrt(252)
    out["vol_ratio"] = vol20 / vol60
    out["autocorr60"] = r.rolling(60).corr(r.shift(1))
    out["drawdown60"] = close / close.rolling(60).max() - 1.0
    volume = px["Volume"].astype(float).clip(lower=0)
    out["rel_volume"] = np.log((volume + 1.0) / (volume.rolling(20).mean() + 1.0))
    out["ma_gap"] = close.rolling(5).mean() / close.rolling(20).mean() - 1.0
    out["lowfreq_share"] = lowfreq_share(r)
    return out, r


def build_features(px: pd.DataFrame, spy: pd.Series, vix: pd.Series, ma_short: int = 5,
                   ma_long: int = 20) -> pd.DataFrame:
    """Open, Close, ``ma_signal``, ``delisted`` and every feature in ``FEATURES`` for one stock.

    ``px`` has adjusted Open, High, Low, Close, Volume (and optionally a
    ``delisted`` flag on the last day); ``spy`` and ``vix`` are daily closes.
    """
    px = px[~px.index.duplicated(keep="last")]
    spy, vix = (x[~x.index.duplicated(keep="last")] for x in (spy, vix))
    out, r = _stock_features(px)
    spy_c = spy.astype(float).reindex(px.index).ffill()
    spy_r = np.log(spy_c).diff()
    out["spy_ret5"] = np.log(spy_c / spy_c.shift(5))
    out["spy_ret20"] = np.log(spy_c / spy_c.shift(20))
    out["corr60"] = r.rolling(60).corr(spy_r)
    out["beta60"] = r.rolling(60).cov(spy_r) / spy_r.rolling(60).var()
    vix_log = np.log(vix.astype(float).reindex(px.index).ffill())
    out["vix_log"] = vix_log
    out["vix_chg20"] = vix_log - vix_log.shift(20)
    close = px["Close"].astype(float)
    gap = close.rolling(ma_short).mean() - close.rolling(ma_long).mean()
    out.insert(0, "Close", close)
    out.insert(0, "Open", px["Open"].astype(float))
    out["ma_signal"] = np.sign(gap).fillna(0).astype(int)
    delisted = px["delisted"] if "delisted" in px else pd.Series(False, index=px.index)
    out["delisted"] = delisted.astype(bool)
    out = out.replace([np.inf, -np.inf], np.nan)
    return out.dropna(subset=list(FEATURES))


class BHStandardizer(Standardizer):
    """Z-scores the features on training rows; passes the share and target through."""

    @property
    def obs_dim(self) -> int:
        return len(self.feature_names) + 2
