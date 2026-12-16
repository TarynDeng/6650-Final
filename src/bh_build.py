"""Build a prepared dataset for the beat-buy-and-hold study (layout in ``src/bh_data.py``).

Three sources, one output format:

* ``crsp``: files from ``experiments/fetch_wrds.py`` (``data/crsp``). Keeps
  stocks that were later delisted, with their delisting return, so the sample
  has no survivorship bias. Licensed: the output must stay off GitHub and away
  from AI tools.
* ``yahoo``: S&P 500 members on the cohort date from the public
  fja05680/sp500 list, prices from Yahoo Finance. Stocks that no longer trade
  are missing (survivorship bias); used when CRSP is not available.
* ``repo``: the repository's committed 2014-2025 Yahoo files, for smoke tests.

Adjusted prices: ``Close`` is a total-return index (dividends and splits
included); ``Open`` gets the same day's adjustment factor. A delisting return
below -99% is set to -99% so the log price stays finite.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .bh_config import BHDataConfig
from .bh_data import beta_group, sample_universe, weekly_beta

DATE_START_COLS = ("namedt", "secinfostartdt", "securitybegdt", "nameeffdt")
DATE_END_COLS = ("nameenddt", "secinfoenddt", "securityenddt")
PRICE_COLS = ["Open", "High", "Low", "Close", "Volume", "delisted"]


def crsp_prices(d: pd.DataFrame, last_market_day: pd.Timestamp) -> pd.DataFrame:
    """Adjusted daily bars of one PERMNO from CRSP CIZ rows (``fetch_wrds`` column names)."""
    d = d.sort_values("date").set_index("date")
    prc = d["prc"].abs().replace(0, np.nan).ffill().bfill()
    ret = d["ret"].astype(float).clip(lower=-0.99).fillna(0.0)
    close = (1.0 + ret).cumprod() * prc.iloc[0]
    factor = close / prc
    out = pd.DataFrame(index=pd.DatetimeIndex(d.index, name="Date"))
    out["Open"] = (d["open"].abs() * factor) if "open" in d else np.nan
    out["Open"] = out["Open"].where(out["Open"] > 0).fillna(close.shift(1)).fillna(close)
    out["High"] = (d["high"].abs() * factor) if "high" in d else close
    out["Low"] = (d["low"].abs() * factor) if "low" in d else close
    out["Close"] = close
    out["Volume"] = d["vol"].fillna(0.0) if "vol" in d else 0.0
    flagged = bool((d.get("delflg", pd.Series(dtype=str)) == "Y").any())
    ended_early = out.index[-1] < last_market_day - pd.Timedelta(days=7)
    out["delisted"] = False
    out.iloc[-1, out.columns.get_loc("delisted")] = flagged or ended_early
    return out


def ticker_on(names: pd.DataFrame, as_of: str) -> dict:
    """PERMNO -> ticker valid on ``as_of`` (else its last known ticker)."""
    names = names.copy()
    names["permno"] = names["permno"].astype(int)
    start = next((c for c in DATE_START_COLS if c in names), None)
    end = next((c for c in DATE_END_COLS if c in names), None)
    if start and end:
        day = pd.Timestamp(as_of)
        s, e = pd.to_datetime(names[start]), pd.to_datetime(names[end]).fillna(pd.Timestamp.max)
        on_day = names[(s <= day) & (e >= day)]
        names = pd.concat([on_day, names[~names["permno"].isin(on_day["permno"])]])
    return names.dropna(subset=["ticker"]).groupby("permno")["ticker"].first().to_dict()


def crsp_file(root: Path, name: str) -> Path:
    """``name.csv`` if it was unzipped, else ``name.csv.gz`` as ``fetch_wrds`` writes it."""
    for candidate in (root / f"{name}.csv", root / f"{name}.csv.gz"):
        if candidate.exists():
            return candidate
    raise SystemExit(f"missing {name}.csv.gz (or {name}.csv) in {root}")


def yahoo_vix(start: str = "2004-10-01", end: str = "2026-01-01") -> pd.Series:
    """VIX closes from Yahoo, when CBOE's file did not download."""
    import yfinance as yf

    return yf.download("^VIX", start=start, end=end, auto_adjust=True, progress=False)["Close"].squeeze()


def from_crsp(crsp_dir: str, cfg: BHDataConfig) -> tuple[dict, pd.Series, pd.Series, dict]:
    """(prices by id, SPY close, VIX close, tickers by id) from ``fetch_wrds`` output."""
    root = Path(crsp_dir)
    daily = pd.read_csv(crsp_file(root, "daily"), parse_dates=["date"])
    spy_rows = pd.read_csv(crsp_file(root, "spy"), parse_dates=["date"])
    spy = crsp_prices(spy_rows, spy_rows["date"].max())["Close"]
    prices = {str(p): crsp_prices(g, spy.index[-1]) for p, g in daily.groupby("permno")}
    tickers = {str(k): v for k, v in ticker_on(pd.read_csv(crsp_file(root, "names")), cfg.as_of).items()}
    vix = read_vix(root / "vix.csv") if (root / "vix.csv").exists() else yahoo_vix()
    return prices, spy, vix, tickers


def read_vix(path: Path) -> pd.Series:
    """VIX closes from CBOE's public file (or any CSV with a date and a close column)."""
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    date_col = cols.get("date") or df.columns[0]
    close_col = cols.get("close") or df.columns[-1]
    s = pd.Series(df[close_col].astype(float).to_numpy(), index=pd.to_datetime(df[date_col]), name="Close")
    return s.sort_index()


def from_repo(repo_root: str) -> tuple[dict, pd.Series, pd.Series, dict]:
    """The repository's committed Yahoo files (2014-2025), for smoke tests."""
    root = Path(repo_root) / "data"
    files = sorted((root / "universe").glob("*.csv"))
    files += [root / "raw" / f"{t}.csv" for t in ("AAPL", "JPM", "XOM")]
    prices = {}
    for f in files:
        if f.name == "universe.csv" or not f.exists():
            continue
        px = pd.read_csv(f, index_col="Date", parse_dates=True)
        prices[f.stem] = px.assign(delisted=False)
    market = root / "market"
    spy = pd.read_csv(market / "SPY.csv", index_col="Date", parse_dates=True)["Close"]
    vix = pd.read_csv(market / "VIX.csv", index_col="Date", parse_dates=True)["Close"]
    return prices, spy, vix, {k: k for k in prices}


def candidate_table(prices: dict, spy: pd.Series, tickers: dict, cfg: BHDataConfig) -> pd.DataFrame:
    rows = []
    for sid, px in prices.items():
        beta = weekly_beta(px["Close"], spy, cfg.beta_start, cfg.beta_end, cfg.beta_min_weeks)
        rows.append({"id": sid, "ticker": tickers.get(sid, sid), "beta": beta,
                     "group": beta_group(beta, cfg.beta_threshold), "first_date": px.index[0].date(),
                     "last_date": px.index[-1].date(), "delisted": bool(px["delisted"].iloc[-1])})
    table = pd.DataFrame(rows)
    return table[table["group"].notna()].reset_index(drop=True)


def write_dataset(out_dir: str, prices: dict, spy: pd.Series, vix: pd.Series, tickers: dict,
                  cfg: BHDataConfig, source: str, overrides: dict | None = None) -> pd.DataFrame:
    """Beta groups, the seeded sample, and the files of the sampled stocks."""
    out = Path(out_dir)
    (out / "prices").mkdir(parents=True, exist_ok=True)
    (out / "market").mkdir(parents=True, exist_ok=True)
    table = candidate_table(prices, spy, tickers, cfg)
    table.to_csv(out / "universe_all.csv", index=False)
    universe = sample_universe(table, cfg)
    universe.to_csv(out / "universe.csv", index=False)
    for sid in universe["id"]:
        prices[sid][PRICE_COLS].to_csv(out / "prices" / f"{sid}.csv")
    spy.rename("Close").to_frame().rename_axis("Date").to_csv(out / "market" / "SPY.csv")
    vix.rename("Close").to_frame().rename_axis("Date").to_csv(out / "market" / "VIX.csv")
    meta = {"source": source, "as_of": cfg.as_of, "beta_window": [cfg.beta_start, cfg.beta_end],
            "beta_threshold": cfg.beta_threshold, "sample_seed": cfg.sample_seed,
            "n_candidates": len(table), "n_low": int((table["group"] == "low").sum()),
            "n_high": int((table["group"] == "high").sum()), **(overrides or {})}
    (out / "dataset.json").write_text(json.dumps(meta, indent=2) + "\n")
    return universe


SP500_HISTORY_URL = ("https://raw.githubusercontent.com/fja05680/sp500/master/"
                     "S%26P%20500%20Historical%20Components%20%26%20Changes%20%28Updated%29.csv")


def members_on(history: pd.DataFrame, as_of: str) -> list[str]:
    """Tickers in the S&P 500 on ``as_of`` from the fja05680 table (date, tickers)."""
    history = history.assign(date=pd.to_datetime(history["date"])).sort_values("date")
    row = history[history["date"] <= pd.Timestamp(as_of)].iloc[-1]
    return sorted({t.strip() for t in row["tickers"].split(",") if t.strip()})


def from_yahoo(cfg: BHDataConfig, start: str = "2004-10-01", end: str = "2026-01-01",
               history_csv: str = SP500_HISTORY_URL) -> tuple[dict, pd.Series, pd.Series, dict]:
    """Yahoo prices of the cohort's tickers that Yahoo still has (survivors only)."""
    import yfinance as yf

    tickers = members_on(pd.read_csv(history_csv), cfg.as_of)
    symbols = {t: t.replace(".", "-") for t in tickers if "-" not in t}
    raw = yf.download(list(symbols.values()), start=start, end=end, auto_adjust=True,
                      group_by="ticker", progress=False, threads=True)
    prices = {}
    for t, sym in symbols.items():
        if sym not in raw.columns.get_level_values(0):
            continue
        px = raw[sym].dropna(subset=["Close"])
        if len(px) > 252 and px.index[0] <= pd.Timestamp(cfg.beta_start) + pd.Timedelta(days=30):
            bars = px[["Open", "High", "Low", "Close", "Volume"]].assign(delisted=False)
            prices[t] = bars.rename_axis("Date")
    market = yf.download(["SPY", "^VIX"], start=start, end=end, auto_adjust=True, group_by="ticker",
                         progress=False)
    print(f"Yahoo had usable prices for {len(prices)} of {len(tickers)} members on {cfg.as_of}.")
    return prices, market["SPY"]["Close"].dropna(), market["^VIX"]["Close"].dropna(), {t: t for t in prices}

