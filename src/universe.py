"""Stock universe for the extension: stratified random sample of S&P 500 members.

Procedure (fixed before any strategy was run on these stocks; see
``docs/extension.md``):

1. Members and GICS sectors as of ``UniverseConfig.as_of``: the table of the
   Wikipedia page "List of S&P 500 companies" in its last revision before
   that date (saved in ``data/universe/sources/``). The member list is
   cross-checked against the fja05680/sp500 history.
2. Within each sector (alphabetical), the members are sorted by ticker and
   shuffled with one ``numpy.random.default_rng(sample_seed)`` stream.
3. Each sector's shuffled list is walked in order. A candidate is accepted if
   complete daily prices for the whole download range exist under its 2015
   ticker or its later ticker after a rename (``TICKER_MAP``). Rejected
   candidates are kept in ``universe.csv`` with the reason.
4. The first ``per_sector`` accepted stocks are selected; the first
   ``train_per_sector`` of them are training stocks, the rest unseen stocks.
   Because the order is random, this is a random train/unseen assignment.

Known bias: stocks that left the market before 2026 (acquired, merged,
bankrupt) have no Yahoo Finance prices, so they cannot be selected. The
sample is conditioned on survival to 2025 (survivorship bias).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .data import REPO_ROOT

UNIVERSE_DIR = REPO_ROOT / "data" / "universe"
UNIVERSE_FILE = UNIVERSE_DIR / "universe.csv"
SOURCES_DIR = UNIVERSE_DIR / "sources"

# 2015 ticker -> later ticker of the same listed company, for renames only
# (the fja05680 history lists continuing companies under their latest
# ticker). Mergers in which the 2015 company was absorbed are not mapped.
TICKER_MAP = {
    "AA": "HWM", "ACE": "CB", "CBG": "CBRE", "COG": "CTRA", "COH": "TPR", "CTL": "LUMN",
    "DLPH": "APTV", "DPS": "KDP",
    "GCI": "TGNA", "HCN": "WELL", "LUK": "JEF", "MHFI": "SPGI", "NU": "ES", "PCLN": "BKNG",
    "UA": "UAA", "WAG": "WBA", "WYN": "TNL", "ZMH": "ZBH",
}


def yahoo_symbols(ticker: str) -> list[str]:
    """Yahoo Finance symbols to try for a 2015 ticker (class shares use a dash)."""
    symbols = [ticker.replace(".", "-")]
    if ticker in TICKER_MAP:
        symbols.append(TICKER_MAP[ticker])
    return symbols


def parse_wiki_table(wikitext: str) -> pd.DataFrame:
    """Ticker, name and GICS sector from the members table of the wikitext."""
    start = wikitext.find("{|")
    table = wikitext[start:wikitext.find("|}", start)]
    rows = []
    for raw in table.split("\n|-")[2:]:
        cells = [c.strip() for c in raw.strip().lstrip("|").split("||")]
        m = re.search(r"\{\{\w+Symbol\|([^}|]+)", cells[0]) or re.search(r"([A-Z][A-Z.]*)", cells[0])
        name = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", cells[1])
        rows.append({"ticker": m.group(1).strip(), "name": name.strip(), "sector": cells[3].strip()})
    return pd.DataFrame(rows).drop_duplicates("ticker")


def members_on(fja: pd.DataFrame, as_of: str) -> list[str]:
    """fja05680 members on the last listed date before ``as_of`` (end-date suffixes dropped)."""
    dates = pd.to_datetime(fja["date"])
    row = fja.loc[dates <= pd.Timestamp(as_of)].iloc[-1]
    return [re.sub(r"-\d{6}$", "", t) for t in row["tickers"].split(",")]


def shuffled_by_sector(members: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Members with a ``draw`` column: their random position within the sector."""
    rng = np.random.default_rng(seed)
    parts = []
    for sector in sorted(members["sector"].unique()):
        group = members[members["sector"] == sector].sort_values("ticker").reset_index(drop=True)
        group = group.iloc[rng.permutation(len(group))].reset_index(drop=True)
        group["draw"] = np.arange(len(group))
        parts.append(group)
    return pd.concat(parts, ignore_index=True)


def select(shuffled: pd.DataFrame, check, per_sector: int, train_per_sector: int) -> pd.DataFrame:
    """Walk each sector's draw order; mark selected stocks and their role.

    ``check(ticker_2015)`` returns ``(symbol, reason)``: the Yahoo symbol with
    complete prices, or ``None`` and why the candidate was rejected. It is
    only called for candidates that are reached in the draw order.
    """
    out = shuffled.copy()
    out["symbol"], out["status"], out["role"], out["reason"] = "", "not_drawn", "", ""
    for sector in out["sector"].unique():
        accepted = 0
        for i in out.index[out["sector"] == sector]:
            if accepted == per_sector:
                break
            symbol, reason = check(out.at[i, "ticker"])
            if symbol is None:
                out.loc[i, ["status", "reason"]] = ["rejected", reason]
                continue
            role = "train" if accepted < train_per_sector else "unseen"
            out.loc[i, ["symbol", "status", "role"]] = [symbol, "selected", role]
            accepted += 1
    return out


def load_universe(path: Path = UNIVERSE_FILE) -> pd.DataFrame:
    """The sampled universe; ``ticker`` is the Yahoo symbol of the price file."""
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found: run experiments/sample_universe.py first")
    df = pd.read_csv(path, keep_default_na=False)
    return df.rename(columns={"ticker": "ticker_2015", "symbol": "ticker"})
