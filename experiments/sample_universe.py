"""Sample the extension's stock universe and download its prices (run once).

Usage::

    python experiments/sample_universe.py

Writes ``data/universe/universe.csv`` (every 2015 member with its sector,
draw position, status, role and rejection reason), one price file per
selected stock, ``data/universe/SHA256SUMS``, and the raw sources under
``data/universe/sources/``. The procedure is described in ``src/universe.py``
and ``docs/extension.md``. Re-running reuses the saved sources and prices.
"""

from __future__ import annotations

import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import file_sha256, load_price_data  # noqa: E402
from src.ext_config import ExtensionConfig  # noqa: E402
from src.universe import (  # noqa: E402
    SOURCES_DIR,
    UNIVERSE_DIR,
    UNIVERSE_FILE,
    members_on,
    parse_wiki_table,
    select,
    shuffled_by_sector,
    yahoo_symbols,
)

WIKI_API = "https://en.wikipedia.org/w/api.php"
FJA_CSV = ("https://raw.githubusercontent.com/fja05680/sp500/master/"
           "S%26P%20500%20Historical%20Components%20%26%20Changes.csv")
AGENT = {"User-Agent": "course-project-research/1.0"}


def _get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=60) as r:
        return r.read()


def wiki_revision(as_of: str) -> dict:
    """Last revision of the S&P 500 list before ``as_of`` (cached in sources/)."""
    path = SOURCES_DIR / "wikipedia_revision.json"
    if not path.exists():
        q = {"action": "query", "prop": "revisions", "titles": "List_of_S&P_500_companies",
             "rvlimit": 1, "rvstart": f"{as_of}T00:00:00Z", "rvdir": "older",
             "rvprop": "content|ids|timestamp", "rvslots": "main", "format": "json"}
        page = next(iter(json.loads(_get(f"{WIKI_API}?{urllib.parse.urlencode(q)}"))["query"]
                         ["pages"].values()))
        rev = page["revisions"][0]
        path.write_text(json.dumps({"revid": rev["revid"], "timestamp": rev["timestamp"],
                                    "wikitext": rev["slots"]["main"]["*"]}))
    return json.loads(path.read_text())


def fja_members(as_of: str) -> list[str]:
    path = SOURCES_DIR / "fja05680_members.txt"
    if not path.exists():
        fja = pd.read_csv(pd.io.common.BytesIO(_get(FJA_CSV)))
        path.write_text("\n".join(members_on(fja, as_of)))
    return path.read_text().split()


def make_checker(cfg: ExtensionConfig):
    wf = cfg.walkforward

    def check(ticker: str):
        reasons = []
        for symbol in yahoo_symbols(ticker):
            path = UNIVERSE_DIR / f"{symbol}.csv"
            try:
                load_price_data(symbol, wf.download_start, wf.download_end, cache_dir=UNIVERSE_DIR,
                                verify_checksum=False)
                return symbol, ""
            except Exception as e:  # noqa: BLE001 - any failure rejects the candidate
                path.unlink(missing_ok=True)
                reasons.append(f"{symbol}: {str(e).splitlines()[0][:120]}")
        return None, "; ".join(reasons)

    return check


def main() -> None:
    cfg = ExtensionConfig()
    u = cfg.universe
    SOURCES_DIR.mkdir(parents=True, exist_ok=True)
    rev = wiki_revision(u.as_of)
    members = parse_wiki_table(rev["wikitext"])
    fja = set(fja_members(u.as_of))
    print(f"Wikipedia revision {rev['revid']} ({rev['timestamp']}): {len(members)} members; "
          f"fja05680: {len(fja)}; in Wikipedia only: {sorted(set(members['ticker']) - fja)}")
    drawn = select(shuffled_by_sector(members, u.sample_seed), make_checker(cfg), u.per_sector,
                   u.train_per_sector)
    drawn.insert(0, "wiki_revid", rev["revid"])
    drawn.to_csv(UNIVERSE_FILE, index=False)
    chosen = drawn[drawn["status"] == "selected"]
    sums = [f"{file_sha256(UNIVERSE_DIR / f'{s}.csv')}  {s}.csv" for s in sorted(chosen["symbol"])]
    (UNIVERSE_DIR / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print(chosen[["sector", "ticker", "symbol", "role", "draw"]].to_string(index=False))
    print(f"\nrejected: {int((drawn['status'] == 'rejected').sum())}")


if __name__ == "__main__":
    main()
