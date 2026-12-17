# Data

All daily prices the experiments use are **committed**, so every teammate runs on exactly the same numbers and nothing needs downloading.

```
data/
├── README.md
├── raw/                       # the presented experiment (and the first version)
│   ├── AAPL.csv  JPM.csv  XOM.csv
│   └── SHA256SUMS
├── universe/                  # the 30 sampled S&P 500 stocks
│   ├── <symbol>.csv  (30 files)
│   ├── SHA256SUMS
│   ├── universe.csv           # every 2015 member: sector, draw order, selected / rejected / not drawn, role, reason
│   └── sources/
│       ├── wikipedia_revision.json   # "List of S&P 500 companies", revision 640147366 (2014-12-29)
│       └── fja05680_members.txt      # second historical member list, used as a cross-check
└── market/                    # market context for the feature ablation
    ├── SPY.csv  VIX.csv
    └── SHA256SUMS
```

Every price file has the columns `Date, Open, High, Low, Close, Volume`.

| Item | Decision |
|---|---|
| Source | Yahoo Finance via `yfinance` 1.8.0 |
| Price adjustment | Split- and dividend-adjusted (`auto_adjust=True`), opens and closes alike |
| Date range | 2014-10-01 to 2025-12-31 (October to December 2014 only warms up the 20-day features) |
| Downloaded | `raw/` on 2026-11-26; `universe/` and `market/` on 2026-12-14 |
| VIX | The CBOE index `^VIX`, saved as `VIX.csv`; its volume column is zero |

**Why commit the files?** Yahoo Finance re-adjusts all past prices whenever a stock pays a new dividend, so downloading the same dates later gives slightly different numbers and therefore different results.

**Checks.** `src/data.py` refuses a file whose checksum does not match its folder's `SHA256SUMS`, and refuses to re-download a committed stock whose file is missing. Rows are sorted by date; files with missing or non-positive prices, duplicate dates, gaps longer than a week, or dates that do not cover the experiment are rejected.

## The stock universe (`universe/`)

`experiments/sample_universe.py` built this folder once; the procedure and its limitations are in [`docs/extension.md`](../docs/extension.md), Section 1. In short: S&P 500 members on 2015-01-01 with their GICS sectors of that time, a random order within each sector (seed 42), and the first 3 stocks per sector with complete prices, 2 for training and 1 unseen.

`universe.csv` columns:

| Column | Meaning |
|---|---|
| `wiki_revid` | The Wikipedia revision the member list comes from |
| `ticker` | Ticker in 2015 |
| `name`, `sector` | Company name and GICS sector as listed in 2015 |
| `draw` | Position in the seeded random order within the sector (empty if never reached) |
| `symbol` | Symbol the prices are stored under; differs after a rename (HCN is now WELL, CTL is now LUMN) |
| `status` | `selected`, `rejected` or `not_drawn` |
| `role` | `train` or `unseen` (selected stocks only) |
| `reason` | Why a candidate was rejected |

Known data issues, documented in `docs/extension.md`:

- 18 drawn candidates had no Yahoo data (most were acquired or delisted): survivorship bias.
- Danaher (DHR) shows a +61% day on 2016-07-05 that did not happen (Yahoo's adjustment for the Fortive spin-off). DHR is an unseen stock, and its 2016 prices are not used anywhere.

## CRSP data from WRDS (`crsp/`, never committed)

For the 2008-2025 extension, `experiments/fetch_wrds.py` downloads CRSP daily data for every stock that was in the S&P 500 on 2008-01-02, **including stocks that were later delisted** (CRSP keeps their prices and delisting returns, so the sample is free of survivorship bias), plus SPY and CBOE's public VIX history. Each team member who uses it runs it on their own computer with their own WRDS account:

```bash
pip install wrds
python experiments/fetch_wrds.py --user YOUR_WRDS_USERNAME   # asks for your password and a Duo approval
```

It writes `members.csv.gz`, `names.csv.gz`, `daily.csv.gz`, `spy.csv.gz`, `vix.csv` and `manifest.json` to `data/crsp/`, which `.gitignore` excludes.

WRDS terms apply to these files: do not commit or post them (this repository is public), share them only with people who have their own WRDS account, and do not upload them to AI tools such as ChatGPT or Claude ([WRDS policy](https://wrds-www.wharton.upenn.edu/pages/about/ai-policy-on-chatgpt-and-other-generative-ai-tools/)). The same goes for outputs that reproduce prices, such as daily portfolio paths of buy-and-hold; only aggregated results leave the computer.

## Changing the data

Do not edit the CSV files by hand. To add a stock to `raw/`, let `src/data.py` download it (it fetches a ticker that is not committed yet on first use), commit the file and refresh the checksums:

```bash
cd data/raw && shasum -a 256 *.csv > SHA256SUMS
```

Re-drawing the universe (`python experiments/sample_universe.py`) overwrites `universe/` with freshly downloaded prices, which Yahoo's re-adjustments would change; only do this on purpose.
