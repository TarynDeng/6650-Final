"""Download CRSP daily data for the 2008 S&P 500 cohort from WRDS.

Run this ONCE, on your own computer, with your own WRDS account::

    pip install wrds
    python experiments/fetch_wrds.py --user YOUR_WRDS_USERNAME

WRDS asks for your password and a Duo approval; this script never sees or stores
them. It writes to ``data/crsp/`` (git-ignored):

    members.csv.gz   every S&P 500 membership spell of the stocks that were members on --as-of
    names.csv.gz     ticker, company name and SIC history of those stocks and of SPY
    daily.csv.gz     daily prices, volume and returns from --start to --end; delisting
                     returns are included, and stocks that were later delisted are kept
    spy.csv.gz       the same for SPY, the market benchmark (beta and market features)
    vix.csv          VIX daily history from CBOE's public file (not WRDS data)
    manifest.json    tables used, row counts and download time

WRDS terms: do not commit these files (the repository is public), share them only
with teammates who have their own WRDS account, and do not upload them to AI tools
such as ChatGPT or Claude. Only aggregated results may leave your machine.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "crsp"
VIX_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"
SPY_PERMNO = 84398  # SPDR S&P 500 ETF in CRSP; checked against the name table at run time
STOCK_LIBS = ("crsp", "crsp_a_stock")
INDEX_LIBS = ("crsp_a_indexes", "crsp")
DAILY_COLS = {  # CRSP CIZ (version 2) column -> saved column
    "permno": "permno", "dlycaldt": "date", "dlyprc": "prc", "dlyopen": "open",
    "dlyhigh": "high", "dlylow": "low", "dlyclose": "close", "dlyvol": "vol",
    "dlyret": "ret", "dlyretx": "retx", "dlydelflg": "delflg", "dlyprcflg": "prcflg",
}
REQUIRED_DAILY = ("permno", "dlycaldt", "dlyprc", "dlyret")
BATCH = 100  # stocks per daily-price query


def iso_date(text: str) -> str:
    """A validated YYYY-MM-DD date (dates are written into the SQL text)."""
    return pd.Timestamp(text).strftime("%Y-%m-%d")


def int_list(values) -> str:
    """Comma-joined integers for an SQL IN list; casting keeps anything else out."""
    return ", ".join(str(int(v)) for v in values)


def find_table(db, libraries, names) -> tuple[str, str]:
    """The first (library, table) that exists, trying the CIZ name before the legacy one."""
    visible = {}
    for lib in libraries:
        try:
            visible[lib] = set(db.list_tables(library=lib))
        except Exception:  # library not subscribed or not visible
            visible[lib] = set()
    for name in names:
        for lib in libraries:
            if name in visible[lib]:
                return lib, name
    raise SystemExit(f"None of {list(names)} found in {list(libraries)}. Does your WRDS account "
                     "include CRSP? Check db.list_libraries() or ask your library's WRDS contact.")


def fetch_members(db, as_of: str) -> tuple[pd.DataFrame, str]:
    """All membership spells of the stocks that were S&P 500 members on ``as_of``."""
    lib, table = find_table(db, INDEX_LIBS, ("dsp500list_v2", "dsp500list"))
    start, end = ("mbrstartdt", "mbrenddt") if table.endswith("_v2") else ("start", "ending")
    base = f"select permno, {start} as mbrstartdt, {end} as mbrenddt from {lib}.{table}"
    on_date = db.raw_sql(f"{base} where {start} <= '{as_of}' and {end} >= '{as_of}'")
    if on_date.empty:
        raise SystemExit(f"No S&P 500 members found on {as_of}; use a trading day.")
    spells = db.raw_sql(f"{base} where permno in ({int_list(on_date['permno'].unique())})",
                        date_cols=["mbrstartdt", "mbrenddt"])
    spells["permno"] = spells["permno"].astype(int)
    return spells.sort_values(["permno", "mbrstartdt"]).reset_index(drop=True), f"{lib}.{table}"


def names_table(db) -> str:
    lib, table = find_table(db, STOCK_LIBS, ("stocknames_v2", "stocknames"))
    return f"{lib}.{table}"


def _rollback(db) -> None:
    """Clear a failed query so the connection can be used again."""
    conn = getattr(db, "connection", None)
    if conn is not None and hasattr(conn, "rollback"):
        conn.rollback()


def spy_permno(db) -> int:
    """SPY's PERMNO, looked up by ticker; 84398 unless the name table says otherwise."""
    try:
        rows = db.raw_sql(f"select distinct permno from {names_table(db)} where ticker = 'SPY'")
    except Exception as err:  # e.g. the name table uses another column name
        _rollback(db)
        print(f"Warning: SPY lookup failed ({err}); using PERMNO {SPY_PERMNO}.")
        return SPY_PERMNO
    ids = sorted({int(p) for p in rows["permno"]}) if not rows.empty else []
    if not ids or SPY_PERMNO in ids:
        return SPY_PERMNO
    print(f"Warning: ticker SPY maps to {ids}, not {SPY_PERMNO}; using {ids[0]}. Check names.csv.gz.")
    return ids[0]


def fetch_names(db, permnos) -> tuple[pd.DataFrame, str]:
    table = names_table(db)
    names = db.raw_sql(f"select * from {table} where permno in ({int_list(permnos)})")
    return names, table


def daily_columns(db, table: str) -> list[str]:
    """The CIZ daily columns this account can see; stops if a required one is missing."""
    cols = {c.lower() for c in db.raw_sql(f"select * from {table} limit 0").columns}
    missing = [c for c in REQUIRED_DAILY if c not in cols]
    if missing:
        raise SystemExit(f"{table} has no column(s) {missing}; the CRSP CIZ format is required.")
    return [c for c in DAILY_COLS if c in cols]


def fetch_daily(db, permnos, start: str, end: str) -> tuple[pd.DataFrame, str]:
    """Daily rows of ``permnos`` between ``start`` and ``end``, in batches of stocks."""
    lib, name = find_table(db, STOCK_LIBS, ("dsf_v2",))
    table = f"{lib}.{name}"
    cols = daily_columns(db, table)
    ids = sorted({int(p) for p in permnos})
    parts = []
    for i in range(0, len(ids), BATCH):
        sql = (f"select {', '.join(cols)} from {table} where permno in ({int_list(ids[i:i + BATCH])}) "
               f"and dlycaldt between '{start}' and '{end}'")
        parts.append(db.raw_sql(sql, date_cols=["dlycaldt"]))
        print(f"  {table}: {min(i + BATCH, len(ids))}/{len(ids)} stocks", flush=True)
    daily = pd.concat(parts, ignore_index=True).rename(columns=DAILY_COLS)
    daily["permno"] = daily["permno"].astype(int)
    return daily.sort_values(["permno", "date"]).reset_index(drop=True), table


def fetch_vix(path: Path) -> str:
    """CBOE's public VIX history; a failure only warns (the file can be fetched by hand)."""
    request = urllib.request.Request(VIX_URL, headers={"User-Agent": "course-project-research/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            path.write_bytes(response.read())
    except OSError as err:
        print(f"Warning: VIX download failed ({err}). Save {VIX_URL} as {path} by hand.")
        return "missing"
    return VIX_URL


def summary(members, daily, spy) -> dict:
    """Counts for the manifest and the console."""
    last = daily.groupby("permno")["date"].max()
    flagged = int(daily.loc[daily["delflg"] == "Y", "permno"].nunique()) if "delflg" in daily else None
    return {
        "members_on_as_of": int(members["permno"].nunique()),
        "stocks_with_prices": int(daily["permno"].nunique()),
        "stocks_ending_before_spy": int((last < spy["date"].max()).sum()),
        "stocks_with_delisting_flag": flagged,
        "daily_rows": len(daily),
        "spy_rows": len(spy),
        "first_date": str(daily["date"].min().date()),
        "last_date": str(daily["date"].max().date()),
    }


def save(out: Path, frames: dict[str, pd.DataFrame]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in frames.items():
        frame.to_csv(out / f"{name}.csv.gz", index=False, date_format="%Y-%m-%d")


def download(db, as_of: str, start: str, end: str, out: Path) -> dict:
    """Run every query, save the files and return the manifest."""
    as_of, start, end = iso_date(as_of), iso_date(start), iso_date(end)
    print(f"S&P 500 members on {as_of} ...")
    members, t_members = fetch_members(db, as_of)
    permnos = sorted(members["permno"].unique())
    spy_id = spy_permno(db)
    names, t_names = fetch_names(db, [*permnos, spy_id])
    print(f"Daily prices {start} to {end} for {len(permnos)} stocks ...")
    daily, t_daily = fetch_daily(db, permnos, start, end)
    spy, _ = fetch_daily(db, [spy_id], start, end)
    save(out, {"members": members, "names": names, "daily": daily, "spy": spy})
    manifest = {
        "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),  # noqa: UP017 (runs on Python 3.9)
        "as_of": as_of, "start": start, "end": end, "spy_permno": spy_id,
        "tables": {"members": t_members, "names": t_names, "daily": t_daily},
        "vix_source": fetch_vix(out / "vix.csv"),
        "counts": summary(members, daily, spy),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download CRSP data for the 2008 S&P 500 cohort.")
    p.add_argument("--user", required=True, help="your WRDS username")
    p.add_argument("--as-of", default="2008-01-02", help="cohort: S&P 500 members on this trading day")
    p.add_argument("--start", default="2004-10-01", help="first price date (2005-2007 estimates beta)")
    p.add_argument("--end", default="2025-12-31", help="last price date")
    p.add_argument("--out", type=Path, default=OUT_DIR, help="output folder (keep it git-ignored)")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    import wrds  # only needed here, so the tests run without the package

    db = wrds.Connection(wrds_username=args.user)
    try:
        manifest = download(db, args.as_of, args.start, args.end, args.out)
    finally:
        db.close()
    print(json.dumps(manifest["counts"], indent=2))
    print(f"\nSaved to {args.out}. Do not commit, share outside the team, or upload these files "
          "to AI tools (WRDS terms). Only aggregated results may leave this computer.")


if __name__ == "__main__":
    main()
