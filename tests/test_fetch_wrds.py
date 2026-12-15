"""experiments/fetch_wrds.py against a fake WRDS connection (no network, no CRSP data)."""

import importlib.util
import json
import re
from pathlib import Path

import pandas as pd
import pytest

SPEC = importlib.util.spec_from_file_location(
    "fetch_wrds", Path(__file__).resolve().parents[1] / "experiments" / "fetch_wrds.py")
fw = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fw)

SPELLS = pd.DataFrame({  # 1 and 2 are members on 2008-01-02; 2 has an earlier spell; 3 joins later
    "permno": [1, 2, 2, 3],
    "mbrstartdt": pd.to_datetime(["1990-01-02", "1995-01-03", "2005-06-01", "2012-01-03"]),
    "mbrenddt": pd.to_datetime(["2025-12-31", "2001-05-01", "2008-09-17", "2025-12-31"]),
})
DATES = pd.bdate_range("2004-10-01", "2025-12-31")


def _daily(permno, last=None):
    d = DATES[: DATES.searchsorted(pd.Timestamp(last), side="right")] if last else DATES
    rows = pd.DataFrame({"permno": permno, "dlycaldt": d, "dlyprc": 10.0, "dlyopen": 10.0,
                         "dlyret": 0.001, "dlydelflg": "N"})
    rows.loc[rows.index[-1], "dlydelflg"] = "Y" if last else "N"
    return rows


class FakeDB:
    """Answers the handful of queries fetch_wrds sends, by matching the SQL text."""

    def __init__(self, tables=None, legacy=False):
        self.tables = tables or {"crsp_a_indexes": ["dsp500list_v2"], "crsp": ["stocknames_v2", "dsf_v2"]}
        self.legacy = legacy
        self.daily = pd.concat([_daily(1), _daily(2, "2008-09-17"), _daily(3), _daily(fw.SPY_PERMNO)])
        self.sql = []

    def list_tables(self, library):
        if library not in self.tables:
            raise ValueError("no such library")
        return self.tables[library]

    def raw_sql(self, sql, date_cols=None):
        self.sql.append(sql)
        ids = [int(x) for x in re.findall(r"\d+", m.group(1))] if (m := re.search(r"in \(([^)]*)\)", sql)) \
            else None
        if "dsp500list" in sql:
            return self._spells(sql, ids)
        if "ticker = 'SPY'" in sql:
            return pd.DataFrame({"permno": [fw.SPY_PERMNO]})
        if "stocknames" in sql:
            return pd.DataFrame({"permno": ids, "ticker": [f"T{i}" for i in ids]})
        if "limit 0" in sql:
            return self.daily.iloc[:0]
        cols = re.search(r"select (.*) from", sql).group(1).split(", ")
        return self.daily[self.daily["permno"].isin(ids)][cols]

    def _spells(self, sql, ids):
        spells = SPELLS.copy()
        if ids is not None:
            return spells[spells["permno"].isin(ids)]
        day = pd.Timestamp(re.search(r"<= '([\d-]+)'", sql).group(1))
        return spells[(spells["mbrstartdt"] <= day) & (spells["mbrenddt"] >= day)][["permno"]]


@pytest.fixture
def no_vix(monkeypatch):
    def refuse(*args, **kwargs):
        raise OSError("no network in tests")
    monkeypatch.setattr(fw.urllib.request, "urlopen", refuse)


def test_download_writes_cohort_with_delisted_stock(tmp_path, no_vix):
    manifest = fw.download(FakeDB(), "2008-01-02", "2004-10-01", "2025-12-31", tmp_path)
    members = pd.read_csv(tmp_path / "members.csv.gz")
    daily = pd.read_csv(tmp_path / "daily.csv.gz", parse_dates=["date"])
    assert sorted(members["permno"].unique()) == [1, 2]            # 3 joined after the cohort date
    assert len(members) == 3                                        # every spell of the members
    assert sorted(daily["permno"].unique()) == [1, 2]
    assert daily.loc[daily["permno"] == 2, "date"].max() == pd.Timestamp("2008-09-17")
    assert set(daily.columns) == {"permno", "date", "prc", "open", "ret", "delflg"}
    assert manifest["counts"]["stocks_ending_before_spy"] == 1
    assert manifest["counts"]["stocks_with_delisting_flag"] == 1
    assert manifest["vix_source"] == "missing"
    assert json.loads((tmp_path / "manifest.json").read_text())["spy_permno"] == fw.SPY_PERMNO
    assert (tmp_path / "spy.csv.gz").exists() and (tmp_path / "names.csv.gz").exists()


def test_legacy_membership_table_is_used_when_v2_is_missing(tmp_path, no_vix):
    db = FakeDB({"crsp": ["dsp500list", "stocknames_v2", "dsf_v2"]})
    manifest = fw.download(db, "2008-01-02", "2004-10-01", "2025-12-31", tmp_path)
    assert manifest["tables"]["members"] == "crsp.dsp500list"
    assert any("start <= '2008-01-02' and ending >= '2008-01-02'" in q for q in db.sql)


def test_daily_prices_are_fetched_in_batches(tmp_path, no_vix, monkeypatch):
    monkeypatch.setattr(fw, "BATCH", 1)
    db = FakeDB()
    fw.download(db, "2008-01-02", "2004-10-01", "2025-12-31", tmp_path)
    assert sum("from crsp.dsf_v2 where" in q for q in db.sql) == 3  # two stocks, then SPY


def test_spy_lookup_failure_falls_back_and_rolls_back():
    class Conn:
        rolled_back = False

        def rollback(self):
            Conn.rolled_back = True

    class Failing(FakeDB):
        connection = Conn()

        def raw_sql(self, sql, date_cols=None):
            if "ticker = 'SPY'" in sql:
                raise RuntimeError("column ticker does not exist")
            return super().raw_sql(sql, date_cols)

    assert fw.spy_permno(Failing()) == fw.SPY_PERMNO
    assert Conn.rolled_back


def test_missing_crsp_stops_with_a_clear_message():
    with pytest.raises(SystemExit, match="Does your WRDS account include CRSP"):
        fw.find_table(FakeDB({"comp": ["funda"]}), fw.STOCK_LIBS, ("dsf_v2",))


def test_missing_required_daily_column_stops():
    db = FakeDB()
    db.daily = db.daily.drop(columns="dlyret")
    with pytest.raises(SystemExit, match="dlyret"):
        fw.daily_columns(db, "crsp.dsf_v2")


def test_sql_inputs_are_cast():
    assert fw.iso_date("2008/1/2") == "2008-01-02"
    assert fw.int_list(["10107", 14593.0]) == "10107, 14593"
    with pytest.raises(ValueError):
        fw.int_list(["1); drop table x; --"])
