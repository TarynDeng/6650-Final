"""Walk-forward folds, next-open fills, baselines, metrics, multi-stock env, universe."""

import numpy as np
import pandas as pd
import pytest

from src.baselines import dual_ma_policy, fixed_exposure_policy, share_after
from src.config import EnvConfig
from src.environment import TradingEnv
from src.evaluation import buy_and_hold_policy, run_policy
from src.ext_config import ExtensionConfig, WalkForwardConfig
from src.ext_run import exposure_targets, make_jobs
from src.metrics import max_drawdown, sharpe_ratio
from src.multistock import MultiStockEnv
from src.universe import select, shuffled_by_sector
from src.walkforward import add_ma_signal, fold_splits, market_regime
from tests.helpers import make_features


def daily_frame(start="2014-10-01", end="2021-12-31", seed=0):
    dates = pd.bdate_range(start, end)
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(dates))))
    df = pd.DataFrame({"Open": close * (1 + rng.normal(0, 0.002, len(dates))), "Close": close},
                      index=dates)
    from src.data import compute_market_features
    return add_ma_signal(compute_market_features(df), df, ExtensionConfig().baselines)


def test_fold_years_do_not_overlap_and_windows_start_on_a_decision_day():
    f = daily_frame()
    wf = WalkForwardConfig(first_train_year=2015, test_years=(2021,))
    sp = fold_splits(f, 2021, wf)
    assert sp["train"].index.year.max() == 2019 and sp["train"].index.year.min() == 2015
    assert sp["val"].index[0].year == 2019 and set(sp["val"].index[1:].year) == {2020}
    assert sp["test"].index[0] == sp["val"].index[-1]  # last day of 2020 decides the first trade
    assert set(sp["test"].index[1:].year) == {2021}


def test_open_fill_uses_the_next_days_open():
    f = make_features(40)
    f.insert(0, "Open", f["Close"] * 1.01)
    env = TradingEnv(f, EnvConfig(fill_price="open", fee_rate=0.0))
    env.reset()
    _, _, _, _, info = env.step(4)  # buy with all cash
    assert info["shares"] == pytest.approx(10_000 / f["Open"].iloc[1])
    assert info["portfolio_value"] == pytest.approx(info["shares"] * f["Close"].iloc[1])


def test_open_fill_needs_an_open_column():
    with pytest.raises(ValueError):
        TradingEnv(make_features(30), EnvConfig(fill_price="open"))


def test_dual_ma_maps_the_signal_to_actions_4_8_0():
    policy = dual_ma_policy([1, -1, 0, 1])
    assert [policy(None) for _ in range(4)] == [4, 8, 0, 4]


def test_fixed_exposure_stays_near_its_target():
    f = make_features(120)
    f.insert(0, "Open", f["Close"])
    res = run_policy(TradingEnv(f, EnvConfig(fill_price="open")), fixed_exposure_policy(0.6))
    assert abs(res["avg_position"] - 0.6) < 0.1
    assert share_after(0.5, 1) == pytest.approx(0.625) and share_after(0.5, 6) == pytest.approx(0.25)


def test_buy_and_hold_return_follows_the_price_with_open_fills():
    f = make_features(60)
    f.insert(0, "Open", f["Close"].shift(1).fillna(f["Close"]))
    res = run_policy(TradingEnv(f, EnvConfig(fill_price="open", fee_rate=0.0)), buy_and_hold_policy())
    expected = f["Close"].iloc[-1] / f["Open"].iloc[1] - 1
    assert res["terminal_return"] == pytest.approx(expected)


def test_sharpe_and_drawdown_on_known_paths():
    assert max_drawdown([100, 120, 90, 130]) == pytest.approx(0.25)
    assert np.isnan(sharpe_ratio([100, 100, 100]))
    assert sharpe_ratio([100, 101, 102.01, 103.03]) > 10


def test_multistock_env_samples_stocks_in_balanced_cycles():
    frames = {t: make_features(300, seed=i) for i, t in enumerate("ABC")}
    env = MultiStockEnv(frames, EnvConfig(), episode_len=252)
    seen = []
    for ep in range(9):
        _, info = env.reset(seed=ep)
        seen.append(info["ticker"])
    assert all(sorted(seen[i:i + 3]) == ["A", "B", "C"] for i in (0, 3, 6))
    assert env.episode_counts.tolist() == [3, 3, 3]


def test_exp2_jobs_train_only_on_training_stocks():
    cfg = ExtensionConfig()
    jobs = make_jobs("exp2", ["A", "B"], ["U"], "x", cfg, seeds=[0], folds=[2023], algos=["dqn"],
                     steps=1000, budget="total")
    assert jobs[0]["train"] == ["A", "B"] and "U" in jobs[0]["eval"] and jobs[0]["steps"] == 2000


def test_exposure_targets_ignore_test_years_and_unseen_stocks():
    runs = pd.DataFrame({"method": ["dqn"] * 4, "fold": [2023] * 4, "split": ["val", "val", "test", "val"],
                         "seen": [True, True, True, False], "avg_position": [0.2, 0.4, 0.9, 0.9]})
    assert exposure_targets(runs)["target"].item() == pytest.approx(0.3)


def test_market_regime_thresholds():
    assert [market_regime(x) for x in (0.2, -0.2, 0.05)] == ["up", "down", "sideways"]


def test_universe_selection_skips_rejected_candidates_and_assigns_roles():
    members = pd.DataFrame({"ticker": list("ABCDEF"), "name": list("ABCDEF"),
                            "sector": ["X"] * 4 + ["Y"] * 2})
    shuffled = shuffled_by_sector(members, seed=42)
    first = shuffled[shuffled["sector"] == "X"]["ticker"].iloc[0]
    out = select(shuffled, lambda t: (None, "no data") if t == first else (t, ""), 3, 2)
    x = out[out["sector"] == "X"]
    assert x.iloc[0]["status"] == "rejected"
    assert x["role"].tolist()[1:] == ["train", "train", "unseen"]
    assert (out[out["sector"] == "Y"]["status"] == "selected").all()


def test_extended_features_use_no_future_data(monkeypatch):
    import src.walkforward as wf_mod

    dates = pd.bdate_range("2014-10-01", "2016-06-30")
    rng = np.random.default_rng(1)
    px = pd.DataFrame({"Open": 100.0, "Close": 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(dates)))),
                       "Volume": rng.integers(1_000, 2_000, len(dates)).astype(float)}, index=dates)
    market = px.copy()
    monkeypatch.setattr(wf_mod, "load_price_data", lambda *a, **k: market)
    cut = pd.Timestamp("2015-06-01")
    from src.data import compute_market_features
    base = wf_mod.add_context_features(compute_market_features(px), px, WalkForwardConfig())
    changed = px.copy()
    changed.loc[changed.index > cut, ["Close", "Volume"]] *= 3.0
    market = changed
    after = wf_mod.add_context_features(compute_market_features(changed), changed, WalkForwardConfig())
    cols = ["mkt_ret20", "vix", "rel_volume", "ma_gap"]
    pd.testing.assert_frame_equal(base.loc[:cut, cols], after.loc[:cut, cols])
