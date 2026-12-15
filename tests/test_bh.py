"""Beat-buy-and-hold study: environment, features, n-step DQN, data, jobs."""

import numpy as np
import pandas as pd
import pytest

from src.bh_build import crsp_prices, members_on
from src.bh_config import FEATURES, BHConfig, BHDataConfig, BHEnvConfig
from src.bh_data import beta_group, fold_windows, sample_universe, weekly_beta
from src.bh_dqn import NStepDQNAgent
from src.bh_env import MultiTargetEnv, TargetEnv, rollout
from src.bh_features import BHStandardizer, build_features, lowfreq_share
from src.bh_post import ensemble_policy, ma_policy

DATES = pd.bdate_range("2019-01-01", periods=400)


def _prices(seed=0, drift=0.0005, n=400):
    rng = np.random.default_rng(seed)
    close = 50 * np.exp(np.cumsum(drift + 0.02 * rng.standard_normal(n)))
    open_ = close * np.exp(0.003 * rng.standard_normal(n))
    return pd.DataFrame({"Open": open_, "High": close * 1.01, "Low": close * 0.99, "Close": close,
                         "Volume": rng.integers(1_000, 5_000, n).astype(float)}, index=DATES[:n])


def _frame(px=None):
    px = _prices() if px is None else px
    spy = _prices(seed=1)["Close"]
    vix = pd.Series(20 + np.arange(len(DATES)) % 7, index=DATES, dtype=float)
    return build_features(px, spy, vix)


# ---------------------------------------------------------------- environment
def test_excess_rewards_sum_to_beat_buy_and_hold_gap():
    f = _frame()
    env = TargetEnv(f, FEATURES)
    env.reset()
    total, done, t = 0.0, False, 0
    while not done:
        _, r, term, trunc, info = env.step([2, 0, 1][t % 3] if t < 30 else 2)
        total += r
        t += 1
        done = term or trunc
    expected = np.log(info["portfolio_value"] / 10_000) - np.log(f["Close"].iloc[-1] / f["Close"].iloc[0])
    assert total == pytest.approx(expected, abs=1e-9)


def test_trades_only_when_target_changes_and_pays_fee():
    f = _frame()
    env = TargetEnv(f, FEATURES, BHEnvConfig(decision_days=1))
    env.reset()
    _, _, _, _, info = env.step(2)                         # 0% -> 100%: one trade at the next open
    assert info["fee"] == pytest.approx(0.001 * info["traded_value"])
    assert env.shares * f["Open"].iloc[1] == pytest.approx(info["traded_value"])
    for _ in range(5):                                     # same target: no trades, no fees
        _, _, _, _, info = env.step(2)
        assert info["fee"] == 0 and info["traded_value"] == 0
    _, _, _, _, info = env.step(1)                         # 100% -> 50%
    v = env.cash + env.shares * f["Open"].iloc[7]
    assert env.shares * f["Open"].iloc[7] / v == pytest.approx(0.5, abs=1e-9)


def test_raw_reward_and_buy_and_hold_value():
    f = _frame()
    res = rollout(TargetEnv(f, FEATURES, BHEnvConfig(reward="raw")), lambda _o: 1.0)
    shares = 10_000 / (1.001 * f["Open"].iloc[1])
    assert res["values"][-1] == pytest.approx(shares * f["Close"].iloc[-1])
    assert res["n_trades"] == 1


def test_delisting_terminates_the_episode():
    px = _prices()
    px["delisted"] = False
    px.iloc[-1, px.columns.get_loc("delisted")] = True
    f = _frame(px)
    env = TargetEnv(f, FEATURES, BHEnvConfig(decision_days=1))
    env.reset()
    ends = []
    for _ in range(len(f) - 1):
        _, _, term, trunc, _ = env.step(0)
        ends.append((term, trunc))
    assert ends[-1] == (True, False) and not any(t for t, _ in ends[:-1])


def test_multi_env_cycles_through_stocks():
    frames = {k: _frame(_prices(seed=k)) for k in range(3)}
    env = MultiTargetEnv(frames, FEATURES, episode_len=50)
    seen = [env.reset(seed=0)[1]["ticker"]] + [env.reset()[1]["ticker"] for _ in range(2)]
    assert sorted(seen) == [0, 1, 2]


# ---------------------------------------------------------------- features
def test_features_use_no_future_prices():
    px = _prices()
    base = _frame(px)
    changed = px.copy()
    changed.iloc[300:, :4] *= 1.5
    after = _frame(changed)
    cut = base.index[base.index < px.index[300]]
    pd.testing.assert_frame_equal(base.loc[cut, list(FEATURES)], after.loc[cut, list(FEATURES)])


def test_lowfreq_share_separates_trend_from_noise():
    t = np.arange(300)
    slow = pd.Series(np.sin(2 * np.pi * t / 64))
    noise = pd.Series(np.random.default_rng(0).standard_normal(300))
    assert lowfreq_share(slow).iloc[-1] > 0.9
    assert lowfreq_share(noise).dropna().mean() == pytest.approx(4 / 32, abs=0.05)


def test_standardizer_passes_share_and_target_through():
    f = _frame()
    sc = BHStandardizer(list(FEATURES)).fit(f)
    obs = np.append(f[list(FEATURES)].iloc[100].to_numpy(np.float32), [0.3, 0.5])
    out = sc.transform(obs)
    assert sc.obs_dim == len(FEATURES) + 2 and out[-2:].tolist() == pytest.approx([0.3, 0.5])


# ---------------------------------------------------------------- n-step DQN
class _Identity(BHStandardizer):
    def __init__(self):
        super().__init__(["x"])
        self.mean, self.scale = np.zeros(1), np.ones(1)


def test_n_step_returns_and_termination():
    agent = NStepDQNAgent(_Identity(), gamma=0.5, seed=0, n_actions=3)
    s = [np.array([float(i), 0, 0], np.float32) for i in range(6)]
    for i in range(4):
        agent.update(s[i], 1, 1.0, s[i + 1], None, terminated=(i == 3))
    buf = agent.buffer
    assert len(buf) == 4
    assert buf.rewards[0] == pytest.approx(1 + 0.5 + 0.25 + 0.125)  # 4 steps, ended by the termination
    assert buf.discounts[0] == 0.0
    assert buf.rewards[3] == pytest.approx(1.0) and buf.discounts[3] == 0.0


def test_n_step_bootstraps_after_n_steps_and_on_time_limit():
    agent = NStepDQNAgent(_Identity(), gamma=0.5, seed=0, n_actions=3)  # n_step = 5
    s = [np.array([float(i), 0, 0], np.float32) for i in range(8)]
    for i in range(6):
        agent.update(s[i], 0, 1.0, s[i + 1], None, terminated=False, truncated=(i == 5))
    buf = agent.buffer
    assert buf.rewards[0] == pytest.approx(sum(0.5**k for k in range(5)))
    assert buf.discounts[0] == pytest.approx(0.5**5) and buf.next_obs[0][0] == 5.0
    assert buf.discounts[5] == pytest.approx(0.5) and buf.next_obs[5][0] == 6.0


# ---------------------------------------------------------------- data
def test_weekly_beta_and_groups():
    spy = _prices(seed=3, n=400)["Close"]
    stock = spy ** 2 / spy.iloc[0]                      # log returns twice SPY's
    assert weekly_beta(stock, spy, "2019-01-01", "2020-12-31", 50) == pytest.approx(2.0, rel=1e-6)
    assert np.isnan(weekly_beta(stock, spy, "2019-01-01", "2019-03-01", 50))
    assert beta_group(0.79, 0.8) == "low" and beta_group(0.8, 0.8) == "high"
    assert beta_group(np.nan, 0.8) is None


def test_sample_universe_is_seeded_and_sized():
    cands = pd.DataFrame({"id": [f"s{i:02d}" for i in range(30)], "group": ["low"] * 10 + ["high"] * 20})
    cfg = BHDataConfig(train_per_group=4, unseen_per_group=2)
    a, b = sample_universe(cands, cfg), sample_universe(cands.sample(frac=1, random_state=1), cfg)
    assert a.equals(b)
    assert a.groupby(["group", "role"]).size().to_dict() == {("high", "train"): 4, ("high", "unseen"): 2,
                                                             ("low", "train"): 4, ("low", "unseen"): 2}


def test_fold_windows_handle_a_stock_that_leaves():
    f = pd.DataFrame({"Close": 1.0}, index=pd.bdate_range("2016-01-01", "2020-06-30"))
    w = fold_windows(f, 2020, 2016)
    assert w["train"].index[0].year == 2016 and w["train"].index[-1].year == 2018
    assert w["val"].index[0] == pd.Timestamp("2018-12-31") and w["val"].index[-1].year == 2019
    assert w["test"].index[0] == pd.Timestamp("2019-12-31")
    assert w["test"].index[-1] == pd.Timestamp("2020-06-30")
    assert fold_windows(f, 2021, 2016)["test"] is None


def test_crsp_prices_total_return_and_delisting():
    d = pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=4), "prc": [10.0, -11.0, 5.5, 5.5],
                      "ret": [np.nan, 0.10, 0.0, -1.0], "open": [10.0, 10.5, 11.0, 5.0],
                      "vol": [1, 2, 3, 4], "delflg": ["N", "N", "N", "Y"]})
    px = crsp_prices(d, pd.Timestamp("2020-12-31"))
    assert px["Close"].tolist() == pytest.approx([10.0, 11.0, 11.0, 0.11])  # split on day 3, -99% cap
    assert px["Open"].iloc[2] == pytest.approx(11.0 * 11.0 / 5.5)
    assert px["delisted"].tolist() == [False, False, False, True]


def test_members_on_picks_the_last_list_before_the_date():
    h = pd.DataFrame({"date": ["2007-12-01", "2008-01-02", "2008-02-01"], "tickers": ["A,B", "A,C", "D"]})
    assert members_on(h, "2008-01-02") == ["A", "C"]


# ---------------------------------------------------------------- baselines
def test_ma_policy_and_ensemble_rounding():
    frame = pd.DataFrame({"ma_signal": [1, 0, -1, 0, 1]})
    p = ma_policy(frame)
    assert [p(None) for _ in range(5)] == [1.0, 1.0, 0.0, 0.0, 1.0]

    class Fixed:
        def __init__(self, a):
            self.a = a

        def act(self, _o, explore=False):
            return self.a

    pol = ensemble_policy([Fixed(2), Fixed(2), Fixed(0)], (0.0, 0.5, 1.0))
    assert pol(None) == 0.5                              # mean 2/3 rounds to the 50% level


def test_default_config_is_consistent():
    cfg = BHConfig()
    assert len(set(cfg.features)) == len(cfg.features) == 28
    assert cfg.env.targets == (0.0, 0.5, 1.0) and cfg.env.reward == "excess"
    assert cfg.data.beta_end < f"{cfg.data.first_train_year}-01-01"


# ---------------------------------------------------------------- end to end
def test_job_post_and_report_on_a_tiny_dataset(tmp_path):
    from dataclasses import replace

    from src.bh_build import from_repo, write_dataset
    from src.bh_jobs import execute_job, is_done, make_jobs, save_payload
    from src.bh_post import post_process
    from src.bh_report import write_report
    from src.data import REPO_ROOT

    cfg = replace(BHDataConfig(), beta_start="2015-01-01", beta_end="2016-12-31", beta_min_weeks=90,
                  train_per_group=2, unseen_per_group=1)
    prices, spy, vix, tickers = from_repo(str(REPO_ROOT))
    data = str(tmp_path / "data")
    write_dataset(data, prices, spy, vix, tickers, cfg, "repo",
                  {"first_train_year": 2017, "test_years": [2025]})
    jobs = make_jobs(data, groups=("high",), algos=("dqn", "ppo"), seeds=(0, 1), steps=300)
    assert {j["fold"] for j in jobs} == {2025} and len(jobs) == 4
    results = str(tmp_path / "results")
    for job in jobs:
        save_payload(execute_job(job), results)
        assert is_done(job, results)
    post_process(results, data, ("high",), (2025,), ("dqn", "ppo"), (0, 1))
    comp = write_report(results)
    sy = pd.read_csv(tmp_path / "results" / "summary" / "stock_years.csv")
    assert {"dqn", "ppo", "fixed_dqn", "buy_and_hold", "dual_ma", "ens_dqn", "ens_ppo"} <= set(sy["method"])
    bh = sy[sy["method"] == "buy_and_hold"]
    assert (bh["avg_position"] > 0.98).all() and (bh["n_trades"] == 1).all()
    assert len(sy[sy["method"] == "dqn"]) == 3 and set(comp["versus"]) >= {"buy_and_hold", "fixed_dqn"}


def test_decision_interval_holds_the_target_and_keeps_daily_values():
    f = _frame()
    env = TargetEnv(f, FEATURES, BHEnvConfig(decision_days=5))
    env.reset()
    _, r, *_ = env.step(2)
    assert env._t == 5 and len(env.day_values) == 6
    stock = np.log(f["Close"].iloc[5] / f["Close"].iloc[0])
    expected = np.log(env.day_values[-1] / env.day_values[0]) - stock
    assert r == pytest.approx(expected)
    res = rollout(TargetEnv(f, FEATURES, BHEnvConfig(decision_days=5)), lambda _o: 1.0)
    assert len(res["values"]) == len(f) and res["n_trades"] == 1
