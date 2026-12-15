"""Settings for the "beat buy-and-hold" study (``docs/beat_buy_and_hold.md``).

The question changes from "which algorithm learns best" to "can an RL agent
end a test year with more than buying and holding the same stock". Compared
with the extension (``src/ext_config.py``) the study changes four things:

* data: S&P 500 members on 2008-01-02, trained from 2008 so every fold has
  seen the 2008 crisis, split into a low-beta and a high-beta group;
* actions: three target exposures (0%, 50%, 100% of the portfolio in stock),
  chosen once a week;
* reward: the portfolio's daily log return minus the stock's, so holding
  100% earns 0 and only moves that beat buy-and-hold earn more;
* state: a richer description of the stock and the market (``FEATURES``).

Only DQN (with n-step returns) and PPO are trained: tabular methods cannot
use a 25-number continuous state.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import DQNConfig
from .ext_config import PPOConfig

FEATURES: tuple[str, ...] = (
    # stock: the last 10 daily log returns, each divided by the 60-day volatility
    *(f"r_lag{k}" for k in range(10)),
    "mom5", "mom20", "mom60",        # log return over 5 / 20 / 60 days, scaled by 60-day vol
    "speed", "accel",               # 10-day mean daily return and its change over 10 days
    "vol20", "vol_ratio",           # 20-day volatility and 20-day / 60-day volatility
    "autocorr60",                   # lag-1 autocorrelation of daily returns, 60 days
    "drawdown60",                   # close / 60-day high - 1
    "rel_volume",                   # log(volume / its 20-day mean)
    "ma_gap",                       # MA5 / MA20 - 1 (the dual moving-average rule's signal)
    "lowfreq_share",                # share of 64-day return variance in periods >= 16 days
    # market
    "spy_ret5", "spy_ret20",        # SPY log returns
    "corr60", "beta60",             # stock vs SPY, daily returns over 60 days
    "vix_log", "vix_chg20",         # log VIX level and its 20-day change
)


@dataclass(frozen=True)
class BHDataConfig:
    data_dir: str = "data/bh"         # built by experiments/build_bh_data.py (git-ignored)
    as_of: str = "2008-01-02"          # cohort: S&P 500 members on this trading day
    beta_start: str = "2005-01-01"     # beta: weekly returns vs SPY, before training starts
    beta_end: str = "2007-12-31"
    beta_min_weeks: int = 104
    beta_threshold: float = 0.8        # low beta < 0.8 <= high beta
    train_per_group: int = 12          # stocks whose training years feed each group's model
    unseen_per_group: int = 6          # stocks never trained on (zero-shot test)
    sample_seed: int = 42
    first_train_year: int = 2008
    test_years: tuple[int, ...] = (2020, 2021, 2022, 2023, 2024, 2025)


@dataclass(frozen=True)
class BHEnvConfig:
    targets: tuple[float, ...] = (0.0, 0.5, 1.0)  # action i = hold targets[i] of the portfolio in stock
    reward: str = "excess"               # "excess" (minus the stock's log return) or "raw"
    initial_cash: float = 10_000.0
    fee_rate: float = 0.001              # 0.1% of traded value, both sides
    episode_len: int = 252               # training episodes: random one-year windows
    # The agent picks a target every N trading days (5 = weekly). Chosen on a
    # development run before any test year was evaluated: on the 2019
    # validation year (fold 2020, smoke-test stocks) daily decisions traded
    # 50-68 times a year and paid 4-5% in fees; weekly decisions cut trading
    # to 15-21 times and fees by about 60%. Baselines always decide daily.
    decision_days: int = 5


@dataclass(frozen=True)
class NStepDQNConfig(DQNConfig):
    n_step: int = 5                      # returns summed over 5 days before bootstrapping


@dataclass(frozen=True)
class BHTrainConfig:
    algos: tuple[str, ...] = ("dqn", "ppo")
    seeds: tuple[int, ...] = (0, 1, 2)
    steps: int = 1_000_000               # environment steps per shared model
    gamma: float = 0.99


@dataclass(frozen=True)
class BHConfig:
    data: BHDataConfig = field(default_factory=BHDataConfig)
    env: BHEnvConfig = field(default_factory=BHEnvConfig)
    train: BHTrainConfig = field(default_factory=BHTrainConfig)
    dqn: NStepDQNConfig = field(default_factory=NStepDQNConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    features: tuple[str, ...] = FEATURES
    ma_short: int = 5
    ma_long: int = 20
