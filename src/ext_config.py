"""Settings for the walk-forward experiments and the final-project extension.

The original single-split experiment keeps its settings in ``src/config.py``
and its results in ``results/``. Everything here is new: walk-forward folds,
the stock universe, PPO, the rule-based baselines, and the extension's three
experiments (see ``docs/extension.md``). Agent and environment settings are
reused from ``src/config.py`` unchanged, except that orders fill at the next
day's open.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import DQNConfig, EnsembleConfig, EnvConfig, TabularConfig, TrainConfig


@dataclass(frozen=True)
class WalkForwardConfig:
    # Fold for test year T: train on first_train_year .. T-2, validate on T-1,
    # test on T. Each fold refits bins, scaling, agents and ensemble weights.
    first_train_year: int = 2015
    test_years: tuple[int, ...] = (2020, 2021, 2022, 2023, 2024, 2025)
    # Daily prices; downloads start early enough for 20-day features on the
    # first training day.
    download_start: str = "2014-10-01"
    download_end: str = "2026-01-01"  # exclusive


@dataclass(frozen=True)
class UniverseConfig:
    # Stratified random sample of S&P 500 members on this date (the first day
    # of the first training year), grouped by their GICS sector at that time.
    as_of: str = "2015-01-01"
    per_sector: int = 3
    train_per_sector: int = 2  # the rest of each sector's draw is "unseen"
    sample_seed: int = 42
    # The original three stocks, kept for the walk-forward rebuild of the
    # presented experiment.
    pre_tickers: tuple[str, ...] = ("AAPL", "JPM", "XOM")


@dataclass(frozen=True)
class PPOConfig:
    # Common defaults (Schulman et al. 2017; Stable-Baselines3), not tuned.
    hidden_sizes: tuple[int, ...] = (64, 64)
    lr: float = 3e-4
    rollout_len: int = 2048
    n_epochs: int = 10
    minibatch_size: int = 64
    clip_range: float = 0.2
    gae_lambda: float = 0.95
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5


@dataclass(frozen=True)
class BaselineConfig:
    # Dual moving average: in (action 4) when MA_short > MA_long, out
    # (action 8) when below, keep the position (action 0) when equal.
    ma_short: int = 5
    ma_long: int = 20
    # Fixed-exposure baseline: holds a constant share of the portfolio in
    # stock, set for each RL algorithm and fold to that algorithm's mean
    # share in stock on the validation year (never the test year). It trades
    # with the agents' 9 actions, picking each day the one that brings the
    # share closest to the target.


@dataclass(frozen=True)
class MultiStockConfig:
    # "per_model": the shared model gets the same steps as one single-stock
    # model (TrainConfig.total_env_steps). "total": it gets that many steps
    # per training stock, matching the total compute of Experiment 1.
    budgets: tuple[str, ...] = ("per_model", "total")


@dataclass(frozen=True)
class FeatureConfig:
    # Ablation (brief Section 6), run after the core experiments. "original"
    # is the presented state; "extended" adds market context, each known at
    # day t's close: SPY's 20-day log return, log VIX level, log of volume
    # over its 20-day mean, and the MA5/MA20 gap (MA5 / MA20 - 1).
    original: tuple[str, ...] = ("ret5", "ret20", "vol20")
    extended: tuple[str, ...] = ("ret5", "ret20", "vol20", "mkt_ret20", "vix", "rel_volume", "ma_gap")
    # Tabular bins: 3 per original feature, 2 (above / below the training
    # median) per added feature, so the table grows from 135 to 2,160 states
    # instead of 10,935 with 3 bins each.
    original_bins: tuple[int, ...] = (3, 3, 3)
    extended_bins: tuple[int, ...] = (3, 3, 3, 2, 2, 2, 2)


@dataclass(frozen=True)
class ExtensionConfig:
    env: EnvConfig = field(default_factory=lambda: EnvConfig(fill_price="open"))
    tabular: TabularConfig = field(default_factory=TabularConfig)
    dqn: DQNConfig = field(default_factory=DQNConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    ensemble: EnsembleConfig = field(default_factory=EnsembleConfig)
    walkforward: WalkForwardConfig = field(default_factory=WalkForwardConfig)
    universe: UniverseConfig = field(default_factory=UniverseConfig)
    baselines: BaselineConfig = field(default_factory=BaselineConfig)
    multistock: MultiStockConfig = field(default_factory=MultiStockConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)

    def feature_names(self, feature_set: str) -> list[str]:
        return list(getattr(self.features, feature_set))

    def feature_bins(self, feature_set: str) -> tuple[int, ...]:
        return getattr(self.features, f"{feature_set}_bins")
