"""Target-exposure trading environment for the beat-buy-and-hold study.

Each action names a target share of the portfolio to hold in stock
(``BHEnvConfig.targets``, by default 0%, 50% and 100%). Rules:

* Timing: the observation at day t uses data up to day t's close. The order
  fills at day t+1's open and the portfolio is marked at day t+1's close.
  With ``decision_days = N`` one step holds the chosen target for N trading
  days (the reward is the block's total), so the agent decides once every N
  days; baselines always run with N = 1.
* The portfolio is rebalanced to the target only when the target changes.
  Keeping the same target never trades, even if price moves have drifted the
  actual share away from it, so holding costs no fees.
* Fees: ``fee_rate`` of the traded value, paid from cash. No leverage, no
  short selling, fractional shares.
* Reward ("excess"): ``ln(V_{t+1}/V_t) - ln(P_{t+1}/P_t)``, the portfolio's log
  return minus the stock's close-to-close log return. Over an episode the
  rewards sum to ``ln(V_T/V_0) - ln(P_T/P_0)``: positive exactly when the
  agent ends ahead of holding the stock (before buy-and-hold's own entry fee).
  The stock's return does not depend on the agent, so this has the same best
  policy as the raw reward (``reward="raw"``) with far less noise.
* A stock that is delisted ends its data with the delisting return; the
  episode then terminates (``frame["delisted"]`` marks that last day).

Observation: the feature columns of day t, then the actual share in stock and
the current target.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pandas as pd

from .bh_config import BHEnvConfig

MIN_TRADE_VALUE = 0.01


class TargetEnv(gym.Env):
    """One stock; ``episode_len=None`` runs the whole frame (evaluation)."""

    metadata = {"render_modes": []}

    def __init__(self, frame: pd.DataFrame, feature_names, cfg: BHEnvConfig | None = None,
                 episode_len: int | None = None):
        super().__init__()
        self.cfg = cfg or BHEnvConfig()
        if self.cfg.reward not in ("excess", "raw"):
            raise ValueError(f"reward must be 'excess' or 'raw', not {self.cfg.reward!r}")
        if len(frame) < 2:
            raise ValueError("an episode needs at least two trading days")
        self.dates = frame.index
        self.open = frame["Open"].to_numpy(np.float64)
        self.close = frame["Close"].to_numpy(np.float64)
        delisted = frame["delisted"] if "delisted" in frame else pd.Series(False, index=frame.index)
        self.delisted = delisted.to_numpy(bool)
        self.features = frame[list(feature_names)].to_numpy(np.float32)
        self.targets = np.asarray(self.cfg.targets, np.float64)
        self.episode_len = None if episode_len is None else min(episode_len, len(frame))
        self.action_space = gym.spaces.Discrete(len(self.targets))
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (self.features.shape[1] + 2,), np.float32)
        self._t = self._end = 0
        self.cash = self.shares = self.target = 0.0
        self.day_dates, self.day_values, self.day_positions = [], [], []

    def value(self, price: float | None = None) -> float:
        return self.cash + self.shares * (self.close[self._t] if price is None else price)

    def _obs(self) -> np.ndarray:
        v = self.value()
        share = self.shares * self.close[self._t] / v if v > 0 else 0.0
        return np.append(self.features[self._t], [share, self.target]).astype(np.float32)

    def _info(self, fee: float = 0.0, traded: float = 0.0) -> dict:
        v = self.value()
        return {"date": self.dates[self._t], "portfolio_value": v, "price": self.close[self._t],
                "position": self.shares * self.close[self._t] / v if v > 0 else 0.0,
                "target": self.target, "fee": fee, "traded_value": traded}

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        n = len(self.close)
        length = n if self.episode_len is None else self.episode_len
        start = 0 if length == n else int(self.np_random.integers(0, n - length + 1))
        self._t, self._end = start, start + length - 1
        self.cash, self.shares, self.target = float(self.cfg.initial_cash), 0.0, 0.0
        self.day_dates, self.day_values, self.day_positions = [self.dates[start]], [self.value()], []
        return self._obs(), self._info()

    def _rebalance(self, target: float, price: float) -> tuple[float, float]:
        """Trade to ``target`` share at ``price``, fee included. Returns (fee, traded value)."""
        f, v, held = self.cfg.fee_rate, self.value(price), self.shares * price
        gap = target * v - held
        amount = gap / (1.0 + target * f) if gap > 0 else -gap / (1.0 - target * f)
        if amount < MIN_TRADE_VALUE:
            return 0.0, 0.0
        fee = amount * f
        if gap > 0:
            self.shares += amount / price
            self.cash = max(self.cash - amount - fee, 0.0)
        else:
            self.shares = max(self.shares - amount / price, 0.0)
            self.cash += amount - fee
        return fee, amount

    def step_target(self, target: float):
        """Step with any target share in [0, 1] (used by baselines and ensembles)."""
        if self._t >= self._end:
            raise RuntimeError("Episode is over; call reset()")
        target = float(np.clip(target, 0.0, 1.0))
        v0, p0 = self.value(), self.close[self._t]
        fee = traded = 0.0
        if target != self.target:
            fee, traded = self._rebalance(target, self.open[self._t + 1])
            self.target = target
        terminated = truncated = False
        for _ in range(max(1, self.cfg.decision_days)):
            self._t += 1
            v = self.value()
            self.day_dates.append(self.dates[self._t])
            self.day_values.append(v)
            self.day_positions.append(self.shares * self.close[self._t] / v if v > 0 else 0.0)
            terminated = bool(self.delisted[self._t])
            truncated = (not terminated) and self._t >= self._end
            if terminated or truncated:
                break
        reward = float(np.log(self.value() / v0))
        if self.cfg.reward == "excess":
            reward -= float(np.log(self.close[self._t] / p0))
        return self._obs(), reward, terminated, truncated, self._info(fee, traded)

    def step(self, action):
        return self.step_target(self.targets[int(action)])


class MultiTargetEnv(gym.Env):
    """Several training stocks; each episode trades one, drawn in shuffled cycles."""

    metadata = {"render_modes": []}

    def __init__(self, frames: dict, feature_names, cfg: BHEnvConfig | None = None,
                 episode_len: int = 252):
        super().__init__()
        if not frames:
            raise ValueError("need at least one training stock")
        self.tickers = list(frames)
        self.envs = [TargetEnv(frames[t], feature_names, cfg, episode_len) for t in self.tickers]
        self.action_space = self.envs[0].action_space
        self.observation_space = self.envs[0].observation_space
        self._order: list[int] = []
        self.current = 0

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if not self._order:
            self._order = list(self.np_random.permutation(len(self.envs)))
        self.current = int(self._order.pop())
        obs, info = self.envs[self.current].reset(seed=int(self.np_random.integers(2**31 - 1)))
        return obs, {**info, "ticker": self.tickers[self.current]}

    def step(self, action):
        obs, r, term, trunc, info = self.envs[self.current].step(action)
        return obs, r, term, trunc, {**info, "ticker": self.tickers[self.current]}


def rollout(env: TargetEnv, policy) -> dict:
    """Run ``policy(obs) -> target share`` over the whole frame of ``env`` (daily values)."""
    obs, _ = env.reset(seed=0)
    targets, fees, traded, n_trades, done = [], 0.0, 0.0, 0, False
    while not done:
        obs, _, term, trunc, info = env.step_target(policy(obs))
        targets.append(info["target"])
        fees += info["fee"]
        traded += info["traded_value"]
        n_trades += int(info["traded_value"] > 0)
        done = term or trunc
    v = np.asarray(env.day_values)
    return {"dates": pd.DatetimeIndex(env.day_dates), "values": v, "targets": np.asarray(targets),
            "terminal_return": float(v[-1] / v[0] - 1.0), "avg_position": float(np.mean(env.day_positions)),
            "total_fees": fees, "traded_value": traded, "n_trades": n_trades,
            "delisted": bool(env.delisted[env._t])}
