"""Multi-stock training environment for Experiment 2 (one shared policy).

Each episode trades one training stock on a random 252-day window of its
training years, with fresh cash and no shares; nothing carries over between
episodes. Stocks are drawn in shuffled cycles, so over any ``n`` consecutive
episodes each of the ``n`` stocks is used once (balanced sampling).

This is not portfolio management: the agent always trades a single stock.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np

from .config import EnvConfig
from .environment import N_ACTIONS, TradingEnv


class MultiStockEnv(gym.Env):
    """Wraps one ``TradingEnv`` per training stock and picks one per episode."""

    metadata = {"render_modes": []}

    def __init__(self, frames: dict, cfg: EnvConfig | None = None, episode_len: int = 252,
                 feature_names=None):
        super().__init__()
        if not frames:
            raise ValueError("need at least one training stock")
        self.tickers = list(frames)
        self.envs = [TradingEnv(frames[t], cfg, episode_len=episode_len, feature_names=feature_names)
                     for t in self.tickers]
        self.action_space = gym.spaces.Discrete(N_ACTIONS)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=self.envs[0].observation_space.shape,
                                                dtype=np.float32)
        self._order: list[int] = []
        self.current = 0
        self.episode_counts = np.zeros(len(self.envs), dtype=int)

    def _next_stock(self) -> int:
        if not self._order:  # start a new cycle through all stocks
            self._order = list(self.np_random.permutation(len(self.envs)))
        return int(self._order.pop())

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.current = self._next_stock()
        self.episode_counts[self.current] += 1
        sub_seed = int(self.np_random.integers(2**31 - 1))
        obs, info = self.envs[self.current].reset(seed=sub_seed)
        info["ticker"] = self.tickers[self.current]
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.envs[self.current].step(action)
        info["ticker"] = self.tickers[self.current]
        return obs, reward, terminated, truncated, info
