"""DQN with n-step returns.

A one-step target ``r_t + gamma * max Q(s_{t+1})`` lets the credit for a good
decision travel back only one day per update. With n-step returns the target
is ``r_t + gamma r_{t+1} + ... + gamma^{n-1} r_{t+n-1} + gamma^n max Q(s_{t+n})``,
so a move into or out of the stock is judged by the next n days at once.
The sum stops early at the end of an episode: a true termination (delisting)
stops bootstrapping, a time limit bootstraps from the last state.

Everything else is ``src/deep_rl.py``'s DQN (replay, Huber loss, soft target
network, epsilon-greedy).
"""

from __future__ import annotations

from collections import deque

import numpy as np
import torch
import torch.nn as nn

from .bh_config import NStepDQNConfig
from .deep_rl import DQNAgent, ReplayBuffer


class NStepReplayBuffer(ReplayBuffer):
    """Stores (s, a, n-step return, s_n, discount); discount is 0 after a termination."""

    def __init__(self, capacity: int, obs_dim: int, rng):
        super().__init__(capacity, obs_dim, rng)
        self.discounts = np.zeros(capacity, np.float32)

    def push_n(self, obs, action, ret, next_obs, discount) -> None:
        self.discounts[self.ptr] = discount
        self.push(obs, action, ret, next_obs, False)

    def sample(self, batch_size: int):
        idx = self.rng.integers(0, self.size, batch_size)
        return (torch.as_tensor(self.obs[idx]), torch.as_tensor(self.actions[idx]),
                torch.as_tensor(self.rewards[idx]), torch.as_tensor(self.next_obs[idx]),
                torch.as_tensor(self.discounts[idx]))


class NStepDQNAgent(DQNAgent):
    name = "dqn"

    def __init__(self, standardizer, *, gamma: float, cfg: NStepDQNConfig | None = None,
                 seed: int | None = None, n_actions: int = 3):
        cfg = cfg or NStepDQNConfig()
        super().__init__(standardizer, gamma=gamma, cfg=cfg, seed=seed, n_actions=n_actions)
        self.buffer = NStepReplayBuffer(cfg.buffer_capacity, standardizer.obs_dim, self.buffer.rng)
        self.pending: deque = deque()

    def _push_oldest(self) -> None:
        ret, discount, last_next = 0.0, 1.0, None
        for k, (_, _, r, s2, term) in enumerate(self.pending):
            if k >= self.cfg.n_step:
                break
            ret += discount * r
            discount *= self.gamma
            last_next = s2
            if term:
                discount = 0.0
                break
        s, a = self.pending[0][0], self.pending[0][1]
        self.buffer.push_n(s, a, ret, last_next, discount)
        self.pending.popleft()

    def update(self, obs, action, reward, next_obs, next_action, terminated,
               truncated: bool = False) -> None:
        t = self.standardizer.transform
        self.pending.append((t(obs), int(action), float(reward), t(next_obs), bool(terminated)))
        if terminated or truncated:
            while self.pending:
                self._push_oldest()
        elif len(self.pending) >= self.cfg.n_step:
            self._push_oldest()
        if len(self.buffer) >= max(self.cfg.learning_starts, self.cfg.batch_size):
            self._gradient_step()

    def _gradient_step(self) -> None:
        s, a, ret, s_n, discount = self.buffer.sample(self.cfg.batch_size)
        q_sa = self.policy_net(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            target = ret + discount * self.target_net(s_n).max(1).values
        loss = self.loss_fn(q_sa, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.cfg.grad_clip)
        self.optimizer.step()
        tau = self.cfg.target_update_rate
        with torch.no_grad():
            for p_t, p in zip(self.target_net.parameters(), self.policy_net.parameters(), strict=True):
                p_t.mul_(1.0 - tau).add_(tau * p)
