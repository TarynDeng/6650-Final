"""PPO (Proximal Policy Optimization, clipped objective) with a shared actor-critic MLP.

Added in the extension to compare value-based learning (Q-learning, SARSA,
DQN) with an actor-critic method in the same environment. Settings live in
``src/ext_config.py`` (``PPOConfig``); they are common defaults, not tuned.

Rules the implementation respects:
    * Same input as DQN: the four-number observation, with the market
      features standardized on training data only.
    * Same 9 actions; training samples from the policy (no epsilon), greedy
      evaluation takes the most likely action.
    * Rollouts of ``rollout_len`` steps, generalized advantage estimation,
      and ``n_epochs`` passes of minibatch updates with the clipped ratio.
    * The end of a training window is a time limit, so the advantage still
      bootstraps from the value of the final state.

Same agent interface as the other agents (``src/tabular_rl.py``). Because
``update`` receives one transition at a time, log-probabilities and values
are recomputed when a transition is stored; the policy only changes at the
end of a rollout, so these equal the values at acting time except for the
one action chosen just before each policy update.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .deep_rl import Standardizer
from .environment import N_ACTIONS
from .ext_config import PPOConfig


class ActorCritic(nn.Module):
    """Tanh MLP trunk with a policy head (9 logits) and a value head."""

    def __init__(self, state_dim: int, n_actions: int, hidden_sizes=(64, 64)):
        super().__init__()
        layers, d = [], state_dim
        for h in hidden_sizes:
            layers += [nn.Linear(d, h), nn.Tanh()]
            d = h
        self.trunk = nn.Sequential(*layers)
        self.policy_head = nn.Linear(d, n_actions)
        self.value_head = nn.Linear(d, 1)

    def forward(self, x: torch.Tensor):
        h = self.trunk(x)
        return self.policy_head(h), self.value_head(h).squeeze(-1)


class _Rollout:
    """Transitions of the current rollout."""

    def __init__(self):
        self.obs, self.next_obs, self.actions, self.rewards = [], [], [], []
        self.terminated, self.ends = [], []

    def __len__(self) -> int:
        return len(self.actions)

    def add(self, obs, action, reward, next_obs, terminated, episode_end) -> None:
        self.obs.append(obs)
        self.next_obs.append(next_obs)
        self.actions.append(action)
        self.rewards.append(reward)
        self.terminated.append(terminated)
        self.ends.append(episode_end)


def gae_advantages(rewards, values, next_values, terminated, ends, gamma: float, lam: float):
    """Advantages and returns; ``ends[i]`` marks the last step of an episode or rollout."""
    n = len(rewards)
    adv = np.zeros(n, dtype=np.float64)
    running = 0.0
    for i in reversed(range(n)):
        nv = 0.0 if terminated[i] else next_values[i]
        delta = rewards[i] + gamma * nv - values[i]
        running = delta + (0.0 if ends[i] else gamma * lam * running)
        adv[i] = running
    return adv, adv + np.asarray(values)


class PPOAgent:
    """Clipped-objective PPO with GAE, trained one transition at a time."""

    name = "ppo"

    def __init__(self, standardizer: Standardizer, *, gamma: float,
                 cfg: PPOConfig | None = None, seed: int | None = None, n_actions: int = N_ACTIONS):
        self.cfg = cfg or PPOConfig()
        self.n_actions = n_actions
        self.standardizer = standardizer
        self.gamma = gamma
        self.epsilon = 0.0  # unused: PPO explores by sampling its policy
        self.rng = np.random.default_rng(seed)
        if seed is not None:
            torch.manual_seed(seed)
        self.net = ActorCritic(standardizer.obs_dim, n_actions, self.cfg.hidden_sizes)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=self.cfg.lr, eps=1e-5)
        self.rollout = _Rollout()

    def set_epsilon(self, epsilon: float) -> None:
        """PPO has no epsilon schedule; kept for the shared interface."""

    @torch.no_grad()
    def _logits(self, obs) -> np.ndarray:
        x = torch.as_tensor(self.standardizer.transform(obs)).unsqueeze(0)
        return self.net(x)[0][0].numpy().astype(np.float64)

    def act(self, obs, explore: bool = True) -> int:
        logits = self._logits(obs)
        if not explore:
            return int(np.argmax(logits))
        p = np.exp(logits - logits.max())
        return int(self.rng.choice(self.n_actions, p=p / p.sum()))

    def update(self, obs, action, reward, next_obs, next_action, terminated,
               truncated: bool = False) -> None:
        """Store the transition; run a PPO update when the rollout is full."""
        self.rollout.add(self.standardizer.transform(obs), int(action), float(reward),
                         self.standardizer.transform(next_obs), bool(terminated),
                         bool(terminated or truncated))
        if len(self.rollout) >= self.cfg.rollout_len:
            self._learn()
            self.rollout = _Rollout()

    def _batch(self):
        ro = self.rollout
        obs = torch.as_tensor(np.asarray(ro.obs, dtype=np.float32))
        with torch.no_grad():
            logits, values = self.net(obs)
            _, next_values = self.net(torch.as_tensor(np.asarray(ro.next_obs, dtype=np.float32)))
        actions = torch.as_tensor(ro.actions)
        old_logp = torch.distributions.Categorical(logits=logits).log_prob(actions)
        ends = list(ro.ends)
        ends[-1] = True  # the rollout boundary: bootstrap from the next state's value
        adv, ret = gae_advantages(ro.rewards, values.numpy(), next_values.numpy(), ro.terminated,
                                  ends, self.gamma, self.cfg.gae_lambda)
        return obs, actions, old_logp, torch.as_tensor(adv, dtype=torch.float32), \
            torch.as_tensor(ret, dtype=torch.float32)

    def _learn(self) -> None:
        obs, actions, old_logp, adv, ret = self._batch()
        c, n = self.cfg, len(actions)
        for _ in range(c.n_epochs):
            order = torch.as_tensor(self.rng.permutation(n))
            for start in range(0, n, c.minibatch_size):
                idx = order[start:start + c.minibatch_size]
                self._minibatch_step(obs[idx], actions[idx], old_logp[idx], adv[idx], ret[idx])

    def _minibatch_step(self, obs, actions, old_logp, adv, ret) -> None:
        c = self.cfg
        adv = (adv - adv.mean()) / (adv.std() + 1e-8) if len(adv) > 1 else adv
        logits, values = self.net(obs)
        dist = torch.distributions.Categorical(logits=logits)
        ratio = torch.exp(dist.log_prob(actions) - old_logp)
        clipped = torch.clamp(ratio, 1.0 - c.clip_range, 1.0 + c.clip_range)
        policy_loss = -torch.min(ratio * adv, clipped * adv).mean()
        value_loss = (ret - values).pow(2).mean()
        loss = policy_loss + c.value_coef * value_loss - c.entropy_coef * dist.entropy().mean()
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), c.max_grad_norm)
        self.optimizer.step()

    def snapshot(self):
        return copy.deepcopy(self.net.state_dict())

    def restore(self, snapshot) -> None:
        self.net.load_state_dict(snapshot)

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"net": self.net.state_dict(), "mean": self.standardizer.mean,
                    "scale": self.standardizer.scale, "gamma": self.gamma}, path)

    def load(self, path) -> None:
        d = torch.load(path, weights_only=False)
        self.net.load_state_dict(d["net"])
        self.standardizer.mean, self.standardizer.scale = d["mean"], d["scale"]
