"""Rule-based baselines that trade through the same environment as the agents.

Each function returns a fresh ``policy(obs) -> action`` for one evaluation
episode, so baselines pay the same fees and fill at the same prices.

* Buy-and-hold: ``evaluation.buy_and_hold_policy`` (action 4, then 0).
* Dual moving average: action 4 when MA5 > MA20, 8 when below, 0 when equal,
  using the signal at each decision day's close.
* Fixed exposure: keeps the share of the portfolio in stock near a target,
  choosing each day the action whose resulting share is closest to it.
"""

from __future__ import annotations

import numpy as np

from .environment import ACTIONS

POSITION = -1  # index of the position fraction in the observation


def dual_ma_policy(signal):
    """``signal[k]`` is sign(MA5 - MA20) at the k-th decision day of the episode."""
    signal = np.asarray(signal, dtype=int)
    state = {"k": 0}

    def policy(obs):
        s = signal[state["k"]]
        state["k"] += 1
        return 4 if s > 0 else 8 if s < 0 else 0

    return policy


def share_after(position: float, action: int) -> float:
    """Approximate share in stock after ``action`` (fees and price moves ignored)."""
    side, frac = ACTIONS[action]
    if side == "buy":
        return position + frac * (1.0 - position)
    if side == "sell":
        return position * (1.0 - frac)
    return position


def fixed_exposure_policy(target: float):
    """Hold about ``target`` of the portfolio in stock (Hold wins ties)."""
    if not 0.0 <= target <= 1.0:
        raise ValueError("target must be between 0 and 1")

    def policy(obs):
        pos = float(obs[POSITION])
        gaps = [abs(share_after(pos, a) - target) for a in ACTIONS]
        return int(np.argmin(gaps))  # the first minimum is action 0 (Hold) on ties

    return policy
