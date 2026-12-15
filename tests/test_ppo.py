"""PPO: advantages, truncation bootstrap, learning on a trivial problem, persistence."""

import numpy as np
import pandas as pd
import pytest

from src.deep_rl import Standardizer
from src.environment import TradingEnv
from src.ext_config import PPOConfig
from src.ppo import PPOAgent, gae_advantages
from src.training import train_agent
from tests.helpers import make_features


def test_gae_bootstraps_at_truncation_but_not_at_termination():
    r = [1.0, 1.0]
    adv_trunc, _ = gae_advantages(r, [0.0, 0.0], [0.0, 10.0], [False, False], [False, True], 0.9, 1.0)
    adv_term, _ = gae_advantages(r, [0.0, 0.0], [0.0, 10.0], [False, True], [False, True], 0.9, 1.0)
    assert adv_trunc[1] == pytest.approx(1.0 + 0.9 * 10.0)
    assert adv_term[1] == pytest.approx(1.0)
    assert adv_trunc[0] == pytest.approx(1.0 + 0.9 * adv_trunc[1])


def test_gae_does_not_leak_across_episode_ends():
    adv, _ = gae_advantages([0.0, 5.0], [0.0, 0.0], [1.0, 0.0], [False, False], [True, True], 1.0, 1.0)
    assert adv[0] == pytest.approx(1.0)  # bootstraps from its own next state only


def _agent(seed=0, **kw):
    f = make_features(300)
    return PPOAgent(Standardizer().fit(f), gamma=0.99, cfg=PPOConfig(rollout_len=64, minibatch_size=32,
                                                                     **kw), seed=seed), f


def test_ppo_runs_in_the_shared_training_loop_and_is_reproducible():
    returns = []
    for _ in range(2):
        agent, f = _agent(seed=3)
        log = train_agent(agent, TradingEnv(f, episode_len=60), total_steps=300, eps_start=0,
                          eps_end=0, eps_decay_frac=1, seed=3)
        returns.append(log["train_return"].dropna().to_numpy())
    np.testing.assert_allclose(returns[0], returns[1])


def test_ppo_learns_to_prefer_buying_in_a_rising_market():
    f = make_features(300)
    f["Close"] = 100 * np.exp(np.linspace(0, 1.5, len(f)))  # steady rise: holding stock pays
    agent = PPOAgent(Standardizer().fit(f), gamma=0.99,
                     cfg=PPOConfig(rollout_len=256, minibatch_size=64, lr=1e-3), seed=0)
    train_agent(agent, TradingEnv(f, episode_len=60), total_steps=6000, eps_start=0, eps_end=0,
                eps_decay_frac=1, seed=0)
    obs = np.append(f[["ret5", "ret20", "vol20"]].iloc[100].to_numpy(), 0.0).astype(np.float32)
    assert agent.act(obs, explore=False) in (1, 2, 3, 4)


def test_ppo_save_and_load_give_the_same_greedy_actions(tmp_path):
    agent, f = _agent()
    obs = np.append(f[["ret5", "ret20", "vol20"]].iloc[10].to_numpy(), 0.3).astype(np.float32)
    agent.save(tmp_path / "p.pt")
    other, _ = _agent(seed=9)
    other.load(tmp_path / "p.pt")
    assert other.act(obs, explore=False) == agent.act(obs, explore=False)


@pytest.mark.parametrize("algo", ["qlearning", "dqn", "ppo"])
def test_saved_models_reload_to_the_same_test_result(tmp_path, algo):
    from src.ext_jobs import run_job
    from src.ext_robust import fee_rows_for_run, finished_runs
    from src.universe import UNIVERSE_DIR

    job = {"exp": "exp1", "algo": algo, "train": ["BBY"], "eval": ["BBY"], "fold": 2023, "seed": 0,
           "steps": 600, "raw_dir": str(UNIVERSE_DIR), "features": "original"}
    name = run_job(job, str(tmp_path))
    runs = pd.read_csv(tmp_path / "exp1" / "runs" / f"{name}.csv")
    (run,) = finished_runs(runs)
    assert run["name"] == name
    (row,) = fee_rows_for_run(run, str(tmp_path), str(UNIVERSE_DIR), fees=(0.001,))
    original = runs.loc[runs["split"] == "test", "terminal_return"].item()
    assert row["terminal_return"] == pytest.approx(original, abs=1e-9)
