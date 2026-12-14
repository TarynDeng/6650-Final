"""One training run of the walk-forward experiments: build, train, save, evaluate.

A job is a plain dict, so it can be sent to a worker process::

    {"exp": "exp1", "algo": "dqn", "train": ["AAPL"], "eval": ["AAPL"],
     "fold": 2023, "seed": 0, "steps": 100000, "raw_dir": "data/universe"}

``train`` lists the stocks whose training years feed the agent (one stock in
Experiment 1, the whole training pool in Experiment 2); bins and scaling are
fit on those stocks' training rows only. ``eval`` lists the stocks the final
model is tested on, without any further learning: the training stocks, and in
Experiment 2 also the unseen stocks (Experiment 3).

Outputs, under ``<results>/<exp>/`` (``run`` = ``{algo}_{train}_f{fold}_s{seed}``):
    runs/<run>.csv      one row per (eval stock, split): return and metrics;
    paths/<run>.csv.gz  daily portfolio value, position and action;
    logs/<run>.csv      the training log (episode returns, validation checks);
    models/<run>.<ext>  the final model.
``runs/<run>.csv`` is written last, so a job whose file exists is complete.
"""

from __future__ import annotations

import time
from functools import lru_cache
from pathlib import Path

import pandas as pd

from .deep_rl import DQNAgent, Standardizer
from .environment import TradingEnv
from .evaluation import result_row, run_policy
from .ext_config import ExtensionConfig
from .metrics import episode_metrics
from .multistock import MultiStockEnv
from .ppo import PPOAgent
from .tabular_rl import QLearningAgent, SarsaAgent, StateDiscretizer
from .training import train_agent
from .walkforward import fold_splits, load_features, pooled

ALGOS = ("qlearning", "sarsa", "dqn", "ppo")
EXTENSIONS = {"qlearning": "pkl", "sarsa": "pkl", "dqn": "pt", "ppo": "pt"}


def run_name(job: dict) -> str:
    train = job["train"][0] if len(job["train"]) == 1 else f"pool{len(job['train'])}"
    return f"{job['algo']}_{train}_f{job['fold']}_s{job['seed']}"


@lru_cache(maxsize=256)
def _features(ticker: str, raw_dir: str) -> pd.DataFrame:
    cfg = ExtensionConfig()
    return load_features(ticker, Path(raw_dir), cfg.walkforward, cfg.baselines)


def splits_for(ticker: str, fold: int, raw_dir: str) -> dict:
    return fold_splits(_features(ticker, raw_dir), fold, ExtensionConfig().walkforward)


def build_agent(algo: str, train_rows: pd.DataFrame, cfg: ExtensionConfig, seed: int):
    """Agent with preprocessing fit on ``train_rows``; returns (agent, epsilon schedule)."""
    gamma = cfg.train.gamma
    if algo in ("qlearning", "sarsa"):
        t = cfg.tabular
        disc = StateDiscretizer(t.n_bins, t.n_position_levels).fit(train_rows)
        cls = QLearningAgent if algo == "qlearning" else SarsaAgent
        return cls(disc, gamma=gamma, cfg=t, seed=seed), (t.epsilon_start, t.epsilon_end,
                                                          t.epsilon_decay_frac)
    scaler = Standardizer().fit(train_rows)
    if algo == "dqn":
        d = cfg.dqn
        return DQNAgent(scaler, gamma=gamma, cfg=d, seed=seed), (d.epsilon_start, d.epsilon_end,
                                                                 d.epsilon_decay_frac)
    if algo == "ppo":
        return PPOAgent(scaler, gamma=gamma, cfg=cfg.ppo, seed=seed), (0.0, 0.0, 1.0)
    raise ValueError(f"unknown algorithm {algo}")


def _train_env(job: dict, cfg: ExtensionConfig):
    frames = {t: splits_for(t, job["fold"], job["raw_dir"])["train"] for t in job["train"]}
    if len(frames) == 1:
        return TradingEnv(next(iter(frames.values())), cfg.env, episode_len=cfg.env.train_episode_len)
    return MultiStockEnv(frames, cfg.env, episode_len=cfg.env.train_episode_len)


def evaluate_policy(make_policy, tickers, fold: int, raw_dir: str, cfg: ExtensionConfig,
                    labels: dict, splits=("val", "test")):
    """Run ``make_policy()`` on each stock's validation and test year of ``fold``.

    ``make_policy(ticker, split, window)`` returns a fresh policy. Returns
    (rows, daily paths).
    """
    rows, paths = [], []
    for ticker in tickers:
        sp = splits_for(ticker, fold, raw_dir)
        for split in splits:
            res = run_policy(TradingEnv(sp[split], cfg.env), make_policy(ticker, split, sp[split]))
            rows.append(result_row(res, **labels, eval_ticker=ticker, split=split, fold=fold,
                                   year=fold if split == "test" else fold - 1, **episode_metrics(res)))
            paths.append(pd.DataFrame({"date": res["dates"][1:], "value": res["values"][1:],
                                       "action": res["actions"], "eval_ticker": ticker,
                                       "split": split}))
    return rows, paths


def run_job(job: dict, results_dir: str) -> str:
    """Train and evaluate one job unless its output already exists. Returns its name."""
    import torch

    torch.set_num_threads(1)
    cfg = ExtensionConfig()
    name, out = run_name(job), Path(results_dir) / job["exp"]
    if (out / "runs" / f"{name}.csv").exists():
        return name
    for sub in ("runs", "paths", "logs", "models"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    rows = pooled(splits_for(t, job["fold"], job["raw_dir"])["train"] for t in job["train"])
    agent, eps = build_agent(job["algo"], rows, cfg, job["seed"])
    t0 = time.time()
    val_env = None
    if len(job["train"]) == 1:  # validation checks are monitoring only
        val_env = TradingEnv(splits_for(job["train"][0], job["fold"], job["raw_dir"])["val"], cfg.env)
    log = train_agent(agent, _train_env(job, cfg), total_steps=job["steps"], eps_start=eps[0],
                      eps_end=eps[1], eps_decay_frac=eps[2], seed=job["seed"], val_env=val_env,
                      eval_every=cfg.train.eval_every, run_name=name)
    log.to_csv(out / "logs" / f"{name}.csv", index=False)
    agent.save(out / "models" / f"{name}.{EXTENSIONS[job['algo']]}")
    labels = {"exp": job["exp"], "method": job["algo"], "train_set": "+".join(job["train"]),
              "n_train": len(job["train"]), "seed": job["seed"], "steps": job["steps"],
              "train_seconds": round(time.time() - t0, 1)}
    res, paths = evaluate_policy(lambda *_: (lambda o: agent.act(o, explore=False)), job["eval"],
                                 job["fold"], job["raw_dir"], cfg, labels)
    df = pd.DataFrame(res)
    df["seen"] = df["eval_ticker"].isin(job["train"])
    pd.concat(paths).to_csv(out / "paths" / f"{name}.csv.gz", index=False)
    tmp = out / "runs" / f"{name}.csv.tmp"
    df.to_csv(tmp, index=False)
    tmp.rename(out / "runs" / f"{name}.csv")
    return name
