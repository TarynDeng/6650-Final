"""Jobs of the beat-buy-and-hold study.

A training job is a plain dict, so a process pool or a Spark worker can run it::

    {"group": "high", "fold": 2023, "algo": "dqn", "seed": 0, "steps": 1000000,
     "data_dir": "data/bh"}

``execute_job`` trains one shared model on the group's training stocks
(training years of the fold) and tests it, with no further learning, on every
stock of the group: the training stocks ("train", unseen years) and the
"unseen" stocks (zero-shot). It also runs the agent's fixed-exposure twin,
which holds the agent's average validation-year share of that stock from the
first day of the test year and never trades again. The job returns plain
data (rows, log, model bytes), so the caller decides where to write it.

Rows have one stock-window each: ``terminal_return``, the stock's own
``stock_return`` over the same window, and ``excess_log`` =
``ln(1 + terminal_return) - ln(1 + stock_return)``. Buy-and-hold itself is a
row too (``baseline_rows``), so "beats buy-and-hold" is checked against a
strategy that paid the same entry fee.
"""

from __future__ import annotations

import io
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .bh_config import BHConfig
from .bh_data import config_for, fold_windows, group_members, read_universe, stock_features
from .bh_dqn import NStepDQNAgent
from .bh_env import MultiTargetEnv, TargetEnv, rollout
from .bh_features import BHStandardizer
from .metrics import max_drawdown, sharpe_ratio
from .ppo import PPOAgent
from .training import train_agent

ALGOS = ("dqn", "ppo")
GROUPS = ("low", "high")


def make_jobs(data_dir: str, cfg: BHConfig | None = None, groups=GROUPS, folds=None, algos=None,
              seeds=None, steps: int | None = None, decision_days: int | None = None) -> list[dict]:
    cfg = cfg or config_for(data_dir)
    return [{"group": g, "fold": f, "algo": a, "seed": s, "steps": steps or cfg.train.steps,
             "data_dir": data_dir, "decision_days": decision_days or cfg.env.decision_days}
            for g in groups for f in (folds or cfg.data.test_years)
            for a in (algos or cfg.train.algos) for s in (seeds or cfg.train.seeds)]


def job_config(data_dir: str, decision_days: int | None = None) -> BHConfig:
    """The dataset's config, with the agents' decision interval if one is given."""
    cfg = config_for(data_dir)
    return cfg if decision_days is None else replace(cfg, env=replace(cfg.env, decision_days=decision_days))


def daily(cfg: BHConfig) -> BHConfig:
    """The same config with daily decisions (baselines and fixed-exposure twins)."""
    return replace(cfg, env=replace(cfg.env, decision_days=1))


def run_name(job: dict) -> str:
    return f"{job['algo']}_{job['group']}_f{job['fold']}_s{job['seed']}"


def is_done(job: dict, results_dir: str) -> bool:
    return (Path(results_dir) / "runs" / f"{run_name(job)}.csv").exists()


def new_agent(algo: str, scaler: BHStandardizer, cfg: BHConfig, seed: int):
    n = len(cfg.env.targets)
    if algo == "dqn":
        return NStepDQNAgent(scaler, gamma=cfg.train.gamma, cfg=cfg.dqn, seed=seed, n_actions=n)
    if algo == "ppo":
        return PPOAgent(scaler, gamma=cfg.train.gamma, cfg=cfg.ppo, seed=seed, n_actions=n)
    raise ValueError(f"unknown algorithm {algo}")


def _windows(data_dir: str, stock_id: str, fold: int, cfg: BHConfig) -> dict:
    return fold_windows(stock_features(data_dir, stock_id), fold, cfg.data.first_train_year)


def _row(res: dict, frame: pd.DataFrame, **labels) -> dict:
    stock = float(frame["Close"].iloc[-1] / frame["Close"].iloc[0] - 1.0)
    ret = res["terminal_return"]
    return {**labels, "terminal_return": ret, "stock_return": stock,
            "excess_log": float(np.log1p(ret) - np.log1p(stock)), "avg_position": res["avg_position"],
            "n_trades": res["n_trades"], "total_fees": res["total_fees"],
            "sharpe": sharpe_ratio(res["values"]), "max_drawdown": max_drawdown(res["values"]),
            "n_days": len(frame) - 1, "delisted": res["delisted"]}


def evaluate(make_policy, ids: list[str], roles: dict, fold: int, data_dir: str, cfg: BHConfig,
             splits=("val", "test"), **labels) -> list[dict]:
    """Run ``make_policy(stock_id, split, frame)`` on each stock's windows of ``fold``."""
    rows = []
    for sid in ids:
        w = _windows(data_dir, sid, fold, cfg)
        for split in splits:
            frame = w[split]
            if frame is None or len(frame) < 2:
                continue
            res = rollout(TargetEnv(frame, cfg.features, cfg.env), make_policy(sid, split, frame))
            rows.append(_row(res, frame, **labels, stock=sid, role=roles[sid], fold=fold, split=split,
                             year=fold if split == "test" else fold - 1))
    return rows


def fixed_twin_rows(agent_rows: list[dict], method: str, fold: int, data_dir: str, cfg: BHConfig,
                    **labels) -> list[dict]:
    """Hold the agent's validation-year average share of each stock through the test year."""
    val = {r["stock"]: r["avg_position"] for r in agent_rows if r["split"] == "val"}
    roles = {r["stock"]: r["role"] for r in agent_rows}
    ids = [s for s in val if s in roles]
    return evaluate(lambda sid, *_: (lambda _o, t=val[sid]: t), ids, roles, fold, data_dir, daily(cfg),
                    splits=("test",), method=method, **labels)


def _model_bytes(agent, algo: str, cfg: BHConfig) -> bytes:
    import torch

    buf = io.BytesIO()
    torch.save({"algo": algo, "state": agent.snapshot(), "mean": agent.standardizer.mean,
                "scale": agent.standardizer.scale, "features": list(cfg.features)}, buf)
    return buf.getvalue()


def load_agent(path, cfg: BHConfig):
    import torch

    d = torch.load(path, weights_only=False)
    scaler = BHStandardizer(d["features"])
    scaler.mean, scaler.scale = d["mean"], d["scale"]
    agent = new_agent(d["algo"], scaler, cfg, seed=0)
    agent.restore(d["state"])
    return agent


def execute_job(job: dict) -> dict:
    """Train and test one shared model; returns rows, training log and model bytes."""
    import torch

    torch.set_num_threads(1)
    cfg, name, t0 = job_config(job["data_dir"], job.get("decision_days")), run_name(job), time.time()
    universe = read_universe(job["data_dir"])
    train_ids, unseen_ids = group_members(universe, job["group"])
    windows = {s: _windows(job["data_dir"], s, job["fold"], cfg)["train"] for s in train_ids}
    frames = {s: w for s, w in windows.items() if w is not None}
    if not frames:
        return {"name": name, "rows": [], "log": [], "model": None, "note": "no training stock"}
    scaler = BHStandardizer(list(cfg.features)).fit(pd.concat(frames.values()))
    agent = new_agent(job["algo"], scaler, cfg, job["seed"])
    eps = (cfg.dqn.epsilon_start, cfg.dqn.epsilon_end, cfg.dqn.epsilon_decay_frac) \
        if job["algo"] == "dqn" else (0.0, 0.0, 1.0)
    env = MultiTargetEnv(frames, cfg.features, cfg.env, cfg.env.episode_len)
    log = train_agent(agent, env, total_steps=job["steps"], eps_start=eps[0], eps_end=eps[1],
                      eps_decay_frac=eps[2], seed=job["seed"], run_name=name)
    targets = cfg.env.targets
    labels = {"group": job["group"], "seed": job["seed"], "steps": job["steps"],
              "decision_days": cfg.env.decision_days,
              "n_train_stocks": len(frames), "train_seconds": round(time.time() - t0, 1)}
    roles = dict(universe[["id", "role"]].itertuples(index=False))
    rows = evaluate(lambda *_: (lambda o: targets[agent.act(o, explore=False)]), train_ids + unseen_ids,
                    roles, job["fold"], job["data_dir"], cfg, method=job["algo"], **labels)
    rows += fixed_twin_rows(rows, f"fixed_{job['algo']}", job["fold"], job["data_dir"], cfg, **labels)
    return {"name": name, "rows": rows, "log": log.to_dict("records"),
            "model": _model_bytes(agent, job["algo"], cfg), "note": ""}


def save_payload(payload: dict, results_dir: str) -> None:
    """Write a job's outputs; ``runs/<name>.csv`` is written last as the completion mark."""
    out = Path(results_dir)
    for sub in ("runs", "logs", "models"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    name = payload["name"]
    pd.DataFrame(payload["log"]).to_csv(out / "logs" / f"{name}.csv", index=False)
    if payload["model"] is not None:
        (out / "models" / f"{name}.pt").write_bytes(payload["model"])
    tmp = out / "runs" / f"{name}.csv.tmp"
    pd.DataFrame(payload["rows"]).to_csv(tmp, index=False)
    tmp.rename(out / "runs" / f"{name}.csv")


def run_job(job: dict, results_dir: str) -> str:
    """Execute and save one job unless it is already done (for local process pools)."""
    if not is_done(job, results_dir):
        save_payload(execute_job(job), results_dir)
    return run_name(job)
