"""After training: baselines and seed ensembles of the beat-buy-and-hold study.

* ``buy_and_hold``: 100% in the stock from the first open, never trades.
* ``dual_ma``: 100% when MA5 > MA20, 0% when MA5 < MA20, unchanged when equal.
* ``ens_<algo>``: the seeds' models vote together. Each day the target is the
  mean of the seeds' greedy targets, rounded to the nearest allowed level, so
  the ensemble never trades on a small disagreement.
* ``fixed_ens_<algo>``: the ensemble's fixed-exposure twin.

These need no training, so they run on one machine after the jobs finish
(they read the saved models). Output: ``post/baselines.csv`` and
``post/ensembles.csv`` under the results folder.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .bh_config import BHConfig
from .bh_data import group_members, read_universe
from .bh_jobs import daily, evaluate, fixed_twin_rows, job_config, load_agent


def _group(data_dir: str, group: str):
    universe = read_universe(data_dir)
    train, unseen = group_members(universe, group)
    return train + unseen, dict(universe[["id", "role"]].itertuples(index=False))


def ma_policy(frame: pd.DataFrame):
    """Dual moving-average rule as a target policy over ``frame`` (one call per day)."""
    signal = frame["ma_signal"].to_numpy()
    state = {"i": 0, "target": 0.0}

    def policy(_obs):
        s = signal[state["i"]]
        state["i"] += 1
        if s != 0:
            state["target"] = 1.0 if s > 0 else 0.0
        return state["target"]

    return policy


def baseline_rows(group: str, fold: int, data_dir: str, cfg: BHConfig) -> list[dict]:
    ids, roles, cfg = *_group(data_dir, group), daily(cfg)
    labels = {"group": group, "seed": -1}
    rows = evaluate(lambda *_: (lambda _o: 1.0), ids, roles, fold, data_dir, cfg,
                    method="buy_and_hold", **labels)
    rows += evaluate(lambda _sid, _split, frame: ma_policy(frame), ids, roles, fold, data_dir, cfg,
                     method="dual_ma", **labels)
    return rows


def ensemble_policy(agents, targets):
    levels = np.asarray(targets, dtype=float)

    def policy(obs):
        mean = np.mean([levels[a.act(obs, explore=False)] for a in agents])
        return float(levels[np.argmin(np.abs(levels - mean))])

    return policy


def ensemble_rows(group: str, fold: int, algo: str, seeds, results_dir: str, data_dir: str,
                  cfg: BHConfig) -> list[dict]:
    paths = [Path(results_dir) / "models" / f"{algo}_{group}_f{fold}_s{s}.pt" for s in seeds]
    agents = [load_agent(p, cfg) for p in paths if p.exists()]
    if len(agents) < 2:
        return []
    ids, roles = _group(data_dir, group)
    labels = {"group": group, "seed": -1, "n_members": len(agents)}
    policy = ensemble_policy(agents, cfg.env.targets)
    rows = evaluate(lambda *_: policy, ids, roles, fold, data_dir, cfg, method=f"ens_{algo}", **labels)
    rows += fixed_twin_rows(rows, f"fixed_ens_{algo}", fold, data_dir, cfg, **labels)
    return rows


def post_process(results_dir: str, data_dir: str, groups, folds, algos, seeds,
                 decision_days: int | None = None) -> None:
    """Baselines (daily decisions) and seed ensembles (the agents' decision interval)."""
    cfg = job_config(data_dir, decision_days)
    out = Path(results_dir) / "post"
    out.mkdir(parents=True, exist_ok=True)
    base = [r for g in groups for f in folds for r in baseline_rows(g, f, data_dir, cfg)]
    pd.DataFrame(base).to_csv(out / "baselines.csv", index=False)
    ens = [r for g in groups for f in folds for a in algos
           for r in ensemble_rows(g, f, a, seeds, results_dir, data_dir, cfg)]
    pd.DataFrame(ens).to_csv(out / "ensembles.csv", index=False)
