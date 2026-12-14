"""Ensembles of the walk-forward rebuild of the presented experiment (``pre``).

Same rules as the original ensembles (``src/ensemble.py``): for each stock,
fold and seed, the members are the Q-learning, SARSA and DQN agents trained
with that seed; the weighted vote uses a softmax (T = 0.05) of each member's
return in the fold's validation year, the equal-weight vote 1/3 each.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .ensemble import EnsemblePolicy, equal_weights, softmax_weights
from .ext_config import ExtensionConfig
from .ext_jobs import EXTENSIONS, build_agent, evaluate_policy, run_name, splits_for
from .ext_run import load_runs

MEMBERS = ("qlearning", "sarsa", "dqn")


def _members(name: str, ticker: str, fold: int, seed: int, raw_dir: str, results_dir: str, cfg):
    agents = []
    train = splits_for(ticker, fold, raw_dir)["train"]
    for algo in MEMBERS:
        agent, _ = build_agent(algo, train, cfg, seed)
        job = {"algo": algo, "train": [ticker], "fold": fold, "seed": seed}
        agent.load(Path(results_dir) / name / "models" / f"{run_name(job)}.{EXTENSIONS[algo]}")
        agents.append(agent)
    return agents


def run_ensembles(results_dir: str, raw_dir: str, name: str = "pre") -> pd.DataFrame:
    """Weighted and equal-weight ensembles on every (stock, fold, seed)."""
    cfg = ExtensionConfig()
    runs = load_runs(results_dir, name)
    val = runs[runs["split"] == "val"].set_index(["method", "eval_ticker", "fold", "seed"])
    rows, weights = [], []
    for (ticker, fold, seed), _ in runs.groupby(["eval_ticker", "fold", "seed"]):
        members = _members(name, ticker, int(fold), int(seed), raw_dir, results_dir, cfg)
        r_val = [val.loc[(a, ticker, fold, seed), "terminal_return"] for a in MEMBERS]
        for method, w in (("weighted_ens", softmax_weights(r_val, cfg.ensemble.temperature)),
                          ("equal_ens", equal_weights(len(MEMBERS)))):
            ens = EnsemblePolicy(members, w, cfg.ensemble.tie_break)
            r, _ = evaluate_policy(lambda *_, e=ens: e.act, [ticker], int(fold), raw_dir, cfg,
                                   {"exp": name, "method": method, "seed": int(seed),
                                    "train_set": ticker})
            rows += r
            weights.append({"method": method, "ticker": ticker, "fold": fold, "seed": seed,
                            **{f"val_{a}": x for a, x in zip(MEMBERS, r_val, strict=True)},
                            **{f"w_{a}": x for a, x in zip(MEMBERS, w, strict=True)},
                            "top_member": MEMBERS[int(w.argmax())], "top_weight": float(w.max())})
    df = pd.DataFrame(rows)
    df["seen"] = True
    out = Path(results_dir) / name
    df.to_csv(out / "ensembles.csv", index=False)
    pd.DataFrame(weights).to_csv(out / "ensemble_weights.csv", index=False)
    return df
