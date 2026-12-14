"""Job lists and stages of the walk-forward experiments (see ``docs/extension.md``).

Experiments (each writes to its own folder under the results directory):
    pre     the presented experiment rebuilt walk-forward: AAPL, JPM, XOM,
            one agent per stock (plus PPO), ensembles of Q-learning, SARSA, DQN;
    exp1    stock-specific training on every training stock of the universe;
    exp2    one shared model per algorithm on all training stocks, tested on
            the training stocks (seen) and the unseen stocks (Experiment 3);
            ``budget`` "per_model" (same steps as one exp1 model) or "total"
            (steps x number of training stocks, the compute of exp1).

Stages: ``train`` (resumable; finished jobs are skipped), ``baselines``
(buy-and-hold and dual MA), ``fixed`` (fixed-exposure baselines, after
``train``), ``ensembles`` (pre only, after ``train``).
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from .baselines import dual_ma_policy, fixed_exposure_policy
from .evaluation import buy_and_hold_policy
from .ext_config import ExtensionConfig
from .ext_jobs import ALGOS, evaluate_policy, run_job

PRE_ALGOS = ALGOS  # the three presented agents plus PPO


def exp_tickers(exp: str, universe: pd.DataFrame | None, cfg: ExtensionConfig) -> tuple[list, list]:
    """(training stocks, unseen stocks) of an experiment."""
    if exp == "pre":
        return list(cfg.universe.pre_tickers), []
    if universe is None:
        raise ValueError("exp1/exp2 need the sampled universe (data/universe/universe.csv)")
    keep = universe[universe["status"] == "selected"]
    return (sorted(keep.loc[keep["role"] == "train", "ticker"]),
            sorted(keep.loc[keep["role"] == "unseen", "ticker"]))


def exp_name(exp: str, budget: str | None, features: str = "original") -> str:
    """Results folder: ``exp1``, ``exp2_per_model``, ...; ablation runs get a ``_<features>`` suffix."""
    name = f"exp2_{budget}" if exp == "exp2" else exp
    return name if features == "original" else f"{name}_{features}"


def make_jobs(exp: str, train: list, unseen: list, raw_dir: str, cfg: ExtensionConfig, *,
              seeds, folds, algos, steps: int, budget: str | None = None,
              features: str = "original") -> list[dict]:
    """One job per (algorithm, training set, fold, seed)."""
    name = exp_name(exp, budget, features)
    if exp == "exp2":
        total = steps * len(train) if budget == "total" else steps
        sets = [(train, train + unseen, total)]
    else:
        sets = [([t], [t], steps) for t in train]
    return [{"exp": name, "algo": a, "train": tr, "eval": ev, "fold": f, "seed": s, "steps": n,
             "raw_dir": raw_dir, "features": features}
            for tr, ev, n in sets for f in folds for s in seeds for a in algos]


def run_jobs(jobs: list[dict], results_dir: str, workers: int) -> None:
    """Run jobs in ``workers`` processes, longest first; print progress."""
    order = {"dqn": 0, "ppo": 1, "qlearning": 2, "sarsa": 3}
    jobs = sorted(jobs, key=lambda j: (order[j["algo"]], -j["steps"]))
    t0, done = time.time(), 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_job, j, results_dir) for j in jobs]
        for fut in as_completed(futures):
            name = fut.result()
            done += 1
            if done % 25 == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)} jobs  ({time.time() - t0:.0f}s)  last: {name}", flush=True)


def run_baselines(name: str, tickers: list, folds, raw_dir: str, results_dir: str,
                  cfg: ExtensionConfig) -> pd.DataFrame:
    """Buy-and-hold and dual MA on every stock's validation and test year."""
    rows = []
    for fold in folds:
        for method, make in (("buy_and_hold", lambda *_: buy_and_hold_policy()),
                             ("dual_ma", lambda t, s, w: dual_ma_policy(w["ma_signal"].to_numpy()))):
            r, _ = evaluate_policy(make, tickers, fold, raw_dir, cfg, {"exp": name, "method": method,
                                                                         "seed": -1})
            rows += r
    df = pd.DataFrame(rows)
    out = Path(results_dir) / name
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "baselines.csv", index=False)
    return df


def load_runs(results_dir: str, name: str) -> pd.DataFrame:
    files = sorted((Path(results_dir) / name / "runs").glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no finished runs in {Path(results_dir) / name}/runs")
    return pd.concat((pd.read_csv(f) for f in files), ignore_index=True)


def exposure_targets(runs: pd.DataFrame) -> pd.DataFrame:
    """Each algorithm's mean share in stock on the validation year, per fold.

    Only validation episodes of stocks the agents were trained on are used,
    so neither test years nor unseen stocks set the target.
    """
    val = runs[(runs["split"] == "val") & runs["seen"]]
    return val.groupby(["method", "fold"])["avg_position"].mean().rename("target").reset_index()


def run_fixed(name: str, tickers: list, raw_dir: str, results_dir: str, cfg: ExtensionConfig):
    """Fixed-exposure baselines matched to each algorithm's validation exposure."""
    targets = exposure_targets(load_runs(results_dir, name))
    rows = []
    for t in targets.itertuples():
        r, _ = evaluate_policy(lambda *_, x=t.target: fixed_exposure_policy(x), tickers, int(t.fold),
                               raw_dir, cfg, {"exp": name, "method": f"fixed_{t.method}",
                                              "seed": -1, "target": t.target}, splits=("test",))
        rows += r
    df = pd.DataFrame(rows)
    df.to_csv(Path(results_dir) / name / "fixed_exposure.csv", index=False)
    return df
