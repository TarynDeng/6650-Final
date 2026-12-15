"""Robustness: the trained models and the baselines at other trading fees.

The models were trained with a 0.1% fee and are **not** retrained: every
finished run's saved model is re-evaluated, greedily, on its test year at each
fee in ``FEES``, and so are buy-and-hold, the dual MA and the fixed-exposure
baselines (whose targets stay those of the 0.1% runs). This asks how much the
conclusions depend on the cost assumption, not how agents would adapt to it.

Output: ``<results_dir>/<exp>/fee_sensitivity.csv``, one row per method,
stock, test year, seed and fee (same columns as ``runs/``, plus ``fee``).
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import pandas as pd

from .baselines import dual_ma_policy, fixed_exposure_policy
from .evaluation import buy_and_hold_policy
from .ext_config import ExtensionConfig
from .ext_jobs import EXTENSIONS, build_agent, evaluate_policy, run_name, splits_for
from .walkforward import pooled

FEES = (0.0, 0.0005, 0.001, 0.002, 0.005)


def with_fee(cfg: ExtensionConfig, fee: float) -> ExtensionConfig:
    return replace(cfg, env=replace(cfg.env, fee_rate=fee))


def load_trained(run: dict, results_dir: str, raw_dir: str, cfg: ExtensionConfig):
    """Rebuild a finished run's agent and load its saved weights or table."""
    train = run["train_set"].split("+")
    rows = pooled(splits_for(t, run["fold"], raw_dir)["train"] for t in train)
    agent, _ = build_agent(run["method"], rows, cfg, int(run["seed"]))
    agent.load(Path(results_dir) / run["exp"] / "models" / f"{run['name']}.{EXTENSIONS[run['method']]}")
    return agent


def fee_rows_for_run(run: dict, results_dir: str, raw_dir: str, fees=FEES) -> list[dict]:
    """Test-year rows of one trained model at every fee."""
    import torch

    torch.set_num_threads(1)
    cfg = ExtensionConfig()
    agent = load_trained(run, results_dir, raw_dir, cfg)
    labels = {k: run[k] for k in ("exp", "method", "train_set", "seed")}
    rows = []
    for fee in fees:
        r, _ = evaluate_policy(lambda *_: (lambda o: agent.act(o, explore=False)), run["eval"],
                               run["fold"], raw_dir, with_fee(cfg, fee), {**labels, "fee": fee},
                               splits=("test",))
        rows += r
    return rows


def baseline_fee_rows(name: str, tickers: list, folds, targets: pd.DataFrame, raw_dir: str,
                      fees=FEES) -> list[dict]:
    """Buy-and-hold, dual MA and fixed exposure on every stock's test year at every fee."""
    cfg, rows = ExtensionConfig(), []
    for fee in fees:
        c = with_fee(cfg, fee)
        for fold in folds:
            makers = [("buy_and_hold", lambda *_: buy_and_hold_policy()),
                      ("dual_ma", lambda t, s, w: dual_ma_policy(w["ma_signal"].to_numpy()))]
            makers += [(f"fixed_{t.method}", lambda *_, x=t.target: fixed_exposure_policy(x))
                       for t in targets[targets["fold"] == fold].itertuples()]
            for method, make in makers:
                r, _ = evaluate_policy(make, tickers, fold, raw_dir, c,
                                       {"exp": name, "method": method, "seed": -1, "fee": fee},
                                       splits=("test",))
                rows += r
    return rows


def finished_runs(runs: pd.DataFrame) -> list[dict]:
    """One entry per trained model, with the stocks it was evaluated on."""
    test = runs[runs["split"] == "test"]
    out = []
    for (exp, method, train_set, fold, seed, features), g in test.groupby(
            ["exp", "method", "train_set", "fold", "seed", "features"]):
        job = {"algo": method, "train": train_set.split("+"), "fold": int(fold), "seed": int(seed),
               "features": features}
        out.append({"exp": exp, "method": method, "train_set": train_set, "fold": int(fold),
                    "seed": int(seed), "eval": sorted(g["eval_ticker"].unique()),
                    "name": run_name(job)})
    return out


def run_fee_sensitivity(name: str, runs: pd.DataFrame, targets: pd.DataFrame, raw_dir: str,
                        results_dir: str, workers: int) -> pd.DataFrame:
    """Re-evaluate every model of experiment ``name`` and its baselines at each fee."""
    jobs = finished_runs(runs)
    tickers = sorted(runs["eval_ticker"].unique())
    folds = [int(f) for f in sorted(runs["fold"].unique())]
    rows, t0 = baseline_fee_rows(name, tickers, folds, targets, raw_dir), time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fee_rows_for_run, j, results_dir, raw_dir) for j in jobs]
        for i, fut in enumerate(as_completed(futures), 1):
            rows += fut.result()
            if i % 200 == 0 or i == len(futures):
                print(f"  {i}/{len(futures)} models  ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(Path(results_dir) / name / "fee_sensitivity.csv", index=False)
    return df
