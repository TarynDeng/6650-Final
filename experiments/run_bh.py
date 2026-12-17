"""Run the beat-buy-and-hold study on one machine (``spark_bh.py`` runs it on a cluster).

    python experiments/run_bh.py --stage all --workers 8
    python experiments/run_bh.py --stage train --groups high --folds 2024 --algos dqn \\
        --seeds 0 --steps 20000 --workers 1          # a quick check

Stages: ``train`` (one job per group x fold x algorithm x seed; finished jobs
are skipped, so an interrupted run can be restarted), ``post`` (baselines and
seed ensembles), ``report`` (summary under ``<results>/summary``), or ``all``.
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.bh_data import config_for  # noqa: E402
from src.bh_jobs import GROUPS, is_done, make_jobs, run_job  # noqa: E402
from src.bh_post import post_process  # noqa: E402
from src.bh_report import write_report  # noqa: E402


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--stage", choices=["train", "post", "report", "all"], default="all")
    p.add_argument("--data-dir", default=str(ROOT / "data" / "bh"))
    p.add_argument("--results", default=str(ROOT / "results_bh"))
    p.add_argument("--groups", nargs="+", default=list(GROUPS))
    p.add_argument("--folds", nargs="+", type=int, default=None)
    p.add_argument("--algos", nargs="+", default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--decision-days", type=int, default=None,
                   help="agents pick a target every N trading days (default: BHEnvConfig)")
    return p.parse_args(argv)


def selection(args):
    cfg = config_for(args.data_dir)
    return (args.groups, args.folds or list(cfg.data.test_years), args.algos or list(cfg.train.algos),
            args.seeds or list(cfg.train.seeds))


def train(args) -> None:
    groups, folds, algos, seeds = selection(args)
    jobs = [j for j in make_jobs(args.data_dir, groups=groups, folds=folds, algos=algos, seeds=seeds,
                                 steps=args.steps, decision_days=args.decision_days)
            if not is_done(j, args.results)]
    print(f"{len(jobs)} jobs to run with {args.workers} workers")
    t0 = time.time()
    if args.workers <= 1:
        for i, job in enumerate(jobs, 1):
            print(f"[{i}/{len(jobs)}] {run_job(job, args.results)}  {time.time() - t0:.0f}s", flush=True)
        return
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(run_job, j, args.results) for j in jobs]
        for i, fut in enumerate(as_completed(futures), 1):
            print(f"[{i}/{len(jobs)}] {fut.result()}  {time.time() - t0:.0f}s", flush=True)


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.stage in ("train", "all"):
        train(args)
    if args.stage in ("post", "all"):
        groups, folds, algos, seeds = selection(args)
        post_process(args.results, args.data_dir, groups, folds, algos, seeds, args.decision_days)
    if args.stage in ("report", "all"):
        write_report(args.results)
        print(f"Summary: {Path(args.results) / 'summary' / 'summary.md'}")


if __name__ == "__main__":
    main()
