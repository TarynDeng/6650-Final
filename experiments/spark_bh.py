"""Run the beat-buy-and-hold study on a Spark cluster (``cluster/`` scripts).

On the master, after ``./cluster.sh start`` and ``./cluster.sh sync``::

    spark-submit --master spark://<master private IP>:7077 experiments/spark_bh.py \\
        --data-dir ~/6650-Final/data/bh --results ~/6650-Final/results_bh

Each training job runs as its own one-task Spark job; up to one job per worker
core runs at a time. A finished job's results are written on the master as
soon as it returns, and finished jobs are skipped on a rerun, so a run cut off
by the end of a Learner Lab session continues where it stopped. The code is
shipped to the workers with the job (a zip of ``src``); the data folder must
exist at the same path on every worker (``./cluster.sh sync`` copies it).
After training, the baselines, ensembles and summary run on the master.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.bh_jobs import execute_job, is_done, make_jobs, save_payload  # noqa: E402
from src.bh_post import post_process  # noqa: E402
from src.bh_report import write_report  # noqa: E402

sys.path.insert(0, str(ROOT / "experiments"))
from run_bh import parse_args as local_args  # noqa: E402
from run_bh import selection  # noqa: E402


def parse_args(argv=None) -> argparse.Namespace:
    args = local_args(argv)
    args.data_dir = str(Path(args.data_dir).expanduser().resolve())
    args.results = str(Path(args.results).expanduser().resolve())
    return args


def spark_context():
    from pyspark.sql import SparkSession

    spark = (SparkSession.builder.appName("beat-buy-and-hold")
             .config("spark.task.cpus", "1")
             .config("spark.task.maxFailures", "3")
             .config("spark.scheduler.mode", "FAIR")
             .config("spark.executorEnv.OMP_NUM_THREADS", "1")
             .config("spark.python.worker.reuse", "true")
             .getOrCreate())
    sc = spark.sparkContext
    tmp = Path(tempfile.mkdtemp())
    archive = shutil.make_archive(str(tmp / "bh_src"), "zip", root_dir=ROOT, base_dir="src")
    sc.addPyFile(archive)
    return spark, sc


def wait_for_executors(sc, seconds: int = 30) -> int:
    """Worker cores once the executors have registered (the count settles after a few seconds)."""
    slots, waited = sc.defaultParallelism, 0
    while waited < seconds:
        time.sleep(3)
        waited += 3
        if sc.defaultParallelism == slots and waited >= 9:
            break
        slots = sc.defaultParallelism
    return max(slots, 1)


def run_one(sc, job: dict) -> dict:
    return sc.parallelize([job], 1).map(execute_job).collect()[0]


def train(args, sc) -> None:
    groups, folds, algos, seeds = selection(args)
    jobs = [j for j in make_jobs(args.data_dir, groups=groups, folds=folds, algos=algos, seeds=seeds,
                                 steps=args.steps, decision_days=args.decision_days)
            if not is_done(j, args.results)]
    slots = wait_for_executors(sc)
    print(f"{len(jobs)} jobs to run on {slots} worker cores", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=slots) as pool:
        futures = {pool.submit(run_one, sc, j): j for j in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            payload = fut.result()
            save_payload(payload, args.results)
            note = f"  ({payload['note']})" if payload.get("note") else ""
            print(f"[{i}/{len(jobs)}] {payload['name']}{note}  {time.time() - t0:.0f}s", flush=True)


def main(argv=None) -> None:
    args = parse_args(argv)
    spark, sc = spark_context()
    try:
        if args.stage in ("train", "all"):
            train(args, sc)
    finally:
        spark.stop()
    if args.stage in ("post", "all"):
        groups, folds, algos, seeds = selection(args)
        post_process(args.results, args.data_dir, groups, folds, algos, seeds, args.decision_days)
    if args.stage in ("report", "all"):
        write_report(args.results)
        print(f"Summary: {Path(args.results) / 'summary' / 'summary.md'}")


if __name__ == "__main__":
    main()
