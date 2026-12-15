"""Command-line entry point for the walk-forward experiments and the extension.

Usage::

    python experiments/run_extension.py --exp pre  --stage train      # AAPL/JPM/XOM rebuild
    python experiments/run_extension.py --exp pre  --stage baselines
    python experiments/run_extension.py --exp pre  --stage ensembles
    python experiments/run_extension.py --exp pre  --stage fixed
    python experiments/run_extension.py --exp exp1 --stage train      # stock-specific, new universe
    python experiments/run_extension.py --exp exp2 --budget per_model --stage train
    python experiments/run_extension.py --exp exp2 --budget total --stage train
    python experiments/run_extension.py --exp exp1 --stage fees       # robustness to the fee
    python experiments/run_extension.py --stage report                # tables and figures

``--seeds``, ``--folds``, ``--algos``, ``--steps`` and ``--tickers`` shrink a run
for smoke tests (defaults in ``src/ext_config.py``). Training is resumable:
finished jobs are skipped. Outputs go under ``--results-dir`` (default
``results_ext/``); the original results in ``results/`` are never touched.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import RAW_DIR  # noqa: E402
from src.ext_config import ExtensionConfig  # noqa: E402
from src.ext_jobs import ALGOS  # noqa: E402
from src.ext_run import exp_name, exp_tickers, make_jobs, run_baselines, run_fixed, run_jobs  # noqa: E402
from src.universe import UNIVERSE_DIR, load_universe  # noqa: E402

STAGES = ("train", "baselines", "fixed", "ensembles", "fees", "report")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--exp", choices=("pre", "exp1", "exp2"))
    p.add_argument("--budget", choices=("per_model", "total"), help="exp2 only")
    p.add_argument("--features", choices=("original", "extended"), default="original",
                   help="state features (extended = ablation, after the core runs)")
    p.add_argument("--stage", choices=STAGES, required=True)
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--folds", type=int, nargs="+", help="test years")
    p.add_argument("--algos", choices=ALGOS, nargs="+")
    p.add_argument("--steps", type=int)
    p.add_argument("--tickers", nargs="+", help="restrict the training stocks (smoke tests)")
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--results-dir", type=Path, default=ROOT / "results_ext")
    args = p.parse_args(argv)
    if args.stage != "report" and args.exp is None:
        p.error("--exp is required for this stage")
    if args.exp == "exp2" and args.budget is None:
        p.error("exp2 needs --budget per_model or --budget total")
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    cfg = ExtensionConfig()
    if args.stage == "report":
        from src.ext_report import run_report
        run_report(str(args.results_dir))
        return
    raw_dir = str(RAW_DIR if args.exp == "pre" else UNIVERSE_DIR)
    train, unseen = exp_tickers(args.exp, None if args.exp == "pre" else load_universe(), cfg)
    if args.tickers:
        train = [t for t in train if t in args.tickers]
        unseen = [t for t in unseen if t in args.tickers]
    folds = args.folds or list(cfg.walkforward.test_years)
    name = exp_name(args.exp, args.budget, args.features)
    if args.stage == "train":
        jobs = make_jobs(args.exp, train, unseen, raw_dir, cfg,
                         seeds=args.seeds if args.seeds is not None else list(cfg.train.seeds),
                         folds=folds, algos=args.algos or list(ALGOS),
                         steps=args.steps or cfg.train.total_env_steps, budget=args.budget,
                         features=args.features)
        print(f"{name}: {len(jobs)} jobs, {len(train)} training stocks, {len(unseen)} unseen")
        run_jobs(jobs, str(args.results_dir), args.workers)
    elif args.stage == "baselines":
        run_baselines(name, train + unseen, folds, raw_dir, str(args.results_dir), cfg)
    elif args.stage == "fixed":
        run_fixed(name, train + unseen, raw_dir, str(args.results_dir), cfg)
    elif args.stage == "ensembles":
        from src.ext_ensembles import run_ensembles
        run_ensembles(str(args.results_dir), raw_dir, name)
    elif args.stage == "fees":  # robustness: re-evaluate trained models at other fees
        from src.ext_robust import run_fee_sensitivity
        from src.ext_run import exposure_targets, load_runs
        runs = load_runs(str(args.results_dir), name)
        run_fee_sensitivity(name, runs, exposure_targets(runs), raw_dir, str(args.results_dir),
                            args.workers)


if __name__ == "__main__":
    main()
