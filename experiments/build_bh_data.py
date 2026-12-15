"""Build the dataset of the beat-buy-and-hold study (see ``src/bh_build.py``).

    python experiments/build_bh_data.py --source crsp     # from data/crsp (fetch_wrds.py)
    python experiments/build_bh_data.py --source yahoo    # needs internet; survivors only
    python experiments/build_bh_data.py --source repo     # committed 2014-2025 files, smoke tests

The output folder (default ``data/bh``) is git-ignored. With CRSP data it is
licensed: do not commit it, share it only with WRDS users, never upload it to
AI tools.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.bh_build import from_crsp, from_repo, from_yahoo, write_dataset  # noqa: E402
from src.bh_config import BHDataConfig  # noqa: E402

# The repo's files start in October 2014, so the smoke-test dataset estimates
# beta on 2015-2016 and trains from 2017.
REPO_SETTINGS = {"beta_start": "2015-01-01", "beta_end": "2016-12-31", "beta_min_weeks": 90}
REPO_OVERRIDES = {"first_train_year": 2017, "test_years": [2023, 2024, 2025]}


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--source", choices=["crsp", "yahoo", "repo"], required=True)
    p.add_argument("--crsp-dir", default=str(ROOT / "data" / "crsp"))
    p.add_argument("--out", default=None, help="output folder (default data/bh, or data/bh_repo)")
    p.add_argument("--train-per-group", type=int, default=None)
    p.add_argument("--unseen-per-group", type=int, default=None)
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    cfg, overrides = BHDataConfig(), None
    if args.source == "repo":
        cfg, overrides = replace(cfg, **REPO_SETTINGS), REPO_OVERRIDES
    if args.train_per_group is not None:
        cfg = replace(cfg, train_per_group=args.train_per_group)
    if args.unseen_per_group is not None:
        cfg = replace(cfg, unseen_per_group=args.unseen_per_group)
    loaders = {"crsp": lambda: from_crsp(args.crsp_dir, cfg), "yahoo": lambda: from_yahoo(cfg),
               "repo": lambda: from_repo(str(ROOT))}
    prices, spy, vix, tickers = loaders[args.source]()
    out = args.out or str(ROOT / "data" / ("bh_repo" if args.source == "repo" else "bh"))
    universe = write_dataset(out, prices, spy, vix, tickers, cfg, args.source, overrides)
    print(universe.groupby(["group", "role"]).size().rename("stocks").to_string())
    print(f"\nWrote {out}. Beta groups: {Path(out) / 'universe_all.csv'}.")
    if args.source == "crsp":
        print("CRSP-derived files: keep them off GitHub and away from AI tools (WRDS terms).")


if __name__ == "__main__":
    main()
