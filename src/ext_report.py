"""Tables and figures of the walk-forward experiments (``--stage report``).

Reads every finished experiment under the results directory and writes
``report/*.csv``, ``report/figures/*.png`` and ``report/summary.md``.
Experiments that have not run yet are skipped.

* ``pre``: the presented experiment rebuilt (AAPL, JPM, XOM).
* RQ1 (``exp1``): stock-specific agents on the training stocks, against the
  dual MA, buy-and-hold and fixed-exposure baselines; by market regime.
* RQ2 (``exp1`` vs ``exp2_*``): one shared model against stock-specific ones,
  on the same training stocks and test years.
* RQ3 (``exp2_*`` on unseen stocks): zero-shot transfer against the same
  baselines on stocks that were never used for training or preprocessing.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .ext_jobs import ALGOS, _features
from .ext_stats import paired, regimes, stock_years, summary
from .universe import UNIVERSE_DIR, load_universe

BASELINES = ("buy_and_hold", "dual_ma")


def _read(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def load_exp(root: Path, name: str, baselines_from: str | None = None) -> pd.DataFrame | None:
    """All test/val rows of one experiment, with its baselines, ensembles and fixed exposure."""
    runs = sorted((root / name / "runs").glob("*.csv"))
    if not runs:
        return None
    parts = [pd.concat((pd.read_csv(f) for f in runs), ignore_index=True)]
    for extra in ("ensembles.csv", "fixed_exposure.csv"):
        parts.append(_read(root / name / extra))
    parts.append(_read(root / (baselines_from or name) / "baselines.csv"))
    df = pd.concat([p for p in parts if p is not None], ignore_index=True)
    df["seen"] = df["seen"].fillna(True).astype(bool) if "seen" in df else True
    return df


def pack_logs(root: Path, name: str) -> Path | None:
    """All per-run learning-curve logs of one experiment in one ``logs.csv.gz`` (the committed copy)."""
    files = sorted((root / name / "logs").glob("*.csv"))
    if not files:
        return None
    out = root / name / "logs.csv.gz"
    if out.exists() and out.stat().st_mtime >= max(f.stat().st_mtime for f in files):
        return out  # up to date; rewriting would only change the gzip header
    pd.concat((pd.read_csv(f) for f in files), ignore_index=True).to_csv(
        out, index=False, compression={"method": "gzip", "mtime": 0})
    return out


def load_logs(root: Path, name: str) -> pd.DataFrame | None:
    files = sorted((root / name / "logs").glob("*.csv"))
    if files:
        return pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    packed = root / name / "logs.csv.gz"
    return pd.read_csv(packed) if packed.exists() else None


def _pairs(sy: pd.DataFrame, pairs) -> pd.DataFrame:
    rows = []
    for a, b in pairs:
        if {a, b} <= set(sy["method"]):
            rows.append(paired(sy[sy["method"] == a], sy[sy["method"] == b], a, b))
    return pd.DataFrame(rows)


def baseline_pairs(methods) -> list:
    pairs = []
    for m in methods:
        pairs += [(m, "dual_ma"), (m, "buy_and_hold"), (m, f"fixed_{m}")]
    return pairs


def rq1(df: pd.DataFrame, tickers: list, out: Path) -> dict:
    sy = stock_years(df[df["eval_ticker"].isin(tickers)])
    algo_pairs = [("qlearning", "sarsa"), ("qlearning", "dqn"), ("dqn", "ppo"), ("qlearning", "ppo"),
                  ("sarsa", "ppo"), ("sarsa", "dqn")]
    tables = {"summary": summary(sy), "vs_baselines": _pairs(sy, baseline_pairs(ALGOS)),
              "algorithms": _pairs(sy, algo_pairs)}
    reg = regimes({t: _features(t, str(UNIVERSE_DIR)) for t in tickers}, sorted(sy["year"].unique()))
    tables["by_regime"] = summary(sy.merge(reg, on=["eval_ticker", "year"]), by=("regime", "method"))
    return tables


def rq2(exp1: pd.DataFrame, exp2: dict, tickers: list) -> dict:
    """Shared model (each budget) minus stock-specific model, per algorithm."""
    sy1 = stock_years(exp1[exp1["eval_ticker"].isin(tickers)])
    rows, twins, sums = [], [], [summary(sy1).assign(training="stock_specific")]
    for budget, df in exp2.items():
        sy2 = stock_years(df[df["eval_ticker"].isin(tickers)])  # training stocks only
        sums.append(summary(sy2).assign(training=f"shared_{budget}"))
        for algo in ALGOS:
            a, b = sy2[sy2["method"] == algo], sy1[sy1["method"] == algo]
            if len(a) and len(b):
                for metric in ("terminal_return", "sharpe", "seed_std"):
                    rows.append(paired(a, b, f"{algo} shared_{budget}", f"{algo} stock_specific",
                                       metric))
            fixed = sy2[sy2["method"] == f"fixed_{algo}"]
            if len(a) and len(fixed):
                twins.append({"training": f"shared_{budget}",
                              **paired(a, fixed, algo, f"fixed_{algo}")})
    return {"summary": pd.concat(sums, ignore_index=True), "shared_minus_specific": pd.DataFrame(rows),
            "shared_vs_fixed": pd.DataFrame(twins)}


def rq3(exp2: dict, train: list, unseen: list, sectors: dict) -> dict:
    """Shared models on unseen stocks (all baselines are evaluated there too)."""
    sums, pairs, gaps, by_sector = [], [], [], []
    for budget, df in exp2.items():
        sy_u = stock_years(df[df["eval_ticker"].isin(unseen)])
        sums.append(summary(sy_u).assign(training=f"shared_{budget}", stocks="unseen"))
        sec = sy_u.assign(sector=sy_u["eval_ticker"].map(sectors)).groupby(["sector", "method"])
        by_sector.append(sec["terminal_return"].mean().unstack().assign(training=f"shared_{budget}")
                         .reset_index())
        pairs.append(_pairs(sy_u, baseline_pairs(ALGOS)).assign(training=f"shared_{budget}"))
        sy_s = stock_years(df[df["eval_ticker"].isin(train) & df["method"].isin(ALGOS)])
        for algo in ALGOS:
            s, u = sy_s[sy_s["method"] == algo], sy_u[sy_u["method"] == algo]
            if len(s) and len(u):
                gaps.append({"training": f"shared_{budget}", "method": algo,
                             "seen_mean": s["terminal_return"].mean(),
                             "unseen_mean": u["terminal_return"].mean(),
                             "seen_sharpe": s["sharpe"].mean(), "unseen_sharpe": u["sharpe"].mean()})
    return {"summary": pd.concat(sums, ignore_index=True), "vs_baselines": pd.concat(pairs),
            "seen_vs_unseen": pd.DataFrame(gaps), "by_sector": pd.concat(by_sector, ignore_index=True)}


def fee_tables(root: Path, tickers_by_exp: dict) -> dict | None:
    """Mean test return per method at each fee, and RL wins against the fixed-exposure twin."""
    means, wins = [], []
    for name, tickers in tickers_by_exp.items():
        path = root / name / "fee_sensitivity.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        sy = stock_years(df[df["eval_ticker"].isin(tickers)], by=("fee",))
        means.append(sy.pivot_table(index="method", columns="fee", values="terminal_return")
                     .reset_index().assign(experiment=name))
        for fee, g in sy.groupby("fee"):
            for algo in ALGOS:
                a, b = g[g["method"] == algo], g[g["method"] == f"fixed_{algo}"]
                if len(a) and len(b):
                    wins.append({"experiment": name, "fee": fee,
                                 **paired(a, b, algo, f"fixed_{algo}")})
    if not means:
        return None
    return {"mean_return": pd.concat(means, ignore_index=True), "vs_fixed": pd.DataFrame(wins)}


def ablation(root: Path, train: list, unseen: list) -> dict | None:
    """Extended minus original features, per experiment, algorithm and stock group."""
    rows = []
    for base in ("exp1", "exp2_per_model", "exp2_total"):
        ext = load_exp(root, f"{base}_extended")
        orig = load_exp(root, base, baselines_from="exp1")
        if ext is None or orig is None:
            continue
        for group, tickers in (("seen", train), ("unseen", unseen)):
            sy_e = stock_years(ext[ext["eval_ticker"].isin(tickers)])
            sy_o = stock_years(orig[orig["eval_ticker"].isin(tickers)])
            for algo in ALGOS:
                e, o = sy_e[sy_e["method"] == algo], sy_o[sy_o["method"] == algo]
                if len(e) and len(o):
                    for metric in ("terminal_return", "sharpe"):
                        rows.append({"experiment": base, "stocks": group,
                                     **paired(e, o, f"{algo} extended", f"{algo} original", metric)})
    return {"extended_minus_original": pd.DataFrame(rows)} if rows else None


def _write(tables: dict, prefix: str, out: Path, lines: list) -> None:
    for name, t in tables.items():
        t.to_csv(out / f"{prefix}_{name}.csv", index=False)
        lines += [f"\n## {prefix}: {name}\n", t.round(4).to_markdown(index=False), ""]


def run_report(results_dir: str) -> None:
    root = Path(results_dir)
    out = root / "report"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    lines = ["# Walk-forward experiments: generated tables", ""]
    for d in sorted(p.name for p in root.iterdir() if (p / "logs").is_dir()):
        pack_logs(root, d)
    pre = load_exp(root, "pre")
    if pre is not None:
        sy = stock_years(pre)
        methods = sorted(set(sy["method"]) - set(BASELINES))
        _write({"summary": summary(sy), "vs_baselines": _pairs(sy, baseline_pairs(methods))},
               "pre", out, lines)
    exp1 = load_exp(root, "exp1")
    exp2 = {b: d for b in ("per_model", "total")
            if (d := load_exp(root, f"exp2_{b}", baselines_from="exp1")) is not None}
    if exp1 is not None:
        u = load_universe()
        sel = u[u["status"] == "selected"]
        train = sorted(sel.loc[sel["role"] == "train", "ticker"])
        unseen = sorted(sel.loc[sel["role"] == "unseen", "ticker"])
        _write(rq1(exp1, train, out), "rq1", out, lines)
        if exp2:
            _write(rq2(exp1, exp2, train), "rq2", out, lines)
            sectors = sel.set_index("ticker")["sector"].to_dict()
            _write(rq3(exp2, train, unseen, sectors), "rq3", out, lines)
        fees = fee_tables(root, {"exp1": train, **{f"exp2_{b}": unseen for b in exp2}})
        if fees is not None:
            _write(fees, "fees", out, lines)
        if (abl := ablation(root, train, unseen)) is not None:
            _write(abl, "ablation", out, lines)
        from .ext_plots import make_figures
        make_figures(root, exp1, exp2, train, unseen, out / "figures")
    (out / "summary.md").write_text("\n".join(lines))
    print(f"Wrote {out}")
