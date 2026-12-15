# Final-project extension: design and decisions

This document describes the experiments added after the December 2 presentation, following the team's "Final Project Extension" brief. It records every design decision, so that results can be checked against it. Results are in `results_ext/` (raw runs) and `results_ext/report/` (generated tables and figures); the [main README](../README.md#4-results) summarizes them, and the paper ([`paper/main.tex`](../paper/main.tex)) reports them.

The research focus is reinforcement learning; stock trading is the test environment. The extension asks three questions:

- **RQ1, learning performance.** How do Q-learning, SARSA, DQN and PPO compare in learning ability and stability, against the dual moving average and buy-and-hold?
- **RQ2, training diversity.** Does one model trained on many stocks do better on those stocks than one model per stock, at a controlled training budget?
- **RQ3, generalization.** Can that shared model trade stocks it has never seen, with no further training?

Nothing here assumes that RL beats simple rules, or that markets share a common pattern; the experiments test both.

## 0. Starting point and audit

The presented experiment (walk-forward, next-open fills, dual MA baseline) was run from code on a teammate's local branch that was never pushed (the deck cites commit 85ff87b); GitHub `main` held only the earlier single-split experiment, described in [`original_experiment.md`](original_experiment.md) (results in `results/`, untouched by everything below). The walk-forward experiment was therefore **rebuilt** from the deck's description (slide 19) and kept as experiment `pre`.

Acceptance check: buy-and-hold and the dual MA are deterministic, so they must reproduce the deck exactly. On AAPL, JPM and XOM, 2020-2025, the rebuild gives buy-and-hold +23.6% and dual MA +8.5% mean test return, 16.5 dual-MA trades and $167 of fees per year and 59.4% average exposure, all as on slides 11 and 16, and every stock-year's price change matches slide 5. The RL agents use the same settings as the deck. Q-learning (+13.6%) and SARSA (+5.1%) match it exactly; DQN (+5.2% vs +7.0%) and the two ensembles (equal-weight +15.6% vs +14.9%, weighted +12.5% vs +11.3%) differ by up to 2 points, as expected when neural-network training code is rewritten. The weighted ensemble gave one agent more than half the weight in 83 of 90 runs (deck: 84 of 90). The ranking of the methods is the same.

## 1. Stock universe (`experiments/sample_universe.py`, `src/universe.py`)

| Step | Decision |
|---|---|
| Member list | S&P 500 members on 2015-01-01 (start of the first training year), from the Wikipedia page "List of S&P 500 companies", revision 640147366 of 2014-12-29 (saved in `data/universe/sources/`). 502 members. |
| Cross-check | fja05680/sp500 historical components, 2014-12-24: 499 members. The 22 tickers found only in Wikipedia are companies that fja05680 lists under a later ticker (after a rename, or under the successor company after a merger), for example PCLN as BKNG and HCN as WELL. |
| Sectors | GICS sector as shown in that same revision, i.e. the classification of the time: 10 sectors (Real Estate was still part of Financials; Telecommunication Services had 6 members). |
| Draw | Members sorted by ticker within each sector, sectors in alphabetical order, shuffled with one `numpy.random.default_rng(42)` stream. |
| Acceptance | A candidate is accepted if Yahoo Finance has complete daily prices 2014-10-01 to 2025-12-31 (same checks as the original data) under its 2015 ticker, or under its later ticker after a pure rename (`TICKER_MAP`, e.g. HCN to WELL, CTL to LUMN). |
| Selection | The first 3 accepted stocks of each sector; the first 2 drawn are training stocks, the third is the unseen stock. The draw order is random, so this is a random assignment. |
| Result | 30 stocks, 20 training and 10 unseen, listed with every rejected candidate and its reason in `data/universe/universe.csv`. |

Not used to select: any return, volatility or trading result. The list was fixed before any strategy was run on these stocks.

**Limitations (stated, not fixed):**

- **Survivorship bias.** Yahoo Finance has no prices for companies that were acquired, merged or went bankrupt. 18 of the 48 candidates reached in the draw were rejected for this reason (for example Aetna, St Jude Medical, Precision Castparts, Hess). The sample is therefore conditioned on the company still trading in 2025. Survivors tend to have done better, which flatters buy-and-hold and any strategy that stays invested. A survivorship-free sample needs a delisted-price source (for example CRSP), which the team does not have.
- **Ticker reuse.** A delisted company's ticker can be reused by a new company (Spectra Energy's SE is now Sea Ltd). The full-coverage requirement rejects such cases (Sea's prices start in 2017), and the 30 selected stocks were checked by hand against their 2015 company names.
- **Sector source.** Wikipedia is not an official S&P/MSCI source; it is the only free record of the 2015 classification we found.
- **Three rejections may not be delistings.** AES, Comerica (CMA) and Cabot Oil & Gas (COG, now Coterra, CTRA) returned no Yahoo data on two tries in December 2026. Yahoo gives the same answer when a ticker has been removed after a later merger, which we could not verify. They are rejected by the same rule as the others.
- **Price check.** Every selected series was scanned for daily moves above 15% and opening gaps above 25%, and checked around known spin-offs (NiSource 2015, Biogen 2017, Danaher 2016 and 2023, AT&T 2022, Western Digital 2025). All are adjusted except Danaher on 2016-07-05 (Fortive spin-off), where Yahoo's series shows a +61% day that did not happen. Danaher is an unseen stock, so its 2016 prices are not used anywhere (unseen stocks enter only from the 2019 validation year on); it is kept and the error is noted here. The other large moves are real news days (for example Biogen's aducanumab announcements and the March 2020 crash).
- **Fewer than 33 stocks.** The 2015 classification had 10 sectors, not 11, so the sample has 30 stocks, not the 33 the brief anticipated. Following the brief, the count was not padded.

**Time range.** The range stays 2015-2025 (warm-up from October 2014). Extending it backwards would require a member list and sector classification from that earlier date, and fold 1 already trains on four years (2015-2018) that include the 2015-16 and late-2018 sell-offs; the six test years include a crash (2020), a bear market (2022) and strong rallies.

## 2. Temporal split (walk-forward)

Six expanding-window folds, as in the presentation: for test year T = 2020, ..., 2025, train on 2015 to T-2, validate on T-1, test on T. Each validation and test window starts with the last trading day of the previous year as its decision day, so the first order fills at the year's first open and the evaluation covers the full calendar year.

| Data | Used for |
|---|---|
| Training stocks, training years | Training; state bins (tabular) and feature scaling (DQN, PPO) |
| Training stocks, validation year | Ensemble weights (`pre`) and fixed-exposure targets. No hyperparameters are tuned and no checkpoint is selected. |
| Training stocks, test year | Seen-stock test (RQ1, RQ2) |
| Unseen stocks | Final generalization test only (RQ3). Never used for training, scaling, bins, targets or any choice. |

## 3. Algorithms

Q-learning, SARSA and DQN keep their settings (`src/config.py`). PPO (`src/ppo.py`) is added with common defaults, not tuned: a shared 64-64 tanh network with a policy head and a value head, rollouts of 2,048 steps, 10 epochs of minibatch 64, clip 0.2, GAE lambda 0.95, entropy 0.01, learning rate 3e-4. It shares the state (same four numbers, standardized like DQN), the 9 actions, the reward, the initial capital, fees, execution rule, training steps (100,000) and seeds (0-4). It explores by sampling its policy instead of epsilon-greedy; evaluation is greedy for every agent.

Exploration follows the budget: epsilon decays linearly over the first half of whatever number of steps a model gets. A 100,000-step model reaches 0.05 at step 50,000; the 2,000,000-step shared model (`exp2_total`) at step 1,000,000. So every model spends the same share of its training exploring. PPO's entropy bonus is the same at both budgets.

Timing (all experiments here): decide at day t's close using data up to that close; the order fills at day t+1's open; the portfolio is valued at day t+1's close. Reward `ln(V_{t+1}/V_t)` after fees.

## 4. Experiments (`src/ext_run.py`)

| Experiment | Training | Tested on | Jobs |
|---|---|---|---|
| `pre` | One agent per stock (AAPL, JPM, XOM), 4 algorithms; weighted and equal-weight ensembles of Q-learning, SARSA, DQN | Same stock | 3 x 6 folds x 5 seeds x 4 |
| `exp1` (Experiment 1) | One agent per training stock | Same stock, test year | 20 x 6 x 5 x 4 |
| `exp2_per_model` (Experiment 2) | One shared agent per algorithm on all 20 training stocks, 100,000 steps (same as one exp1 model) | Training stocks (seen) | 6 x 5 x 4 |
| `exp2_total` (Experiment 2) | Same, 2,000,000 steps (20 x 100,000: the total compute of exp1) | Training stocks (seen) | 6 x 5 x 4 |
| Experiment 3 | The exp2 models, frozen | Unseen stocks, test year | (same jobs) |

Multi-stock training (`src/multistock.py`): each episode picks one training stock and a random 252-day window of its training years, with fresh cash and no shares; stocks are drawn in shuffled cycles, so every stock gets the same number of episodes. Bins and scaling are fit on the pooled training rows of the 20 training stocks.

## 5. Baselines (`src/baselines.py`)

- **Dual MA (5/20):** action 4 when MA5 > MA20, 8 when below, 0 when equal.
- **Buy-and-hold:** all cash in at the first open, then hold.
- **Fixed exposure:** one baseline per RL algorithm and fold, holding that algorithm's mean share in stock on the validation year (training stocks only). Each day it picks the action whose resulting share is closest to the target, so it uses the same actions and fees. If an agent beats its fixed-exposure twin, its edge comes from timing, not from how much it held.

## 6. Metrics and statistics (`src/metrics.py`, `src/ext_stats.py`)

Per stock-year: cumulative return, Sharpe ratio (daily log returns, zero risk-free rate, annualized), maximum drawdown, annualized volatility, mean exposure, fees, turnover (traded value / mean portfolio value) and trades. RL: learning curves (greedy validation return every 5,000 steps; training-episode returns), seed spread, and results by market regime (up / sideways / down, by the stock's own price change, ±10%).

The unit of analysis is a stock-year after averaging the five seeds; seeds are never treated as independent samples. Confidence intervals resample whole test years (cluster bootstrap), because stocks in the same year move together. With six test years, these intervals are rough.

## 6b. Robustness to the trading fee (`src/ext_robust.py`)

The models are trained at a 0.1% fee. `--stage fees` reloads every finished model, without retraining, and evaluates its test year at fees of 0, 0.05, 0.1, 0.2 and 0.5%, together with buy-and-hold, the dual MA and the fixed-exposure baselines (targets unchanged). The report shows each method's mean return per fee and whether the RL agents beat their fixed-exposure twins at each fee. This measures how much the conclusions depend on the cost assumption, not how an agent trained at another fee would behave. Results by market regime (up, sideways, down) and, for the unseen stocks, by sector are part of the report as well.

## 7. Reproducing

`experiments/run_all_extension.sh` runs every stage below in order (the feature ablation, Section 8, is run separately). On 12 cores (10 workers) the core experiments take about 7 to 9 hours, mostly DQN (about 2 minutes per 100,000-step run).

```bash
python experiments/sample_universe.py                        # once; files are committed
python experiments/run_extension.py --exp pre  --stage train
python experiments/run_extension.py --exp pre  --stage baselines
python experiments/run_extension.py --exp pre  --stage ensembles
python experiments/run_extension.py --exp pre  --stage fixed
python experiments/run_extension.py --exp exp1 --stage train
python experiments/run_extension.py --exp exp1 --stage baselines   # all 30 stocks
python experiments/run_extension.py --exp exp1 --stage fixed
python experiments/run_extension.py --exp exp2 --budget per_model --stage train
python experiments/run_extension.py --exp exp2 --budget per_model --stage fixed
python experiments/run_extension.py --exp exp2 --budget total --stage train
python experiments/run_extension.py --exp exp2 --budget total --stage fixed
python experiments/run_extension.py --exp exp1 --stage fees                   # Section 6b
python experiments/run_extension.py --exp exp2 --budget per_model --stage fees
python experiments/run_extension.py --exp exp2 --budget total --stage fees
python experiments/run_extension.py --stage report
python paper/make_assets.py                                          # paper tables and figure
```

Training is resumable (finished jobs are skipped). Raw outputs per run are kept: `runs/` (metrics), `paths/` (daily values and actions) and the learning curves, packed into one `logs.csv.gz` per experiment by the report stage. Models are not committed. File formats: [`results_ext/README.md`](../results_ext/README.md).

## 8. Feature ablation, and what was not done

- **Feature ablation on the shared models.** The ablation (brief Section 6; `--features extended`, features and bins in `FeatureConfig`, `src/ext_config.py`, SPY and VIX in `data/market/`) was run for Experiment 1 only (`results_ext/exp1_extended/`, 2,400 runs, on a teammate's machine). The shared models (`exp2_per_model`, `exp2_total`) were not rerun with extended features. Q-learning and SARSA rerun here reproduce the teammate's runs exactly; DQN and PPO are reproducible on one machine but not across machines, so their paired differences also include run-to-run variation.
- Results from the teammate's Codex runs were not available and are not used; every number in the report comes from these runs.
