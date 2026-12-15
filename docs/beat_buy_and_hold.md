# Beat buy-and-hold: design

Question: can an RL agent end a test year with more money than buying and holding the same stock, and does the answer differ between low-beta and high-beta stocks?

The earlier experiments (`results_ext/`) found that no algorithm beat buy-and-hold and that every one trailed a fixed-exposure portfolio holding its average share of stock. This study changes the parts most likely to blame, fixed before any results, and tests on the same years (2020-2025).

## What changes

| Part | Before | Now | Why |
| --- | --- | --- | --- |
| Data | 30 stocks of the 2015 S&P 500, 2015-2025, Yahoo | stocks of the S&P 500 on 2008-01-02, prices 2004-2025; CRSP keeps later-delisted stocks | every fold trains on the 2008 crisis; no survivorship bias with CRSP |
| Groups | GICS sectors | beta < 0.8 ("low") and >= 0.8 ("high"), weekly returns vs SPY in 2005-2007 | high-beta stocks fall further in bad years, so there is more to gain by stepping aside |
| Actions | 9 trade sizes (buy or sell 25-100%), every day | 3 target shares of the portfolio in stock: 0%, 50%, 100%, chosen once a week | a target needs no arithmetic on the current position, and keeping it never trades; weekly decisions stop the agent chasing daily noise (see below) |
| Reward | daily portfolio log return | portfolio log return minus the stock's log return | holding 100% earns 0; the sum over a year is the log gap to buy-and-hold. Same best policy, much less noise |
| State | 3 features + position | 28 features + share in stock + current target (`src/bh_config.py`) | the professor's feedback: a 4-number state cannot see the market |
| Algorithms | Q-learning, SARSA, DQN, PPO | DQN with 5-step returns, PPO | tables cannot hold a 28-number continuous state; n-step returns pass a decision's outcome back faster |
| Models | one per stock, or one shared | one shared model per beta group, 12 training stocks each | more and more varied training data |
| Ensemble | weighted vote of algorithms | mean of 3 seeds' targets, rounded to a level | seed variance was large; averaging seeds is the cheapest fix |

## Why not tabular methods

Q-learning and SARSA need a discrete state. With 3 bins per feature, the original 3 features and 5 position levels gave 135 states; the 28 features here would give 3^28 x 3 x 3, about 2 x 10^14 states, nearly all never visited. The extension already shows the cost: trained on all 20 stocks with the larger budget (2 million steps), one shared Q-table ended 6.0 points below per-stock Q-tables (95% interval -10.4 to -2.2, `results_ext/report/rq2_shared_minus_specific.csv`), while a shared DQN with the same budget gained 7.5 points over per-stock DQN (+4.2 to +11.7). A table cannot tell stocks apart or carry what it learned to nearby states; a network does.

## Weekly decisions: a development choice

The first smoke runs decided daily. On a development fold (test year 2020, validation year 2019, so no test year was looked at; the repository's 2015-cohort stocks, high-beta group, 15 training stocks, 200,000 steps, seed 0) both agents traded 50-68 times a year and paid 4-5% of the portfolio in fees, and their training-episode returns ran far above their validation returns (memorizing the training stocks). Deciding once every 5 trading days, everything else equal:

| Agent | Decisions | Trades per year | Fees | Validation gap to holding the stock |
| --- | --- | ---: | ---: | ---: |
| DQN | daily | 68 | $474 | -25.7 points |
| DQN | weekly | 21 | $190 | -8.6 points |
| PPO | daily | 50 | $390 | -22.9 points |
| PPO | weekly | 15 | $133 | -20.0 points |

2019 was a strong year (the stocks gained 29.5% on average), so part of every gap is holding less than 100% stock; the fixed-exposure twin separates that part on the test years. Weekly decisions became the default (`BHEnvConfig.decision_days = 5`); `--decision-days 1` reproduces the daily version.

## Protocol

* Folds: train 2008 to T-2, validate T-1, test T, for T = 2020..2025.
* Per beta group: 12 training stocks and 6 unseen stocks, drawn with seed 42. Training stocks are tested in their unseen test years; unseen stocks were never trained on.
* Per fold, group and algorithm: 3 seeds of 1,000,000 environment steps each; final models (no checkpoint selection). 72 training jobs in all.
* Fees: 0.1% of traded value. Orders decided at a close fill at the next open. Agents decide every 5 trading days; buy-and-hold, the moving-average rule and the fixed-exposure twins run daily.
* Scaling uses training rows of training stocks only. Every feature uses data up to the decision day's close (`tests/test_bh.py` checks this).
* Nothing is tuned on test years. Settings are defaults from the course and the extension.

## Comparisons (`src/bh_report.py`)

* Each method against buy-and-hold on the same stock-years: mean difference, wins, and a 95% interval that resamples whole test years.
* Each agent against its fixed-exposure twin, which holds the agent's validation-year average share from the first day and never trades. A win over buy-and-hold that the twin also gets comes from holding less stock, not from timing.
* Dual moving average (MA5/MA20) for reference.
* Splits: beta group, training vs unseen stocks.

## Running

```bash
python experiments/build_bh_data.py --source crsp      # or --source yahoo
python experiments/run_bh.py --stage all --workers 8   # one machine
spark-submit --master spark://<master IP>:7077 experiments/spark_bh.py   # cluster (cluster/README in the setup guide)
```

Outputs under `results_bh/`: `runs/` (one file per job), `models/`, `logs/`, `post/` (baselines, ensembles) and `summary/summary.md`. With CRSP data, `data/bh/` and the per-stock outputs are licensed: keep them off GitHub and away from AI tools; share only group-level summaries.

## Limitations to report

* Survivorship: with Yahoo data, stocks delisted after 2008 are missing, which favors buy-and-hold and high-exposure strategies.
* Beta groups overlap with sectors (low beta is mostly utilities, staples and health care).
* Six test years, mostly rising markets; intervals are wide.
* One random draw of stocks per group.
