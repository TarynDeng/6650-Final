# 6650-Final

**Reinforcement Learning in Stock Trading: Learning Performance, Training Diversity and Generalization**

DSAN 6650 (Reinforcement Learning), Final Project. Group 9: Shuchen Liu, Jieyu Deng, Yixuan He, Zizheng Wang.

[![tests](https://github.com/TarynDeng/6650-Final/actions/workflows/tests.yml/badge.svg)](https://github.com/TarynDeng/6650-Final/actions/workflows/tests.yml)

We train four RL algorithms (Q-learning, SARSA, DQN and PPO) to trade one stock at a time on historical daily prices, and test them with **walk-forward** evaluation: six times, each on a year the agents never saw. Stock trading is the test environment, not the goal: the questions are about how the algorithms learn, whether more varied training data helps, and whether what they learn carries over to stocks they were never trained on. Everything is a simulation with historical prices and simulated cash; there is no real trading.

| | |
|---|---|
| **Status** | All code works and is tested. Every experiment is finished (3,000 trained models, plus 2,400 for the feature ablation) and committed in [`results_ext/`](results_ext/README.md), with the report tables and figures in [`results_ext/report/`](results_ext/report/summary.md). |
| **Still to do** | Team review of the paper draft; the feature ablation covers Experiment 1 only |
| **Design and decisions** | [`docs/extension.md`](docs/extension.md) (every decision, with the reasons and the limitations) |
| **First version** | [`docs/original_experiment.md`](docs/original_experiment.md) (single split, before the presentation; results in [`results/`](results/README.md)) |
| **Original plan** | [`docs/proposal.md`](docs/proposal.md) |
| **Slides** | [`slides/`](slides/README.md) |
| **Paper (LaTeX)** | [`paper/main.tex`](paper/main.tex): full draft of the final paper on the current experiments; build with `cd paper && latexmk -pdf main.tex` |

## Contents

1. [Quick start](#1-quick-start)
2. [Research questions](#2-research-questions)
3. [How the experiment works](#3-how-the-experiment-works)
4. [Results](#4-results)
5. [Repository layout](#5-repository-layout)
6. [Running experiments](#6-running-experiments)
7. [Output files](#7-output-files)
8. [Decisions](#8-decisions)
9. [Known limitations](#9-known-limitations)
10. [How to contribute](#10-how-to-contribute)
11. [Deliverables](#11-deliverables)

---

## 1. Quick start

Requires **Python 3.12** (the pinned package versions need it). Everything runs on a CPU; no GPU is needed.

**1. Install**

```bash
git clone https://github.com/TarynDeng/6650-Final.git
cd 6650-Final
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # CPU-only PyTorch (much smaller)
pip install -r requirements.txt
```

**2. Check that everything works** (under a minute)

```bash
python -m pytest -q
```

**3. Try a small run** (about a minute). This writes to `results_quick/`, so it does not touch the committed results:

```bash
python experiments/run_extension.py --exp exp1 --stage train --tickers BBY ROST \
    --folds 2023 --seeds 0 --steps 20000 --results-dir results_quick
```

All price data is committed (`data/`), so no download is needed and everyone gets the same numbers.

**4. Reproduce everything** (about 7 to 9 hours on 12 cores; finished runs are skipped, so it can be stopped and restarted):

```bash
bash experiments/run_all_extension.sh
```

---

## 2. Research questions

| RQ | Question | Experiment |
|----|----------|------------|
| **RQ1** Learning performance | How do Q-learning, SARSA, DQN and PPO compare in trading results, learning efficiency and stability, against the dual moving average and buy-and-hold? Does a value-based or an actor-critic method do better in a noisy, changing environment? | Experiment 1 (one model per stock), and the rebuilt presented experiment |
| **RQ2** Training diversity | Does one model trained on 20 stocks trade those stocks better than one model per stock, at a controlled training budget? | Experiment 2 vs Experiment 1 |
| **RQ3** Generalization | Can the shared model trade 10 stocks it never saw, without further training? Does this differ between algorithms? | Experiment 3 (the Experiment 2 models on unseen stocks) |

Supporting analyses: the weighted vs equal-weight ensembles of the presented experiment, results by market regime, and a feature ablation on Experiment 1. None of this assumes that RL beats simple rules or that stocks share a common pattern; the experiments test both.

---

## 3. How the experiment works

```mermaid
flowchart TD
    A[30 S&P 500 stocks<br/>2015 members, 10 sectors] --> B[Features<br/>ret5, ret20, vol20]
    B --> C{Walk-forward fold<br/>T = 2020 ... 2025}
    C -->|2015 to T-2| D[Train<br/>Q-learning, SARSA, DQN, PPO]
    C -->|T-1| E[Validation<br/>ensemble weights,<br/>fixed-exposure targets]
    C -->|T| F[Test year]
    D --> F
    E --> F
    F --> G[Seen stocks<br/>RQ1, RQ2]
    F --> H[Unseen stocks<br/>RQ3]
```

Every setting is a default in [`src/config.py`](src/config.py) and [`src/ext_config.py`](src/ext_config.py), so it can be changed in one place. [`docs/extension.md`](docs/extension.md) gives the reason for each.

### Stocks ([`src/universe.py`](src/universe.py), [`experiments/sample_universe.py`](experiments/sample_universe.py))

| Item | Setting |
|---|---|
| Members | S&P 500 on 2015-01-01 (start of the first training year), from a saved Wikipedia revision of 2014-12-29, cross-checked against a second historical list |
| Sectors | GICS sectors of that time (10 sectors) |
| Draw | Within each sector, a random order (seed 42); the first 3 stocks with complete Yahoo Finance prices 2014-10 to 2025-12 are taken: 2 for training, 1 kept **unseen** |
| Result | 30 stocks, 20 training and 10 unseen, listed with every rejected candidate in `data/universe/universe.csv` |
| Presented experiment | AAPL, JPM, XOM, as on December 2 |

| Sector (2015) | Training | Unseen |
|---|---|---|
| Consumer Discretionary | BBY, ROST | AZO |
| Consumer Staples | ADM, EL | CLX |
| Energy | RRC, COP | SLB |
| Financials | TROW, AIZ | WELL |
| Health Care | BIIB, GILD | A |
| Industrials | CSX, GWW | DHR |
| Information Technology | WDC, V | NTAP |
| Materials | LYB, CF | ECL |
| Telecommunication Services | VZ, LUMN | T |
| Utilities | NI, NEE | ETR |

### Walk-forward folds ([`src/walkforward.py`](src/walkforward.py))

Six expanding windows. For test year T = 2020, ..., 2025: train on 2015 to T-2, validate on T-1, test on T. Each validation and test year starts from the last trading day of the year before, so the first order fills at the year's first open. One stock in one test year is a **stock-year**. Unseen stocks are used only in the validation and test years, and only for evaluation: never for training, feature scaling, state bins or any choice.

### Trading environment ([`src/environment.py`](src/environment.py))

One episode trades one stock, starting with $10,000 in cash.

- **Observation:** 5-day log return, 20-day log return, 20-day volatility, and the share of the portfolio held in stock. All use prices up to and including today's close.
- **Timing:** the agent decides after today's close, the order fills at **tomorrow's open**, and the portfolio is valued at tomorrow's close.
- **Rules:** no leverage, no short selling, 0.1% fee on every trade, fractional shares allowed.
- **Actions:** 9 choices that set the direction and the size of a trade.

| Action | Meaning | Action | Meaning |
|:-:|---|:-:|---|
| 0 | Hold (do nothing) | | |
| 1 | Buy with 25% of available cash | 5 | Sell 25% of shares held |
| 2 | Buy with 50% of available cash | 6 | Sell 50% of shares held |
| 3 | Buy with 75% of available cash | 7 | Sell 75% of shares held |
| 4 | Buy with 100% of available cash | 8 | Sell 100% of shares held |

- **Reward:** the daily log return of the portfolio, fees included, $r_t = \ln(V_{t+1}/V_t)$. The agents maximize the discounted sum with γ = 0.99.

### Agents

| Algorithm | Type | Input | Key settings | Code |
|---|---|---|---|---|
| Q-learning | Tabular, value-based, off-policy | 135 states: each market feature in 3 bins (cut points from training data) × 5 position levels | step size 0.05, epsilon-greedy | [`src/tabular_rl.py`](src/tabular_rl.py) |
| SARSA | Tabular, value-based, on-policy | Same 135 states | step size 0.05, epsilon-greedy | [`src/tabular_rl.py`](src/tabular_rl.py) |
| DQN | Neural network, value-based, off-policy | The 4 features, standardized with training statistics | 64-64 network, replay buffer, target network, epsilon-greedy | [`src/deep_rl.py`](src/deep_rl.py) |
| PPO | Neural network, actor-critic, on-policy | Same as DQN | shared 64-64 tanh network with policy and value heads, rollouts of 2,048 steps, clip 0.2, GAE λ 0.95, entropy 0.01; common defaults, not tuned | [`src/ppo.py`](src/ppo.py) |

### Training ([`src/training.py`](src/training.py), [`src/multistock.py`](src/multistock.py))

- **100,000 environment steps** per model, episodes of 252 trading days drawn from the training years, γ = 0.99, **5 seeds**.
- Epsilon falls linearly from 1 to 0.05 over the first half of a model's steps (PPO explores by sampling its policy).
- Every model is evaluated with its **final** weights, greedily. No hyperparameters were tuned and no checkpoint is picked on validation data.
- **Shared model (Experiment 2):** one model per algorithm, fold and seed for all 20 training stocks. Each episode trades one stock with a fresh account; stocks are drawn in shuffled cycles, so each gets the same number of episodes. Two budgets: **per model**, 100,000 steps (the same as one Experiment 1 model), and **total**, 2,000,000 steps (the same compute as all 20 Experiment 1 models together).

### Baselines ([`src/baselines.py`](src/baselines.py))

- **Buy-and-hold:** all cash in at the first open, pays the same fee, holds to the end.
- **Dual moving average (5/20):** all in when the 5-day average is above the 20-day average, all out when below.
- **Fixed exposure:** one per algorithm: it holds the same share of stock as that algorithm did on average in the validation year (training stocks only), using the same actions and fees. If an agent beats its fixed-exposure twin, its edge comes from timing, not from how much it held.

### Ensembles, presented experiment ([`src/ext_ensembles.py`](src/ext_ensembles.py))

Q-learning, SARSA and DQN vote every day on one shared account. The **weighted** ensemble weights each agent by a softmax of its validation-year return (temperature 0.05); the **equal-weight** ensemble gives each 1/3.

### Metrics and statistics ([`src/metrics.py`](src/metrics.py), [`src/ext_stats.py`](src/ext_stats.py))

Per stock-year: terminal return, Sharpe ratio (zero risk-free rate), maximum drawdown, annualized volatility, average share in stock, fees, turnover and number of trades. Learning curves and the spread across seeds measure learning efficiency and stability. The five seeds are averaged within each stock-year first (they repeat the same market). Confidence intervals resample whole test years, because stocks in the same year move together; with six test years they are rough.

---

## 4. Results

Mean test return over stock-years, after averaging the five seeds. 95% intervals resample the six test years. All tables: [`results_ext/report/summary.md`](results_ext/report/summary.md).

### The presented experiment, rebuilt (AAPL, JPM, XOM; 18 stock-years)

| Method | Mean return | 95% interval | Seed spread | Sharpe | Max drawdown | Share in stock | Fees per year | Deck (Dec 2) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Buy-and-hold | **+23.6%** | +16.9 to +31.1 | – | 0.73 | 23.5% | 100% | $10 | +23.6% |
| Equal-weight ensemble | +15.6% | +6.1 to +25.1 | 7.9 pp | 0.57 | 22.7% | 82% | $242 | +14.9% |
| PPO | +15.5% | +6.3 to +23.4 | 10.0 pp | 0.51 | 20.8% | 75% | $70 | – |
| Q-learning | +13.6% | +0.7 to +24.7 | 7.4 pp | 0.49 | 22.6% | 81% | $275 | +13.6% |
| Weighted ensemble | +12.5% | +4.6 to +19.5 | 11.1 pp | 0.50 | 21.0% | 73% | $295 | +11.3% |
| Dual MA (5/20) | +8.5% | +1.2 to +14.8 | – | 0.28 | 20.0% | 59% | $167 | +8.5% |
| DQN | +5.2% | −2.6 to +11.9 | 9.9 pp | 0.30 | 19.3% | 56% | $424 | +7.0% |
| SARSA | +5.1% | −2.3 to +12.2 | 7.4 pp | 0.24 | 16.2% | 44% | $358 | +5.1% |

The deterministic baselines, Q-learning and SARSA match the deck exactly; DQN and the ensembles differ by up to 2 points because the original code was lost (see [`docs/extension.md`](docs/extension.md), Section 0). The weighted ensemble gave one agent more than half the weight in 83 of 90 runs (deck: 84 of 90).

### RQ1: one model per stock (Experiment 1; 20 training stocks, 120 stock-years)

| Method | Mean return | 95% interval | Seed spread | Sharpe | Max drawdown | Share in stock | Fees per year | Beats its fixed-exposure twin |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Buy-and-hold | **+12.9%** | +4.3 to +22.7 | – | 0.25 | 29.3% | 100% | $10 | – |
| Dual MA (5/20) | +6.6% | +2.5 to +10.9 | – | 0.01 | 21.8% | 54% | $159 | – |
| Q-learning | +6.3% | −0.2 to +12.4 | 7.9 pp | 0.14 | 25.2% | 73% | $340 | 47 / 120 |
| PPO | +6.0% | −0.8 to +12.9 | 9.2 pp | 0.18 | 22.4% | 65% | $82 | 59 / 120 |
| DQN | +2.5% | −2.2 to +7.4 | 13.8 pp | 0.01 | 21.8% | 53% | $417 | 35 / 120 |
| SARSA | +0.7% | −3.2 to +4.5 | 9.3 pp | −0.05 | 17.8% | 36% | $346 | 37 / 120 |

Fixed-exposure twins: Q-learning's +10.4%, PPO's +9.2%, DQN's +7.5%, SARSA's +4.9%.

![Each agent against its fixed-exposure twin, with and without fees](results_ext/report/figures/exposure_vs_timing.png)

**What this suggests (see [limitations](#9-known-limitations)):**

- No RL algorithm beats buy-and-hold, on the three presented stocks or on the 20 sampled ones (each trails by 6.6 to 12.2 points on the 20 stocks).
- **Every algorithm trails its own fixed-exposure twin** (by 3.2 to 5.0 points on the 20 stocks, and on the presented stocks too). Their returns are explained by how much stock they hold on average; their day-to-day timing loses money after fees.
- Q-learning and PPO are about even with the dual moving average on the 20 stocks; DQN and SARSA trail it. PPO beats DQN in 82 of 120 stock-years and Q-learning beats DQN in 67.
- DQN varies most between seeds (13.8 points) and trades the most; PPO trades far less than the value-based agents (about 60 trades and $82 of fees a year, against 84 to 133 trades and $340 to $417).

### RQ2: one shared model for 20 stocks vs one model per stock (same 120 stock-years)

| Algorithm | One model per stock | Shared, 100k steps | Difference | Shared, 2M steps | Difference | 2M: stock-years ahead |
|---|---:|---:|---|---:|---|---:|
| Q-learning | +6.3% | +5.6% | −0.6 (−3.2 to +2.2) | +0.2% | **−6.0 (−10.4 to −2.2)** | 42 / 120 |
| SARSA | +0.7% | −0.8% | −1.5 (−4.8 to +1.6) | +0.1% | −0.6 (−4.4 to +3.3) | 60 / 120 |
| DQN | +2.5% | +2.4% | −0.1 (−1.1 to +0.8) | +10.0% | **+7.5 (+4.2 to +11.7)** | 87 / 120 |
| PPO | +6.0% | +6.2% | +0.2 (−4.4 to +3.3) | +5.2% | −0.8 (−3.1 to +1.4) | 63 / 120 |

Differences in points, shared minus stock-specific, with 95% intervals. The 100k-step shared model gets the same training as one stock-specific model; the 2M-step model as much as all 20 together.

- **At the same budget, sharing does not change the return**: every difference is within ±1.5 points and every interval includes zero. It does change stability: the spread between seeds grows by 2.2 points for Q-learning (+1.1 to +3.2) and 2.3 for PPO (+1.4 to +3.3), and shrinks by 1.9 for SARSA (−3.6 to −0.7).
- **With 20 times the training, the result depends on the algorithm.** DQN gains 7.5 points and is ahead in all six test years. Q-learning loses 6 points (behind in all six years). SARSA and PPO do not change.
- **DQN's gain comes from holding more stock, not from better timing.** Its average share in stock rises from 53% to 82%, and it only ties the fixed-exposure baseline that holds that much (+0.3 points, −2.1 to +2.2). The 2M-step SARSA ends up almost always in cash (3.5% in stock on average, and a 0% fixed-exposure target), so its near-zero results say nothing about trading.
- All eight shared models trail buy-and-hold (+12.9%), and none is ahead of its fixed-exposure twin by more than 0.3 points (`rq2_shared_vs_fixed.csv`).

### RQ3: the shared models on 10 unseen stocks (60 stock-years)

| Algorithm | Shared, 100k steps | vs buy-and-hold | vs fixed exposure | Shared, 2M steps | vs buy-and-hold | vs fixed exposure |
|---|---:|---|---|---:|---|---|
| Q-learning | +7.1% | −4.5 (−7.1 to −2.4) | −2.9 (−4.6 to −1.7) | −0.2% | −11.8 (−16.5 to −7.8) | −5.1 (−6.5 to −3.8) |
| SARSA | +0.1% | −11.6 (−18.5 to −5.5) | −0.4 (−2.4 to +1.6) | +0.2% | −11.5 (−20.1 to −3.7) | +0.2 (−0.2 to +0.5) |
| DQN | +3.2% | −8.5 (−12.8 to −4.2) | −2.6 (−3.9 to −1.2) | +9.1% | −2.5 (−6.8 to +0.7) | +0.4 (−1.1 to +2.1) |
| PPO | +7.3% | −4.4 (−6.0 to −2.8) | −1.7 (−4.4 to +0.4) | +6.9% | −4.7 (−7.9 to −2.4) | −2.1 (−4.2 to +0.1) |

Buy-and-hold +11.6% and dual MA +1.7% on these stocks. Differences in points with 95% intervals.

- **Q-learning, DQN and PPO make money on stocks they never saw (except Q-learning at 2M steps), but none beats buy-and-hold** (DQN at 2M comes closest, 2.5 points behind, and its interval reaches +0.7). SARSA stays mostly in cash (+0.1% and +0.2%).
- **None beats its fixed-exposure twin either**; DQN at 2M steps ties its twin, the others trail theirs (PPO by 1.7 and 2.1 points). SARSA at 2M also ties, but its twin holds no stock at all, so both just sit in cash. A positive return on unseen stocks is therefore not evidence of a transferable trading skill: holding the same average amount of stock does as well.
- Returns on unseen stocks are about as high as on the training stocks (within 1.7 points for every model), so there is no sign of overfitting to the training stocks, but there is also no skill to lose.
- The dual MA does badly on these 10 stocks (+1.7%); five of the eight shared models are ahead of it, but only DQN at 2M steps with an interval above zero.
- Per-sector results are in `results_ext/report/rq3_by_sector.csv`; each sector has only one unseen stock and six years, so they are not interpreted.

### Feature ablation: four more state features (Experiment 1, 120 stock-years)

The same 2,400 stock-specific runs with SPY's 20-day return, the VIX level, relative volume and the MA5/MA20 gap added to the state (seven features instead of three; 2,160 states instead of 135 for the tabular agents). Run by a teammate on another machine.

| Algorithm | Original features | Extended features | Difference (95% interval) | Stock-years ahead | Share in stock | Fees per year |
|---|---:|---:|---|---:|---|---|
| Q-learning | +6.3% | +0.1% | **−6.2 (−8.2 to −4.3)** | 45 / 120 | 73% → 53% | $340 → $527 |
| SARSA | +0.7% | −0.0% | −0.7 (−3.1 to +1.7) | 49 / 120 | 36% → 47% | $346 → $527 |
| DQN | +2.5% | +2.4% | −0.1 (−1.4 to +1.5) | 55 / 120 | 53% → 54% | $417 → $425 |
| PPO | +6.0% | +4.9% | −1.1 (−5.0 to +1.8) | 62 / 120 | 65% → 59% | $82 → $147 |

- **More market information does not help any algorithm.** Three differences are within about one point with intervals around zero; Q-learning loses 6.2 points and is behind in all six test years.
- Q-learning's table grows 16 times while its training stays at 100,000 steps, so most states are visited rarely. It trades more ($527 of fees instead of $340) and holds less stock; this fits a table too sparse to learn from, though the runs do not test that directly.
- **Reproducibility check.** Q-learning and SARSA, rerun here, match the teammate's results exactly, so the code and data are the same. DQN and PPO are exactly reproducible on one machine but not across machines (floating-point differences grow during training), so for them the extended-minus-original difference also contains the kind of variation a different seed would cause. It is averaged over five seeds and 120 stock-years, and both differences are small.

### Robustness: the same trained models at other fees

Every trained model was re-evaluated, without retraining, at fees of 0 to 0.5% per trade (training used 0.1%). Mean test return, Experiment 1 (one model per stock, 120 stock-years):

| Method | 0% | 0.05% | 0.1% (trained) | 0.2% | 0.5% |
|---|---:|---:|---:|---:|---:|
| Buy-and-hold | +13.0% | +13.0% | +12.9% | +12.8% | +12.4% |
| Q-learning | +9.9% | +8.1% | +6.3% | +2.8% | −6.7% |
| PPO | +6.9% | +6.4% | +6.0% | +5.1% | +2.6% |
| DQN | +6.9% | +4.6% | +2.5% | −1.7% | −13.1% |
| SARSA | +4.3% | +2.5% | +0.7% | −2.8% | −12.4% |
| Dual MA (5/20) | +8.3% | +7.4% | +6.6% | +5.0% | +0.2% |

- **In Experiment 1, even with no fees at all, no algorithm beats its fixed-exposure twin** (differences −0.6 to −2.5 points, every interval includes zero) or buy-and-hold. For the three value-based agents, fees explain most of the gap to the twin (it shrinks from 4.1-5.0 to 0.6-0.8 points); for PPO, which trades least, they explain little (3.2 to 2.5). Removing fees does not reveal timing skill. (On the unseen stocks, the 2M-step SARSA is 0.8 points ahead of its all-cash twin at 0%, from the little stock it does hold.)
- The value-based agents trade so often that their ranking depends on the fee: at 0.5%, DQN, SARSA and Q-learning lose money while PPO, which trades least, keeps +2.6%. The 2M-step shared DQN trades little and is barely affected (+9.5% at 0%, +7.6% at 0.5% on the unseen stocks).
- All tables, including the shared models on unseen stocks: `results_ext/report/fees_mean_return.csv` and `fees_vs_fixed.csv`.

![Mean test return at fees of 0 to 0.5%](results_ext/report/figures/fee_curves.png)

---

## 5. Repository layout

```
6650-Final/
├── README.md
├── requirements.txt, pyproject.toml   # pinned dependencies; ruff and pytest settings
├── src/
│   ├── config.py           # environment, tabular, DQN, training and ensemble settings
│   ├── ext_config.py       # walk-forward, universe, PPO, baselines, multi-stock and feature settings
│   ├── data.py             # price files, checksums, validation, features
│   ├── universe.py         # S&P 500 member list, sector-stratified draw, ticker renames
│   ├── walkforward.py      # folds, decision days, extended (ablation) features
│   ├── environment.py      # the trading environment and its 9 actions
│   ├── multistock.py       # one environment over many stocks (balanced episodes)
│   ├── tabular_rl.py       # state bins, Q-learning, SARSA
│   ├── deep_rl.py          # DQN
│   ├── ppo.py              # PPO
│   ├── training.py         # the training loop shared by all algorithms
│   ├── baselines.py        # dual MA and fixed exposure
│   ├── metrics.py          # Sharpe, drawdown, volatility, turnover
│   ├── ext_jobs.py         # one training-and-evaluation job
│   ├── ext_run.py          # experiments as job lists, parallel runner, baseline stages
│   ├── ext_ensembles.py    # ensembles of the presented experiment
│   ├── ext_stats.py        # stock-year summaries, year-cluster bootstrap, paired comparisons
│   ├── ext_robust.py       # fee robustness: saved models re-evaluated at other fees
│   ├── ext_report.py       # report tables (RQ1-RQ3, ablation, fees)
│   ├── ext_plots.py        # report figures
│   ├── ext_paper_figs.py   # the paper's exposure-vs-timing and fee figures
│   └── ensemble.py, evaluation.py, runs.py, phases.py, report.py, plots.py   # shared pieces and the first version's pipeline
├── experiments/
│   ├── run_all_extension.sh   # every stage in order
│   ├── run_extension.py       # one experiment and stage
│   ├── sample_universe.py     # draws the 30 stocks (run once; output committed)
│   └── run_experiments.py     # the first version (phases 1-3)
├── tests/                 # pytest: accounting, data, agents, PPO, walk-forward, baselines, statistics, code style
├── data/                  # all prices, committed with checksums (see data/README.md)
├── results_ext/           # current results (see results_ext/README.md)
├── results/               # results of the first version, kept unchanged
├── docs/                  # design, first version, original plan, slide plan
├── slides/                # presentation decks
└── paper/                 # LaTeX paper; make_assets.py builds its tables and figure from results_ext/report/
```

---

## 6. Running experiments

`experiments/run_extension.py` runs one experiment and one stage. `run_all_extension.sh` calls it in this order:

| Stage | What it does |
|---|---|
| `--stage train` | Trains and evaluates every model of the experiment (parallel; finished runs are skipped) |
| `--stage baselines` | Buy-and-hold and dual MA on every stock (`pre` and `exp1`; `exp2` reuses `exp1`'s) |
| `--stage ensembles` | Weighted and equal-weight ensembles (`pre` only) |
| `--stage fixed` | Fixed-exposure baselines, from the trained models' validation exposure |
| `--stage fees` | Robustness: re-evaluates every saved model and the baselines on the test years at fees of 0 to 0.5% (no retraining) |
| `--stage report` | Tables, figures and `summary.md` in `results_ext/report/` |

`run_all_extension.sh` does not include the feature ablation; run it separately (below). After a new report, `python paper/make_assets.py` refreshes the paper's tables and figure.

| Option | Meaning | Default |
|---|---|---|
| `--exp {pre,exp1,exp2}` | Which experiment | required except for `report` |
| `--budget {per_model,total}` | Experiment 2 training budget | – |
| `--features {original,extended}` | State features; `extended` is the ablation and writes to `<exp>_extended/` | `original` |
| `--tickers`, `--folds`, `--seeds`, `--algos`, `--steps` | Run a subset (for tests or quick looks) | everything |
| `--workers N` | Parallel processes | 10 |
| `--results-dir PATH` | Where outputs go | `results_ext/` |

**Feature ablation** (done for Experiment 1, in `results_ext/exp1_extended/`). The same experiments with `--features extended` add SPY's 20-day return, the VIX level, relative volume and the MA5/MA20 gap to the state (2 bins each for the tabular agents: 2,160 states). The report then adds paired extended-minus-original tables. For example:

```bash
python experiments/run_extension.py --exp exp1 --features extended --stage train
python experiments/run_extension.py --exp exp2 --budget per_model --features extended --stage train
```

**Changing a decision:** edit the field in `src/config.py` or `src/ext_config.py` (each has a comment), then rerun into a new `--results-dir`, so old and new results never mix.

---

## 7. Output files

See [`results_ext/README.md`](results_ext/README.md). In short, each experiment folder holds `runs/<run>.csv` (one row per evaluated stock and split, with every metric and label), `paths/<run>.csv.gz` (daily value, position and action), `logs.csv.gz` (learning curves) and the baseline CSVs. Runs are named `{algo}_{training stock or poolN}_f{test year}_s{seed}`, for example `dqn_BBY_f2023_s0` or `ppo_pool20_f2021_s3`. Trained models are not committed.

---

## 8. Decisions

The reasons and alternatives are in [`docs/extension.md`](docs/extension.md).

| Decision | Choice |
|---|---|
| Evaluation | Walk-forward, six expanding folds, test years 2020-2025 |
| Execution | Decide at the close, fill at the next open, 0.1% fee, no leverage or shorting |
| Stocks | 30 S&P 500 stocks of 2015, 3 per GICS sector (2 training, 1 unseen), seed 42; AAPL, JPM, XOM for the presented experiment |
| Data | Yahoo Finance split- and dividend-adjusted prices, committed with checksums |
| Algorithms | Q-learning, SARSA, DQN (unchanged since the presentation) and PPO (common defaults) |
| Budget | 100,000 steps per model, 5 seeds; shared model at 100,000 and 2,000,000 steps |
| Model selection | Final model; no tuning and no checkpoint picking on validation |
| Baselines | Buy-and-hold, dual MA (5/20), fixed exposure per algorithm |
| Statistics | Seeds averaged within a stock-year; year-cluster bootstrap intervals |
| Paper template | Plain LaTeX `article`; the course template is still to be confirmed |

---

## 9. Known limitations

- **Survivorship bias.** Yahoo Finance has no prices for companies that were later acquired or went bankrupt, so 18 of the 48 candidates drawn were rejected. The sample favors companies that still trade, which flatters buy-and-hold and any strategy that stays invested.
- **Few, correlated test years.** Six test years, and stocks in the same year move together, so the effective sample is much smaller than the number of stock-years. The confidence intervals are rough.
- **One validation year per fold.** Ensemble weights and fixed-exposure targets come from a single year, which often behaves differently from the test year.
- **No tuning.** All settings are defaults; PPO and DQN in particular might do better with tuned settings.
- **Equal steps, not equal learning.** DQN makes a 64-sample update every step, PPO 10 passes over each rollout, the tabular agents one table update per step.
- **Simple market model.** No bid-ask spread or price impact; one stock per account.
- **Mostly rising test years.** Half of the 120 test stock-years rose by more than 10% (62) and a fifth fell by as much (25), which favors staying invested.
- **Ablation on Experiment 1 only, on another machine.** The shared models were not rerun with the extra features. Tabular agents reproduce exactly across machines; DQN and PPO do not, so their ablation differences include run-to-run variation.
- **Rebuilt, not recovered.** The presented experiment's code was never pushed; it was rebuilt from the deck's description. Deterministic parts match exactly, learned agents closely.

---

## 10. How to contribute

1. Pull the latest `main`, then create a branch: `git checkout -b your-name/short-topic`.
2. Make the change. If you change a decision, edit the config and the table in [Section 8](#8-decisions), and explain it in `docs/extension.md`.
3. Run `ruff check src experiments tests slides` and `python -m pytest -q`. House rules, checked by the tests: every source file at most **400 lines**, every function at most **50 lines**, no linter warnings.
4. Push the branch and open a pull request. GitHub runs the same checks plus short runs of both pipelines.
5. New experiment results go in their own folder under `results_ext/` (for example `exp1_extended/`), with `runs/`, `paths/` and `logs.csv.gz`; do not overwrite finished runs.

---

## 11. Deliverables

| Deliverable | Where | Status |
|---|---|---|
| Reproducible code | this repository | done |
| Presentation, 10-15 minutes | [`slides/`](slides/) | presented on December 2 |
| Research paper, 4-6 pages | [`paper/`](paper/) | full draft: about 4.5 pages of text, not counting references, figures and tables (9 pages in all); course template to be confirmed |
