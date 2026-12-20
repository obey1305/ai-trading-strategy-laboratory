# AI Trading Strategy Laboratory

Project 2 · Days 16–30 · Python, pandas, scikit-learn, Plotly

**Days 16–30 implemented and published.** This educational project includes fixed baseline prediction models and a basic long-or-cash simulation. Includes a buy-and-hold comparison and basic risk metrics; no profitable-strategy claim is made.

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python scripts/prepare_etf.py
python -m scripts.prepare_features
python -m scripts.train_models
python -m scripts.evaluate_strategies
python -m unittest discover -s tests
```

Day 16: repository, isolated environment and pinned yfinance, pandas, scikit-learn and Plotly dependencies.

Day 17: download SPY daily history for 2016-01-01 (inclusive) to 2026-01-01 (exclusive). SPY tracks the S&P 500 and provides diversified US large-cap exposure; it is not the whole global or US equity market. A fixed completed-year range makes the initial exercise reproducible in scope. Source: Yahoo Finance through yfinance. No synthetic data are substituted if download fails.

Day 18: calculate `Daily_Return[t] = Adj_Close[t] / Adj_Close[t-1] - 1` and create an interactive standalone Plotly HTML with adjusted prices, reported share volume and daily returns. The first return stays missing. No forward-filling of prices/returns is performed.

## Features, target and split (Days 19–21)

Day 19: compute nine predictors using prices available through the close of session `t`: daily return, previous session's return, 20/50-session simple moving averages, price divided by each average minus one, 5/20-session momentum (`price[t] / price[t-window] - 1`), and the 20-return sample standard deviation (`ddof=1`, daily units, unannualized). The first 49 rows lack a full 50-session window and are excluded from modeling.

Day 20: `next_return[t] = price[t+1] / price[t] - 1`, where `t+1` is the next observed trading session. `target=1` means positive and `target=0` means negative. Exact zero returns are excluded rather than called negative. The final unknown outcome remains missing. `target_date` and `next_return` are audit columns, never predictors; use only the explicit `trading.features.FEATURES` list as model input.

Day 21: split at the fixed date **2024-01-01**, with no shuffle. Exclude training rows whose label date reaches the cutoff. Test features may use earlier historical prices for rolling windows. No scaler or other fitted transformation has been applied; any future fitted preprocessing must learn from training data only.

For the current 2,514-row source snapshot, training contains **1,956 examples** (2016-03-15 through 2023-12-28) and testing contains **501 examples** (2024-01-02 through 2025-12-30). Six zero-return outcomes, the final unknown outcome, 49 warmup rows, and one boundary-crossing training label are excluded. Training targets: 1,077 positive / 879 negative; test targets: 291 positive / 210 negative. The test period is reserved for later evaluation; there are no model performance results yet.

Predictors require the session's completed close. A later backtest must specify a realistically executable entry time and align returns accordingly; these labels alone do not establish an executable same-close strategy. Provider-adjusted history also retains the revision limitation described below. Tests verify known feature values, unchanged past features after future-price changes, zero/unknown labels, and purging at the split boundary.

## Models and long-or-cash strategy (Days 22–24)

Day 22: logistic regression (`C=1`, maximum 2,000 iterations) with a standard scaler fitted only on training rows. Day 23: Random Forest with 300 trees, maximum depth 5, and minimum 20 samples per leaf. Both use the same nine predictors, training period, and fixed seed 42. There is no hyperparameter search, threshold tuning, or test-based model selection. Probability at least 0.5 means predict positive. Serialized models remain local under `results/`; load only trusted model files.

The 2024–2025 test period has 501 labeled examples. Results from the pinned source snapshot:

| Model | Accuracy | Balanced accuracy | ROC AUC |
| --- | ---: | ---: | ---: |
| Logistic regression | 52.69% | 52.32% | 0.525 |
| Random Forest | 47.31% | 49.01% | 0.467 |
| Constant training-majority (up) | 58.08% | — | — |

The models agree on 57.88% of labeled test predictions. Neither beats the constant baseline on accuracy. The Random Forest performs worse than chance on ROC AUC in this sample. These outcomes do not establish predictive skill. This test period is now inspected; further development requires validation within training and a fresh untouched evaluation period for independent confirmation.

Day 24: long SPY for a positive signal, otherwise cash; no leverage or shorts. A signal computed at close `t` executes at close `t+1`, so it first earns the adjusted close-to-close return ending `t+2`. This deliberately introduces an execution delay: the strategy return horizon differs from the next-session classification target. Returns are calculated on the full 502-session test calendar, including sessions with flat or unknown next-session labels. It starts in cash, charges **5 basis points per side** on position changes after that session's return, and liquidates at the final close. Cash earns zero. Adjusted prices approximate reinvested distributions; they are not actual fills. This daily simulation does not model intraday spreads, market impact, taxes, financing, or execution failures; the cost is an illustrative assumption.

| Strategy | Gross cumulative return | Net cumulative return | One-way trades |
| --- | ---: | ---: | ---: |
| Logistic regression | 21.13% | 8.83% | 214 |
| Random Forest | 10.93% | 4.99% | 110 |

Positive absolute returns alone do not demonstrate outperformance. Buy-and-hold comparison, drawdowns, risk-adjusted metrics, and cost sensitivity remain future work. Machine-readable metrics and confusion matrices are committed in `reports/model_report.json`; rerunning generates detailed local predictions, strategy ledgers, and model files. Seven tests cover feature causality, labels, split boundaries, scaler fitting, execution delay, costs, liquidation, cash behavior, and index alignment.

## Costs, benchmark and risk metrics (Days 25–27)

Day 25: the existing 5-basis-point per-side turnover charge is retained, with sensitivity at 0, 5, 10 and 25 bps. A change from cash to long or back costs once; entry and final liquidation both count. Net daily growth is `(1 + held_position * market_return) * (1 - turnover * cost_bps / 10000)`. Models remain fitted exclusively on pre-2024 observations with label-boundary purging and a training-only scaler. Feature and signal tests check causality and delayed execution. **Data limitation:** Yahoo adjusted history is retrospective and can be revised, so these checks establish causal calculations on this snapshot, not historically point-in-time data availability. Production-grade historical testing requires archived point-in-time prices/corporate actions. No stronger guarantee is claimed.

Day 26: buy-and-hold uses an always-long instruction, the same execution delay, test calendar, cost assumptions and final liquidation. It enters at the second test-session close, first earns a return on the third session, and otherwise remains invested. This execution-matched benchmark deliberately excludes the initial return opportunities for all strategies; it is not the conventional purchase at the first test close. All start with wealth 1, cash earns zero, and no leverage is used.

Day 27: cumulative return is compounded net wealth minus one. Drawdown is wealth divided by its running peak minus one, including initial wealth 1; maximum drawdown is the most negative observation. Annualized Sharpe is `sqrt(252) * mean(daily_net_return) / sample_std(daily_net_return)`, assuming zero risk-free return. Zero-volatility Sharpe is undefined (`null`). Annualization is a convention, not a guarantee of independent returns; no uncertainty intervals or statistical significance are asserted.

Results for 2024-01-02 through 2025-12-31 (502 sessions), at 5 bps per side:

| Strategy | Cumulative net return | Maximum drawdown | Annualized Sharpe (rf=0) |
| --- | ---: | ---: | ---: |
| Logistic regression | 8.83% | -15.92% | 0.454 |
| Random Forest | 4.99% | -7.10% | 0.403 |
| Buy-and-hold | 48.91% | -18.76% | 1.304 |

Both models underperform buy-and-hold on return and Sharpe in this period, despite smaller drawdowns. At 10 bps per side their net returns fall to -2.22% and -0.63%, respectively. This illustrates cost sensitivity, not a profitable trading edge. The already inspected test period remains descriptive evidence, not a fresh validation set. Eleven tests cover the existing pipeline plus initial-wealth drawdown, undefined cash Sharpe, benchmark entry/exit costs, and future-signal perturbations.

## Generated files

- `data/SPY_daily.csv`: original OHLC, adjusted close, volume, corporate actions when returned, and calculated returns.
- `results/SPY_history.html`: interactive price, volume and return panels; Plotly embedded for offline viewing.
- `results/data_report.json`: source, time window, actual dates, download timestamp, adjustment policy, row count and CSV checksum.
- `data/SPY_features.csv`: all features and audit/target columns, including warmup and unknown rows.
- `data/train.csv` and `data/test.csv`: eligible chronological partitions, with audit/target columns retained.
- `results/feature_report.json`: feature names, source checksum, exclusions, split dates and label counts.
- `results/test_predictions.csv`: both models' probabilities/predictions and outcome audit columns.
- `results/*_strategy.csv`: signal, held position, position after close, turnover, gross/net returns, and equity for each model.
- `results/strategy_comparison.html`: standalone interactive net-equity comparison.
- `results/strategy_report.json` and committed `reports/strategy_report.json`: benchmark, metrics and cost sensitivity.
- `results/buy_and_hold_strategy.csv`: execution-matched benchmark ledger; model ledgers also include drawdown after evaluation.
- `results/model_report.json` and `results/*.joblib`: evaluation summary and trained model bundles.

Yahoo prices and generated source-data figures remain local and are excluded from Git. Provider access and redistribution terms apply; this repository supplies code rather than redistributing prices. Source documentation: https://github.com/ranaroussi/yfinance and https://www.ssga.com/us/en/individual/etfs/state-street-spdr-sp-500-etf-trust-spy

`auto_adjust=False` is explicit: raw OHLC and provider-adjusted close remain separate. Returns use adjusted close to account for provider split/dividend adjustments; do not add dividends again to these returns. Adjusted history may be revised and is not point-in-time historical knowledge. Volume is reported traded shares, not turnover in dollars. Date gaps for nontrading sessions are expected; checks do not prove every expected exchange session is present.

Future development must use walk-forward validation within training, training-only fitted transformations, executable signals, realistic costs/slippage, and consistent buy-and-hold comparisons. Historical results are not investment advice or future-return forecasts.

## Improvement experiment: executable targets and walk-forward selection

Run `python -m scripts.research_improvements` after preparing the source dataset. This leaves the original baseline reports intact and writes `reports/improvement_report.json`, local research ledgers, and serialized model bundles. The selected bundle can legitimately contain `model=None` when buy-and-hold wins; it is not an ML model in that case.

The new target is the return from close `t+1` to close `t+2`, matching the existing execution delay for a signal formed at close `t`. Training excludes labels ending on or after each evaluation start, including both boundary-crossing sessions. Predictors use relative moving-average features, momentum, daily volatility, lagged returns, and a 200-session relative trend. Raw price levels are omitted. The first 199 sessions are warmup. Scalers fit only training rows.

The fixed search contains seven candidates: buy-and-hold; standardized Ridge regression with alpha 10 or 100; and Random Forest regression with 200 trees, depth 3, minimum leaf 50, seed 42. Each regressor uses either no buffer or a 0.001 expected-return buffer. Positions start with a long prior; predictions above the positive buffer request long, below the negative buffer request cash, and inside it retain the previous instruction. This hysteresis discourages unnecessary switching; it does not guarantee profits exceed costs.

Selection uses four expanding-training annual validation folds, 2020–2023. Models are frozen within each year. Each fold starts in cash and liquidates at its end, for every candidate including the benchmark; stitched validation wealth therefore includes annual restarts. The selection objective is highest compounded validation return after 5 bps per side. Ties favor the first candidate, buy-and-hold. No candidate is selected on 2024–2025 performance. Multiple-candidate selection still creates optimism in validation results; these are not independent performance estimates.

| Candidate | 2020–2023 walk-forward net return |
| --- | ---: |
| Buy-and-hold | 56.05% |
| Ridge alpha 10, no buffer | -7.24% |
| Ridge alpha 10, 0.001 buffer | 23.66% |
| Ridge alpha 100, no buffer | -9.86% |
| Ridge alpha 100, 0.001 buffer | 30.94% |
| Random Forest, no buffer | 2.64% |
| Random Forest, 0.001 buffer | 46.94% |

**Buy-and-hold wins the declared selection rule.** The best ML challenger is the buffered Random Forest. When fitted through pre-2024 data and evaluated descriptively on the already inspected 2024–2025 period, this challenger returns **45.74%**, with **-18.76%** maximum drawdown and **1.244** zero-risk-free Sharpe at 5 bps per side. This improves on the original ML strategies but remains below buy-and-hold's **48.91%** return and **1.304** Sharpe. The experiment has not demonstrated outperformance.

No untouched evaluation period exists in the current local snapshot: it ends in 2025 and its 2024–2025 segment was already inspected. The challenger configuration is now recorded for a future, separately sourced evaluation; no fresh-test claim is made. Do not repeatedly tune it against that future evaluation. A true prospective paper test also needs dated signals and archived input snapshots. The retrospective-adjustment, zero cash yield, simplistic execution/cost, small-sample and single-market limitations still apply. Thirteen tests now pass, including the executable label horizon, two-session label purging, 200-session feature causality and signal hysteresis.

## Fresh historical holdout: January–December 2026

The evaluation protocol was committed in `6e1837d` **before** downloading or inspecting the new data. `reports/fresh_evaluation_plan.json` freezes the endpoint, model artifact checksum, predictor list, buffer, execution rules, benchmark and costs. Run `python -m scripts.evaluate_fresh` to reproduce from the saved local snapshot; it reuses that snapshot rather than silently refreshing prices. The exact model bundle must match its recorded checksum. Neither training nor parameter selection occurs in this evaluator.

Yahoo data downloaded on 2026-12-19 provides 243 evaluation sessions, **2026-01-02 through 2026-12-18**, with 2025 used only for rolling-feature warmup. The original 2016–2025 source remains unchanged. The Random Forest challenger remains fitted only on pre-2024 observations. Its signal state is reset at the holdout start as specified in the protocol, and it is compared against the selected buy-and-hold fallback using the same delayed execution and final liquidation. These results are from newly accessed historical data, not a contemporaneously recorded prospective trading run.

| Frozen strategy | Cumulative net return | Maximum drawdown | Annualized Sharpe (rf=0) | One-way trades |
| --- | ---: | ---: | ---: | ---: |
| ML challenger | 6.8985% | -11.5663% | 0.5174 | 4 |
| Buy-and-hold | 6.8351% | -11.6187% | 0.5079 | 2 |

At the fixed 5-bps-per-side cost, the ML challenger leads by **0.0634 percentage points**, approximately 0.63 currency units per 1,000 initially invested. It was invested for 95.47% of sessions, compared with the execution-matched benchmark's 99.18%. This narrow advantage in one partial-year, single-ETF sample does **not** establish reliable or statistically significant outperformance; modest additional execution costs or data differences could erase it. No parameters were changed after seeing this holdout. It is now inspected and cannot serve as independent confirmation for subsequent tuning.

Committed `reports/fresh_evaluation_report.json` records metrics and the protocol, model and source checksums. Local `data/SPY_fresh_2026.csv` and its metadata preserve the downloaded snapshot; `results/fresh_predictions.csv` and `results/fresh_*_strategy.csv` preserve forecasts, signals and trading ledgers. Vendor-adjusted historical data remains retrospective. There is still no guarantee of future performance.

## Broader new-asset historical robustness test

`reports/broad_evaluation_plan.json` was frozen in commit `c0d1b53` before accessing this panel. The fixed universe is **VTI, QQQ, IWM, EFA, EEM, TLT, IEF, GLD, VNQ, HYG and LQD**, spanning domestic/international equities, government/corporate bonds, gold and real estate. Previously inspected SPY is excluded. No model fitting, threshold selection, asset removal or date-window adjustment occurs in the evaluator. Run `python -m scripts.evaluate_broad`; cached source snapshots are reused and checksummed. Missing assets or mismatched calendars cause failure instead of silent exclusion.

Each ETF has **745 sessions, 2024-01-02 through 2026-12-18**, totaling **8,195 asset-session observations**, with 2023 used for feature warmup only. The saved pre-2024 model is applied unchanged across assets. Both portfolios allocate equal initial capital to all 11 ETF sleeves, without rebalancing between sleeves. Each sleeve follows the previously frozen delayed execution, initial cash, final liquidation, and 5-bps-per-side cost rules. The benchmark remains continuously invested between its delayed entry and final liquidation. ETF distributions are reflected through provider-adjusted prices; cash earns zero.

| Portfolio | Cumulative net return | Maximum drawdown | Annualized Sharpe (rf=0) |
| --- | ---: | ---: | ---: |
| Frozen ML challenger | 27.46% | -9.64% | 0.848 |
| Buy-and-hold | 35.91% | -11.65% | 0.959 |

The ML portfolio trails by **8.45 percentage points**. It lags on **7 ETFs**, matches on **4**, and beats none; numerical differences below 0.00000001 percentage points count as ties.

| ETF | ML net return | Buy-and-hold | Difference (percentage points) |
| --- | ---: | ---: | ---: |
| VTI | 57.19% | 59.35% | -2.16 |
| QQQ | 43.69% | 72.48% | -28.79 |
| IWM | 40.16% | 41.95% | -1.79 |
| EFA | 22.02% | 44.04% | -22.02 |
| EEM | 36.40% | 54.15% | -17.74 |
| TLT | -7.38% | -7.38% | 0.00 |
| IEF | 5.74% | 5.74% | 0.00 |
| GLD | 63.94% | 76.42% | -12.48 |
| VNQ | 14.52% | 22.46% | -7.94 |
| HYG | 18.04% | 18.04% | 0.00 |
| LQD | 7.77% | 7.77% | 0.00 |

### Uncertainty and what the sample can establish

The predefined primary uncertainty calculation uses **10,000 paired circular-block bootstrap samples**, seed 42, block length 20 sessions. Identical date indices are sampled for ML, benchmark, and every asset, so correlated ETFs are not treated as independent replications. Resampled daily return vectors are compounded within each sleeve and terminal wealth is averaged across sleeves. The percentile 95% interval for ML minus benchmark cumulative return is **[-21.35, -0.03] percentage points**. The predefined longer-block sensitivity (60 sessions) gives **[-19.70, +0.27] points**. The latter includes zero; there is no robust positive edge, and even a statistical claim of underperformance depends on the dependence assumption.

These are conditional intervals for realized strategy-return vectors, not synthetic executable trading paths. They assume approximate stationarity and sufficiently short dependence, and do not correct for the full history of strategy research. Background on circular blocks and stationarity assumptions: [arch time-series bootstrap documentation](https://bashtage.github.io/arch/bootstrap/timeseries-bootstraps.html).

**8,195 rows are not 8,195 independent market experiments.** All ETFs share 745 trading dates and many share holdings or macroeconomic exposures. The period overlaps the earlier SPY evaluation, so the assets were new but the market regime was not wholly new. This is external-asset generalization evidence, not a longer untouched SPY track record. Testing on surviving, currently chosen ETFs also limits inference about a historical investable universe. The training domain is SPY; transferring the same model to other asset classes is an explicit robustness experiment, not evidence that it was trained for those assets.

There is no defensible universal row count that guarantees reliable performance. This broader test does **not** establish superiority; the earlier 0.0634-point SPY advantage did not generalize. More favorable-data searching would weaken the evidence. Further claims need a specified economically meaningful effect, a prospective testing protocol, and additional independent future market experience. This panel is now inspected and cannot be reused as an untouched confirmation after tuning. Retrospective adjustments and simplified execution/cost assumptions still apply.

Machine-readable results are in `reports/broad_evaluation_report.json`. Local `data/broad_holdout/` retains all 11 source snapshots and metadata. `results/broad_*` contains per-asset forecasts, trading ledgers, portfolio equity and a standalone interactive `broad_comparison.html`. Sixteen tests pass, including paired-bootstrap reproducibility, known compounding results, zero differences for identical strategies, and unchanged interval width when an asset is duplicated. Snapshot hashes, the frozen model hash, all 22 ledgers, date bounds and metric reconciliations were also checked.

## Dashboard, final checks and publication (Days 28–30)

Launch the read-only dashboard locally:

```bash
python -m streamlit run app.py
```

The default view compares the broad 11-ETF portfolio with buy-and-hold. Switch to the fresh SPY evaluation or original classification baselines. Interactive charts show recorded net equity and drawdown; ETF/model selectors expose historical forecasts, held positions, turnover and returns, with CSV/report downloads. Every view identifies its evaluation scope and limitations. No live trading or new model selection is performed. A clean checkout displays committed summary metrics; full charts and forecasts require generating the local data and ledgers. It never substitutes synthetic results.

For the original baselines, run the setup commands above. To reproduce the later research locally in order:

```bash
python -m scripts.research_improvements
python -m scripts.evaluate_fresh
python -m scripts.evaluate_broad
python -m scripts.audit_final
python -m scripts.make_publication_figures
python -m unittest discover -s tests
```

Exact fresh/broad replay requires the original local snapshots and the serialized challenger with the frozen checksum. Rebuilding an equivalent model on a different dependency version does not guarantee byte-identical serialization. The evaluator intentionally rejects a mismatched model rather than silently refitting. Because prices and model artifacts are excluded from Git, this is a code-and-recorded-results release rather than a fully self-contained archived replay; provider revisions may prevent obtaining identical historical inputs from a later download.

Day 29 checks include training-only scaler state, purged label boundaries, causal feature perturbation checks, execution timing, unchanged source/model hashes and previously uninspected holdouts. The detailed verification report is `reports/final_audit.json`. Seventeen automated tests pass, including the Streamlit dashboard across all three views. These checks do not certify every possible bias, and none establishes a reliable ML edge.

Day 30 materials are prepared: the repository contains methodology, limitations, reports and shareable aggregate performance charts in `docs/assets/`. Detailed source-price series and generated local ledgers remain excluded from Git. The approved published text is in `docs/linkedin_draft.txt`. The repository is public and the [LinkedIn demonstration post](https://www.linkedin.com/feed/update/urn:li:activity:7540472997405614080/) includes the broad performance comparison graph.

![Broad test aggregate results](docs/assets/broad_results.png)
