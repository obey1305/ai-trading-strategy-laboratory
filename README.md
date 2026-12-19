# AI Trading Strategy Laboratory

Project 2 · Days 16–30 · Python, pandas, scikit-learn, Plotly

**Days 16–27 implemented.** This educational project includes fixed baseline prediction models and a basic long-or-cash simulation. Includes a buy-and-hold comparison and basic risk metrics; no profitable-strategy claim is made.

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
