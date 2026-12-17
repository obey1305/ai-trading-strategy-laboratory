# AI Trading Strategy Laboratory

Project 2 · Days 16–30 · Python, pandas, scikit-learn, Plotly

**Days 16–21 implemented.** This is an educational historical-data and feature-engineering foundation. Prediction models, backtesting, strategy comparisons, and risk/return evaluation are later steps; no profitable-strategy claim is made.

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python scripts/prepare_etf.py
python -m scripts.prepare_features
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

## Local outputs

- `data/SPY_daily.csv`: original OHLC, adjusted close, volume, corporate actions when returned, and calculated returns.
- `results/SPY_history.html`: interactive price, volume and return panels; Plotly embedded for offline viewing.
- `results/data_report.json`: source, time window, actual dates, download timestamp, adjustment policy, row count and CSV checksum.
- `data/SPY_features.csv`: all features and audit/target columns, including warmup and unknown rows.
- `data/train.csv` and `data/test.csv`: eligible chronological partitions, with audit/target columns retained.
- `results/feature_report.json`: feature names, source checksum, exclusions, split dates and label counts.

Yahoo prices and generated source-data figures remain local and are excluded from Git. Provider access and redistribution terms apply; this repository supplies code rather than redistributing prices. Source documentation: https://github.com/ranaroussi/yfinance and https://www.ssga.com/us/en/individual/etfs/state-street-spdr-sp-500-etf-trust-spy

`auto_adjust=False` is explicit: raw OHLC and provider-adjusted close remain separate. Returns use adjusted close to account for provider split/dividend adjustments; do not add dividends again to these returns. Adjusted history may be revised and is not point-in-time historical knowledge. Volume is reported traded shares, not turnover in dollars. Date gaps for nontrading sessions are expected; checks do not prove every expected exchange session is present.

Future modeling must preserve the chronological split, use walk-forward validation within training, training-only fitted transformations, lagged executable signals, transaction costs/slippage, and consistent buy-and-hold comparisons. Model training and backtesting have not yet been implemented. Historical data and charts are not investment advice or future-return forecasts.
