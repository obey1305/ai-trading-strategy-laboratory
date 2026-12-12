# AI Trading Strategy Laboratory

Project 2 · Days 16–30 · Python, pandas, scikit-learn, Plotly

**Days 16–18 implemented.** This is an educational historical-data foundation. Prediction models, backtesting, strategy comparisons, and risk/return evaluation are later steps; no profitable-strategy claim is made.

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python scripts/prepare_etf.py
```

Day 16: repository, isolated environment and pinned yfinance, pandas, scikit-learn and Plotly dependencies.

Day 17: download SPY daily history for 2016-01-01 (inclusive) to 2026-01-01 (exclusive). SPY tracks the S&P 500 and provides diversified US large-cap exposure; it is not the whole global or US equity market. A fixed completed-year range makes the initial exercise reproducible in scope. Source: Yahoo Finance through yfinance. No synthetic data are substituted if download fails.

Day 18: calculate `Daily_Return[t] = Adj_Close[t] / Adj_Close[t-1] - 1` and create an interactive standalone Plotly HTML with adjusted prices, reported share volume and daily returns. The first return stays missing. No forward-filling of prices/returns is performed.

## Local outputs

- `data/SPY_daily.csv`: original OHLC, adjusted close, volume, corporate actions when returned, and calculated returns.
- `results/SPY_history.html`: interactive price, volume and return panels; Plotly embedded for offline viewing.
- `results/data_report.json`: source, time window, actual dates, download timestamp, adjustment policy, row count and CSV checksum.

Yahoo prices and generated source-data figures remain local and are excluded from Git. Provider access and redistribution terms apply; this repository supplies code rather than redistributing prices. Source documentation: https://github.com/ranaroussi/yfinance and https://www.ssga.com/us/en/individual/etfs/state-street-spdr-sp-500-etf-trust-spy

`auto_adjust=False` is explicit: raw OHLC and provider-adjusted close remain separate. Returns use adjusted close to account for provider split/dividend adjustments; do not add dividends again to these returns. Adjusted history may be revised and is not point-in-time historical knowledge. Volume is reported traded shares, not turnover in dollars. Date gaps for nontrading sessions are expected; checks do not prove every expected exchange session is present.

Future modeling must use chronological/walk-forward splits, training-only fitted transformations, lagged executable signals, transaction costs/slippage, and consistent buy-and-hold comparisons. These have not yet been implemented. Historical data and charts are not investment advice or future-return forecasts.
