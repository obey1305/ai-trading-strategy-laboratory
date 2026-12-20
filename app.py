"""Read-only dashboard for recorded historical experiments."""
import json
from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='Trading Strategy Laboratory', page_icon='📊', layout='wide')
st.title('AI Trading Strategy Laboratory')
st.caption('Historical research • Frozen evaluations • Returns after assumed trading costs')
st.info('The broader test did not establish an ML advantage over buy-and-hold. Educational research, not investment advice or live trading signals.')

scope = st.sidebar.selectbox('Recorded evaluation', ['New-asset robustness · 2024–2026', 'New SPY holdout · 2026', 'Original SPY baselines · 2024–2025'])
if scope.startswith('New-asset'):
    report = json.loads((ROOT / 'reports/broad_evaluation_report.json').read_text())
    groups = report['portfolio']
    specs = [('ML challenger', 'ml', 'broad_portfolio_ml.csv'), ('Buy-and-hold', 'buy_and_hold', 'broad_portfolio_buy_and_hold.csv')]
    st.subheader('11-ETF portfolio · equal initial capital, no cross-asset rebalancing')
    st.caption(f"{report['first_date']} – {report['last_date']} · {report['sessions']} common sessions · {report['asset_session_observations']:,} correlated asset-day observations")
    rows = [{'ETF': ticker, 'ML return': value['ml']['cumulative_return'], 'Buy-and-hold return': value['buy_and_hold']['cumulative_return'], 'Difference (pp)': value['difference_percentage_points']} for ticker, value in report['assets'].items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    ticker = st.sidebar.selectbox('ETF forecasts and positions', list(report['assets']))
    prediction_path = f'broad_{ticker}_predictions.csv'
    ledger_path = f'broad_{ticker}_ml.csv'
    st.caption('Paired block-bootstrap intervals for ML minus benchmark cumulative return: ' + '; '.join(f"{x['block_sessions']}-day blocks: [{x['percentile_95_interval_percentage_points'][0]:.2f}, {x['percentile_95_interval_percentage_points'][1]:.2f}] percentage points" for x in report['paired_block_intervals']))
    st.warning('New assets, overlapping market period. 8,195 rows are not independent trials. No positive edge was established.')
elif scope.startswith('New SPY'):
    report = json.loads((ROOT / 'reports/fresh_evaluation_report.json').read_text())
    groups = report['strategies']
    specs = [('ML challenger', 'frozen_ml_challenger', 'fresh_frozen_ml_challenger_strategy.csv'), ('Buy-and-hold', 'buy_and_hold', 'fresh_buy_and_hold_strategy.csv')]
    st.subheader('Previously uninspected SPY holdout · 2026')
    st.caption(f"{report['first_date']} – {report['last_date']} · {report['sessions']} sessions")
    st.warning('ML led by only 0.0634 percentage points. This small, single-period difference does not establish reliable outperformance. The period is now inspected.')
    prediction_path, ledger_path = 'fresh_predictions.csv', 'fresh_frozen_ml_challenger_strategy.csv'
else:
    report = json.loads((ROOT / 'reports/strategy_report.json').read_text())
    groups = {name: value['cost_sensitivity_bps_per_side']['5'] for name, value in report['strategies'].items()}
    specs = [('Logistic regression', 'logistic_regression', 'logistic_regression_strategy.csv'), ('Random Forest', 'random_forest', 'random_forest_strategy.csv'), ('Buy-and-hold', 'buy_and_hold', 'buy_and_hold_strategy.csv')]
    st.subheader('Original SPY classification baselines · 2024–2025')
    st.caption('Baseline target is next-session direction; execution delay means the traded horizon differs. The improved challenger aligns its target with executable returns.')
    name = st.sidebar.selectbox('Model positions', ['logistic_regression', 'random_forest'])
    prediction_path, ledger_path = 'test_predictions.csv', f'{name}_strategy.csv'

summary = pd.DataFrame([{'Strategy': label, 'Cumulative net return': groups[key]['cumulative_return'], 'Maximum drawdown': groups[key]['maximum_drawdown'], 'Sharpe (rf=0)': groups[key]['annualized_sharpe_rf_zero']} for label, key, _ in specs])
st.dataframe(summary.style.format({'Cumulative net return': '{:.2%}', 'Maximum drawdown': '{:.2%}', 'Sharpe (rf=0)': '{:.3f}'}), hide_index=True)


def local_csv(filename):
    path = ROOT / 'results' / filename
    return pd.read_csv(path, index_col='Date', parse_dates=True) if path.exists() else None


fig, drawdown = go.Figure(), go.Figure()
complete = True
for label, _, filename in specs:
    frame = local_csv(filename)
    if frame is None:
        complete = False
        continue
    equity = frame.equity
    fig.add_trace(go.Scatter(x=frame.index, y=equity, name=label))
    drawdown.add_trace(go.Scatter(x=frame.index, y=(equity / equity.cummax().clip(lower=1) - 1) * 100, name=label))
if complete:
    fig.update_layout(title='Recorded net equity', yaxis_title='Wealth per initial unit', xaxis_title='Session')
    drawdown.update_layout(title='Drawdown from prior peak', yaxis_title='Drawdown (%)', xaxis_title='Session')
    st.plotly_chart(fig, width='stretch')
    st.plotly_chart(drawdown, width='stretch')
else:
    st.info('Summary reports are available. Detailed charts require locally generated data; see the README reproduction commands. No data are fabricated.')

with st.expander('Historical forecasts, signals and executed positions', expanded=True):
    predictions, ledger = local_csv(prediction_path), local_csv(ledger_path)
    if predictions is not None and ledger is not None:
        limit = st.select_slider('Most recent sessions to inspect', options=[20, 60, 120, 'All'], value=60)
        details = predictions.join(ledger[['held_position', 'position_after_close', 'turnover', 'net_return']], how='left')
        st.dataframe(details if limit == 'All' else details.tail(limit))
        st.download_button('Download recorded forecasts and positions', details.to_csv(index_label='Date'), 'historical_forecasts.csv', 'text/csv')
        st.caption('Forecast at close t → instruction executes at close t+1 → position first earns the return ending t+2. Instruction, held position, and position after close are different columns. Forecasts are historical, not live recommendations.')
    else:
        st.info('Generate local predictions and ledgers to inspect the recorded forecasts.')

with st.expander('Methodology and limitations'):
    st.markdown('''- Fixed cost: **5 basis points per side**, including final liquidation; cash yield and risk-free rate assumed zero.
- Sharpe uses daily sample standard deviation and 252-session annualization. Drawdown includes initial wealth.
- Improved model: fixed pre-2024 Random Forest regressor, 0.001 hysteresis buffer; no refit during holdout testing.
- Features use completed daily prices; training labels crossing split boundaries are purged; scaler fits training only.
- Provider-adjusted history can be revised. This is not a fully point-in-time or prospective trading test.
- Correlated assets, limited regimes, surviving ETF selection, simplified fills and costs limit the conclusions.
- All displayed periods are now inspected. Tuning against them invalidates fresh-test claims.''')
st.download_button('Download evaluation report', json.dumps(report, indent=2), 'evaluation_report.json', 'application/json')
