"""Evaluate fixed signals, consistent buy-and-hold, and assumed cost sensitivity."""
import hashlib
import json
from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
from trading.features import FEATURES, build_dataset
from trading.models import long_or_cash
from trading.evaluation import performance

ROOT = Path(__file__).resolve().parents[1]


def main():
    source = ROOT / 'data/SPY_daily.csv'
    training_report = json.loads((ROOT / 'results/model_report.json').read_text())
    if hashlib.sha256(source.read_bytes()).hexdigest() != training_report['source_sha256']:
        raise ValueError('Source changed; rerun feature preparation and model training')
    data = build_dataset(pd.read_csv(source, index_col='Date', parse_dates=True))
    calendar = data.loc['2024-01-01':].dropna(subset=FEATURES)
    predictions = pd.read_csv(ROOT / 'results/test_predictions.csv', index_col='Date', parse_dates=True)
    if not predictions.index.equals(calendar.index):
        raise ValueError('Prediction calendar mismatch')
    signals = {name: predictions[f'{name}_prediction'] for name in training_report['models']}
    # An always-long instruction uses the same initial execution delay and liquidation.
    signals['buy_and_hold'] = pd.Series(1, index=calendar.index)
    report = {'source_sha256': training_report['source_sha256'],
              'first_date': str(calendar.index.min().date()), 'last_date': str(calendar.index.max().date()),
              'sessions': len(calendar), 'annualization_sessions': 252, 'annual_risk_free_rate': 0,
              'benchmark_policy': 'Always-long signal; same next-close execution, initial cash delay, final-close liquidation and per-side costs as models',
              'strategies': {}}
    fig = go.Figure()
    for name, signal in signals.items():
        sensitivity = {}
        for cost in (0, 5, 10, 25):
            ledger = long_or_cash(calendar.return_1, signal, cost)
            sensitivity[str(cost)] = performance(ledger.net_return)
            if cost == 5:
                ledger['drawdown'] = ledger.equity / ledger.equity.cummax().clip(lower=1) - 1
                ledger.to_csv(ROOT / f'results/{name}_strategy.csv', index_label='Date')
                fig.add_trace(go.Scatter(x=ledger.index, y=ledger.equity, name=name))
        report['strategies'][name] = {'cost_sensitivity_bps_per_side': sensitivity}
    text = json.dumps(report, indent=2, allow_nan=False) + '\n'
    (ROOT / 'reports/strategy_report.json').write_text(text)
    (ROOT / 'results/strategy_report.json').write_text(text)
    fig.update_layout(title='SPY test-period equity after 5 bps per side', yaxis_title='Wealth per initial unit', xaxis_title='Session')
    fig.write_html(ROOT / 'results/strategy_comparison.html', include_plotlyjs=True)
    print(text)


if __name__ == '__main__':
    main()
