"""One fixed holdout evaluation; protocol is committed before data access."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import joblib
import pandas as pd
import yfinance as yf
from trading.research import research_dataset, cost_aware_signals
from trading.models import long_or_cash
from trading.evaluation import performance

ROOT = Path(__file__).resolve().parents[1]


def main():
    plan_path = ROOT / 'reports/fresh_evaluation_plan.json'
    plan = json.loads(plan_path.read_text())
    model_path = ROOT / 'results/research_best_ml_challenger.joblib'
    if hashlib.sha256(model_path.read_bytes()).hexdigest() != plan['frozen_model_sha256']:
        raise ValueError('Frozen model hash mismatch; no refitting allowed')
    bundle = joblib.load(model_path)
    if bundle['config'] != plan['config'] or bundle['features'] != plan['features']:
        raise ValueError('Frozen configuration mismatch')
    snapshot = ROOT / 'data/SPY_fresh_2026.csv'
    metadata_path = ROOT / 'data/SPY_fresh_2026_metadata.json'
    if snapshot.exists():
        frame = pd.read_csv(snapshot, index_col='Date', parse_dates=True)
        metadata = json.loads(metadata_path.read_text())
        if hashlib.sha256(snapshot.read_bytes()).hexdigest() != metadata['sha256']:
            raise ValueError('Snapshot hash mismatch')
    else:
        frame = yf.download('SPY', start=plan['warmup_start'], end=plan['end_exclusive'],
                            auto_adjust=False, actions=True, progress=False, multi_level_index=False)
        if frame.empty:
            raise RuntimeError('No fresh Yahoo data; evaluation cannot be completed')
        if not {'Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume'}.issubset(frame):
            raise ValueError('Missing source columns')
        if frame.index.max() >= pd.Timestamp(plan['end_exclusive']):
            raise ValueError('Source exceeds frozen endpoint')
        frame.index.name = 'Date'
        frame.to_csv(snapshot)
        metadata = {'downloaded_utc': datetime.now(timezone.utc).isoformat(),
                    'source': 'Yahoo Finance via yfinance, auto_adjust=False',
                    'sha256': hashlib.sha256(snapshot.read_bytes()).hexdigest()}
        metadata_path.write_text(json.dumps(metadata, indent=2) + '\n')
    data = research_dataset(frame)
    evaluation = data.loc[plan['start_inclusive']:].dropna(subset=plan['features'])
    if evaluation.empty or len(evaluation) < 20:
        raise ValueError('Insufficient fresh holdout sessions')
    if len(evaluation) != len(data.loc[plan['start_inclusive']:]):
        raise ValueError('Insufficient warmup or missing features in holdout')
    expected = pd.Series(bundle['model'].predict(evaluation[plan['features']]), index=evaluation.index)
    signals = cost_aware_signals(expected, plan['config']['band'])
    report = {'evaluation_type': plan['evaluation_type'], 'plan_sha256': hashlib.sha256(plan_path.read_bytes()).hexdigest(),
              'model_sha256': plan['frozen_model_sha256'], 'data': metadata,
              'config': plan['config'], 'first_date': str(evaluation.index.min().date()),
              'last_date': str(evaluation.index.max().date()), 'sessions': len(evaluation),
              'cost_bps_per_side': plan['cost_bps_per_side'], 'training_cutoff': bundle['training_cutoff'],
              'strategies': {}}
    for name, instructions in [('frozen_ml_challenger', signals),
                               ('buy_and_hold', pd.Series(1, index=evaluation.index))]:
        ledger = long_or_cash(evaluation.return_1, instructions, plan['cost_bps_per_side'])
        ledger.to_csv(ROOT / f'results/fresh_{name}_strategy.csv', index_label='Date')
        report['strategies'][name] = {**performance(ledger.net_return),
                                     'one_way_trades': int(ledger.turnover.sum()),
                                     'held_fraction': float(ledger.held_position.mean())}
    predictions = pd.DataFrame({'expected_executable_return': expected, 'signal': signals})
    predictions.to_csv(ROOT / 'results/fresh_predictions.csv', index_label='Date')
    ml = report['strategies']['frozen_ml_challenger']['cumulative_return']
    benchmark = report['strategies']['buy_and_hold']['cumulative_return']
    report['ml_minus_benchmark_return_percentage_points'] = (ml - benchmark) * 100
    report['ml_beats_benchmark_on_net_return'] = bool(ml > benchmark)
    report['limitations'] = ['Single ETF and less than one calendar year; no statistical significance claim',
                            'Historical provider-adjusted prices, not archived point-in-time quotes',
                            'Frozen model remains trained only before 2024; no fresh-period refit',
                            'This holdout is now inspected; do not reuse it for independent confirmation after tuning']
    text = json.dumps(report, indent=2, allow_nan=False) + '\n'
    (ROOT / 'reports/fresh_evaluation_report.json').write_text(text)
    (ROOT / 'results/fresh_evaluation_report.json').write_text(text)
    print(text)


if __name__ == '__main__':
    main()
