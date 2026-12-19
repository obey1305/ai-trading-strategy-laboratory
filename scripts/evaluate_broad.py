"""Frozen external-asset evaluation with synchronized paired block intervals."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import yfinance as yf
from trading.research import research_dataset, cost_aware_signals
from trading.models import long_or_cash
from trading.evaluation import performance
from trading.uncertainty import paired_block_interval

ROOT = Path(__file__).resolve().parents[1]


def snapshot(ticker, plan):
    folder = ROOT / 'data/broad_holdout'
    folder.mkdir(exist_ok=True)
    path, meta_path = folder / f'{ticker}.csv', folder / f'{ticker}.json'
    if path.exists():
        meta = json.loads(meta_path.read_text())
        if hashlib.sha256(path.read_bytes()).hexdigest() != meta['sha256']:
            raise ValueError(f'{ticker}: snapshot changed')
        return pd.read_csv(path, index_col='Date', parse_dates=True), meta
    frame = yf.download(ticker, start=plan['warmup_start'], end=plan['end_exclusive'],
                        auto_adjust=False, actions=True, progress=False, multi_level_index=False)
    if frame.empty or not {'Adj Close', 'Close', 'Volume'}.issubset(frame):
        raise ValueError(f'{ticker}: missing data; refusing to drop asset')
    if frame.index.max() >= pd.Timestamp(plan['end_exclusive']):
        raise ValueError(f'{ticker}: date beyond endpoint')
    frame.index.name = 'Date'
    frame.to_csv(path)
    meta = {'ticker': ticker, 'downloaded_utc': datetime.now(timezone.utc).isoformat(),
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'source': 'Yahoo Finance via yfinance, auto_adjust=False'}
    meta_path.write_text(json.dumps(meta, indent=2) + '\n')
    return frame, meta


def portfolio_returns(matrix):
    # Separate equal initial capital sleeves, no daily rebalancing or extra trades.
    wealth = (1 + matrix).cumprod().mean(axis=1)
    previous = wealth.shift(1, fill_value=1.0)
    return wealth / previous - 1


def main():
    plan_path = ROOT / 'reports/broad_evaluation_plan.json'
    plan = json.loads(plan_path.read_text())
    model_path = ROOT / 'results/research_best_ml_challenger.joblib'
    if hashlib.sha256(model_path.read_bytes()).hexdigest() != plan['model_sha256']:
        raise ValueError('Frozen model mismatch')
    bundle = joblib.load(model_path)
    if bundle['config'] != plan['config'] or bundle['features'] != plan['features'] or bundle['training_cutoff'] != plan['training_cutoff']:
        raise ValueError('Frozen configuration mismatch')
    report = {'plan_sha256': hashlib.sha256(plan_path.read_bytes()).hexdigest(),
              'model_sha256': plan['model_sha256'], 'assets': {},
              'scope': plan['purpose'], 'cost_bps_per_side': plan['cost_bps_per_side']}
    ml_returns, benchmark_returns, common_calendar = {}, {}, None
    for ticker in plan['tickers']:
        frame, metadata = snapshot(ticker, plan)
        data = research_dataset(frame)
        test = data.loc[plan['start_inclusive']:]
        if len(test) < 500 or test[plan['features']].isna().any().any():
            raise ValueError(f'{ticker}: short history or missing warmup')
        if common_calendar is None:
            common_calendar = test.index
        elif not common_calendar.equals(test.index):
            raise ValueError(f'{ticker}: calendar mismatch; no silent date dropping')
        expected = pd.Series(bundle['model'].predict(test[plan['features']]), index=test.index)
        instructions = cost_aware_signals(expected, plan['config']['band'])
        metrics = {'data': metadata}
        pd.DataFrame({'expected_return': expected, 'signal': instructions}).to_csv(ROOT / f'results/broad_{ticker}_predictions.csv', index_label='Date')
        for name, signals in [('ml', instructions), ('buy_and_hold', pd.Series(1, index=test.index))]:
            ledger = long_or_cash(test.return_1, signals, plan['cost_bps_per_side'])
            ledger.to_csv(ROOT / f'results/broad_{ticker}_{name}.csv', index_label='Date')
            metrics[name] = {**performance(ledger.net_return), 'one_way_trades': int(ledger.turnover.sum())}
            (ml_returns if name == 'ml' else benchmark_returns)[ticker] = ledger.net_return
        metrics['difference_percentage_points'] = (metrics['ml']['cumulative_return'] - metrics['buy_and_hold']['cumulative_return']) * 100
        if abs(metrics['difference_percentage_points']) < 1e-8:
            metrics['difference_percentage_points'] = 0.0
        report['assets'][ticker] = metrics
        print(f'{ticker}: {len(test)} sessions processed', flush=True)
    ml_matrix, benchmark_matrix = pd.DataFrame(ml_returns), pd.DataFrame(benchmark_returns)
    report['sessions'] = len(common_calendar)
    report['asset_session_observations'] = int(ml_matrix.size)
    report['first_date'], report['last_date'] = str(common_calendar.min().date()), str(common_calendar.max().date())
    report['assets_with_positive_difference'] = sum(x['difference_percentage_points'] > 0 for x in report['assets'].values())
    report['assets_with_negative_difference'] = sum(x['difference_percentage_points'] < 0 for x in report['assets'].values())
    report['assets_matching_benchmark'] = sum(x['difference_percentage_points'] == 0 for x in report['assets'].values())
    report['portfolio'] = {}
    for name, matrix in [('ml', ml_matrix), ('buy_and_hold', benchmark_matrix)]:
        returns = portfolio_returns(matrix)
        report['portfolio'][name] = performance(returns)
        pd.DataFrame({'net_return': returns, 'equity': (1 + returns).cumprod()}).to_csv(ROOT / f'results/broad_portfolio_{name}.csv', index_label='Date')
    settings = plan['bootstrap']
    report['paired_block_intervals'] = [paired_block_interval(ml_matrix, benchmark_matrix, block=block,
                                       replications=settings['replications'], seed=settings['seed'])
                                       for block in (settings['primary_block_sessions'], settings['sensitivity_block_sessions'])]
    report['limitations'] = ['External-asset test, not extra independent years for SPY',
        'Overlapping US stocks, correlated bonds and common market shocks; asset rows are not independent samples',
        'Single retrospectively selected universe and under three years; regime and survivorship limitations',
        'Block intervals assume approximate stationarity and finite-range dependence; block length is uncertain',
        'Resampling realized net return vectors is conditional inference, not simulated executable trading paths',
        'No adjustment for the wider history of strategy research; no guarantee of future performance',
        'Retrospectively adjusted prices and simplified costs; cash yield zero',
        'New assets were uninspected, but their calendar period overlaps prior SPY evaluation; not a new independent market regime',
        'Now inspected; do not tune and reuse this panel as an untouched test']
    text = json.dumps(report, indent=2, allow_nan=False) + '\n'
    (ROOT / 'reports/broad_evaluation_report.json').write_text(text)
    (ROOT / 'results/broad_evaluation_report.json').write_text(text)
    print(json.dumps({k: report[k] for k in ('sessions','asset_session_observations','assets_with_positive_difference','portfolio','paired_block_intervals')}, indent=2))


if __name__ == '__main__':
    main()
