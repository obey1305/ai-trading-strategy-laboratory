"""Predeclared seven-candidate search; old test results are descriptive only."""
import hashlib
import json
from pathlib import Path
import joblib
import pandas as pd
from trading.research import (RESEARCH_FEATURES, CONFIGS, research_dataset,
                              training_before, make_regressor, cost_aware_signals)
from trading.models import long_or_cash
from trading.evaluation import performance

ROOT = Path(__file__).resolve().parents[1]


def candidate_signals(config, train, evaluation):
    if config['model'] == 'buy_and_hold':
        return pd.Series(1, index=evaluation.index), None
    model = make_regressor(config['model'])
    model.fit(train[RESEARCH_FEATURES], train.executable_return)
    expected = pd.Series(model.predict(evaluation[RESEARCH_FEATURES]), index=evaluation.index)
    return cost_aware_signals(expected, config['band']), model


def main():
    source = ROOT / 'data/SPY_daily.csv'
    data = research_dataset(pd.read_csv(source, index_col='Date', parse_dates=True))
    report = {'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
              'features': RESEARCH_FEATURES, 'selection_rule': 'Highest compounded net return across 2020-2023 walk-forward folds at 5 bps per side; ties favor first candidate (buy-and-hold)',
              'fold_policy': 'Expanding training, annual frozen model, label end strictly before fold start; cash start and liquidation each fold for all candidates',
              'candidates': []}
    for config in CONFIGS:
        returns, folds = [], []
        for year in range(2020, 2024):
            cutoff = pd.Timestamp(f'{year}-01-01')
            train = training_before(data, cutoff)
            evaluation = data.loc[(data.index >= cutoff) & (data.index < pd.Timestamp(f'{year+1}-01-01'))].dropna(subset=RESEARCH_FEATURES)
            signals, _ = candidate_signals(config, train, evaluation)
            ledger = long_or_cash(evaluation.return_1, signals, 5)
            returns.append(ledger.net_return)
            folds.append({'year': year, 'training_rows': len(train), 'latest_training_label': str(train.label_end.max().date()),
                          **performance(ledger.net_return), 'trades': int(ledger.turnover.sum())})
        report['candidates'].append({'config': config, 'folds': folds, 'aggregate': performance(pd.concat(returns))})
    chosen = max(report['candidates'], key=lambda x: x['aggregate']['cumulative_return'])
    report['selected'] = chosen['config']
    challenger = max((x for x in report['candidates'] if x['config']['model'] != 'buy_and_hold'),
                     key=lambda x: x['aggregate']['cumulative_return'])
    report['best_ml_challenger'] = challenger['config']
    # Only now access the already inspected 2024-2025 evaluation period.
    train = training_before(data, pd.Timestamp('2024-01-01'))
    evaluation = data.loc['2024-01-01':].dropna(subset=RESEARCH_FEATURES)
    report['old_test_descriptive_only'] = {}
    for name, config in [('selected', chosen['config']), ('best_ml_challenger', challenger['config']), ('buy_and_hold', CONFIGS[0])]:
        signals, model = candidate_signals(config, train, evaluation)
        sensitivities = {}
        for cost in (0, 5, 10, 25):
            ledger = long_or_cash(evaluation.return_1, signals, cost)
            sensitivities[str(cost)] = performance(ledger.net_return)
            if cost == 5:
                ledger.to_csv(ROOT / f'results/research_{name}_strategy.csv', index_label='Date')
        report['old_test_descriptive_only'][name] = sensitivities
        if name in ('selected', 'best_ml_challenger'):
            joblib.dump({'config': config, 'model': model, 'features': RESEARCH_FEATURES,
                         'training_cutoff': '2024-01-01'}, ROOT / f'results/research_{name}.joblib')
    text = json.dumps(report, indent=2, allow_nan=False) + '\n'
    (ROOT / 'reports/improvement_report.json').write_text(text)
    (ROOT / 'results/improvement_report.json').write_text(text)
    print(json.dumps({'selected': report['selected'], 'validation': [(x['config'], x['aggregate']) for x in report['candidates']],
                      'old_test': report['old_test_descriptive_only']}, indent=2))


if __name__ == '__main__':
    main()
