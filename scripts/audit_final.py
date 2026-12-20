"""Reconcile recorded sources, training boundaries and saved scaler state."""
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from trading.features import FEATURES, build_dataset, chronological_split
from trading.research import research_dataset, training_before, RESEARCH_FEATURES

ROOT = Path(__file__).resolve().parents[1]


def main():
    frame = pd.read_csv(ROOT / 'data/SPY_daily.csv', index_col='Date', parse_dates=True)
    original = json.loads((ROOT / 'reports/improvement_report.json').read_text())
    assert hashlib.sha256((ROOT / 'data/SPY_daily.csv').read_bytes()).hexdigest() == original['source_sha256']
    train, _, _ = chronological_split(build_dataset(frame))
    assert (train.target_date < pd.Timestamp('2024-01-01')).all()
    model = joblib.load(ROOT / 'results/logistic_regression.joblib')['model']
    np.testing.assert_allclose(model.named_steps['standardscaler'].mean_, train[FEATURES].mean().to_numpy())
    dataset = research_dataset(frame)
    training = training_before(dataset, pd.Timestamp('2024-01-01'))
    assert (training.label_end < pd.Timestamp('2024-01-01')).all()
    cutoff = frame.index[-100]
    changed = frame.copy()
    changed.loc[changed.index >= cutoff, 'Adj Close'] *= 10
    pd.testing.assert_frame_equal(dataset.loc[dataset.index < cutoff, RESEARCH_FEATURES], research_dataset(changed).loc[dataset.index < cutoff, RESEARCH_FEATURES])
    for scope in ('fresh', 'broad'):
        plan = json.loads((ROOT / f'reports/{scope}_evaluation_plan.json').read_text())
        expected = plan.get('model_sha256', plan.get('frozen_model_sha256'))
        assert hashlib.sha256((ROOT / 'results/research_best_ml_challenger.joblib').read_bytes()).hexdigest() == expected
    result = {'status': 'passed', 'checks': ['Original source checksum unchanged', 'Classification training label boundary purged',
        'Saved baseline scaler mean matches training rows only', 'Executable two-session training labels end before evaluation',
        'Future-price perturbation leaves past research features unchanged', 'Both fresh and broad evaluation plans match unchanged model artifact'],
        'test_command': 'python -m unittest discover -s tests',
        'limitations': ['These checks do not certify every possible bias', 'Historical adjusted prices are not archived point-in-time quotes',
                        'Fresh and external-asset holdouts are now inspected, not prospective tests', 'No reliable ML outperformance established']}
    (ROOT / 'reports/final_audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
