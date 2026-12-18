"""Train fixed baselines and compare on the predeclared test period."""
import hashlib
import json
from pathlib import Path
import joblib
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, roc_auc_score
from trading.features import FEATURES, build_dataset, chronological_split
from trading.models import make_models, long_or_cash

ROOT = Path(__file__).resolve().parents[1]


def main():
    source = ROOT / 'data/SPY_daily.csv'
    data = build_dataset(pd.read_csv(source, index_col='Date', parse_dates=True))
    train, test, _ = chronological_split(data)
    calendar = data.loc['2024-01-01':].dropna(subset=FEATURES)
    out = ROOT / 'results'
    out.mkdir(exist_ok=True)
    predictions = pd.DataFrame({'target': calendar.target, 'next_return': calendar.next_return})
    report = {'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
              'sklearn_version': sklearn.__version__, 'training_rows': len(train),
              'test_labeled_rows': len(test), 'strategy_sessions': len(calendar),
              'threshold': 0.5, 'cost_bps_per_side': 5, 'models': {}}
    majority = int(train.target.mode().iloc[0])
    report['constant_training_majority_accuracy'] = float((test.target == majority).mean())
    for name, model in make_models().items():
        model.fit(train[FEATURES], train.target.astype(int))
        probabilities = pd.Series(model.predict_proba(calendar[FEATURES])[:, 1], index=calendar.index)
        signals = (probabilities >= 0.5).astype(int)
        y = test.target.astype(int)
        predicted = signals.loc[test.index]
        strategy = long_or_cash(calendar.return_1, signals)
        strategy.to_csv(out / f'{name}_strategy.csv', index_label='Date')
        predictions[f'{name}_probability'] = probabilities
        predictions[f'{name}_prediction'] = signals
        report['models'][name] = {
            'accuracy': accuracy_score(y, predicted),
            'balanced_accuracy': balanced_accuracy_score(y, predicted),
            'roc_auc': roc_auc_score(y, probabilities.loc[test.index]),
            'confusion_matrix_actual_rows_predicted_columns_0_1': confusion_matrix(y, predicted, labels=[0, 1]).tolist(),
            'positive_predictions': int(predicted.sum()),
            'gross_strategy_return': float((1 + strategy.gross_return).prod() - 1),
            'net_strategy_return': float(strategy.equity.iloc[-1] - 1),
            'held_fraction': float(strategy.held_position.mean()),
            'one_way_trades': int(strategy.turnover.sum()),
        }
        joblib.dump({'model': model, 'features': FEATURES, 'training_end': str(train.index.max()),
                     'threshold': 0.5}, out / f'{name}.joblib')
    report['prediction_agreement'] = float((predictions.logistic_regression_prediction.loc[test.index] == predictions.random_forest_prediction.loc[test.index]).mean())
    predictions.to_csv(out / 'test_predictions.csv', index_label='Date')
    text = json.dumps(report, indent=2) + '\n'
    (out / 'model_report.json').write_text(text)
    (ROOT / 'reports/model_report.json').write_text(text)
    print(text)


if __name__ == '__main__':
    main()
