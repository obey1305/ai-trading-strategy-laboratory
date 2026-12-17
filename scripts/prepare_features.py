"""Run from the repository root with: python -m scripts.prepare_features."""
import hashlib
import json
from pathlib import Path
import pandas as pd
from trading.features import FEATURES, build_dataset, chronological_split

ROOT = Path(__file__).resolve().parents[1]


def main():
    source = ROOT / 'data/SPY_daily.csv'
    frame = pd.read_csv(source, index_col='Date', parse_dates=True)
    dataset = build_dataset(frame)
    train, test, purged = chronological_split(dataset)
    for name, part in [('SPY_features', dataset), ('train', train), ('test', test)]:
        part.to_csv(ROOT / f'data/{name}.csv', index_label='Date')
    def describe(part):
        return {'rows': len(part), 'first_date': str(part.index.min().date()),
                'last_date': str(part.index.max().date()),
                'target_counts': {str(k): int(v) for k, v in part.target.value_counts().items()}}
    report = {
        'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'features': FEATURES, 'cutoff': '2024-01-01',
        'source_rows': len(frame),
        'warmup_rows': int(dataset[FEATURES].isna().any(axis=1).sum()),
        'zero_return_labels_excluded': int(dataset.next_return.eq(0).sum()),
        'unknown_final_labels': int(dataset.next_return.isna().sum()),
        'purged_training_rows': purged, 'train': describe(train), 'test': describe(test),
    }
    (ROOT / 'results').mkdir(exist_ok=True)
    (ROOT / 'results/feature_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
