"""Causal close-of-session predictors and chronological supervised datasets."""
import numpy as np
import pandas as pd

FEATURES = [
    'return_1', 'return_lag_1', 'sma_20', 'sma_50',
    'price_to_sma_20', 'price_to_sma_50',
    'momentum_5', 'momentum_20', 'volatility_20',
]


def build_dataset(frame):
    """Use prices through t for predictors; next observed session for labels.

    Zero next-session returns and the final unknown outcome have missing labels.
    """
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError('Expected a DatetimeIndex')
    if frame.empty or frame.index.hasnans or not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError('Dates must be nonempty, unique, and chronological')
    price = frame['Adj Close'].astype(float)
    if not np.isfinite(price).all() or (price <= 0).any():
        raise ValueError('Adjusted prices must be finite and positive')
    result = pd.DataFrame(index=frame.index)
    result['return_1'] = price.pct_change(fill_method=None)
    result['return_lag_1'] = result['return_1'].shift(1)
    for window in (20, 50):
        result[f'sma_{window}'] = price.rolling(window, min_periods=window).mean()
        result[f'price_to_sma_{window}'] = price / result[f'sma_{window}'] - 1
    for window in (5, 20):
        result[f'momentum_{window}'] = price.pct_change(window, fill_method=None)
    result['volatility_20'] = result['return_1'].rolling(20, min_periods=20).std(ddof=1)
    result['next_return'] = price.shift(-1) / price - 1
    result['target_date'] = pd.Series(frame.index, index=frame.index).shift(-1)
    result['target'] = pd.Series(pd.NA, index=frame.index, dtype='Int64')
    result.loc[result['next_return'] > 0, 'target'] = 1
    result.loc[result['next_return'] < 0, 'target'] = 0
    if np.isinf(result[FEATURES].to_numpy()).any():
        raise ValueError('Nonfinite feature calculation')
    return result


def chronological_split(dataset, cutoff='2024-01-01'):
    """Drop warmup/unknown labels and purge training labels crossing cutoff."""
    cutoff = pd.Timestamp(cutoff)
    eligible = dataset.dropna(subset=FEATURES + ['target', 'target_date'])
    before = eligible.loc[eligible.index < cutoff]
    train = before.loc[before['target_date'] < cutoff].copy()
    test = eligible.loc[eligible.index >= cutoff].copy()
    if train.empty or test.empty:
        raise ValueError('Both chronological partitions must contain examples')
    return train, test, len(before) - len(train)
