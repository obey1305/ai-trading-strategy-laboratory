"""Small, fixed research search using only pre-2024 walk-forward folds."""
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from trading.features import build_dataset

RESEARCH_FEATURES = ['return_1', 'return_lag_1', 'price_to_sma_20', 'price_to_sma_50',
                     'momentum_5', 'momentum_20', 'volatility_20', 'trend_200']
CONFIGS = [{'model': 'buy_and_hold', 'band': 0.0}] + [
    {'model': name, 'band': band}
    for name in ('ridge_10', 'ridge_100', 'forest') for band in (0.0, 0.001)
]


def research_dataset(frame):
    result = build_dataset(frame)
    price = frame['Adj Close']
    result['trend_200'] = price / price.rolling(200).mean() - 1
    # Signal at t enters at t+1 close, earns the return ending t+2.
    result['executable_return'] = price.shift(-2) / price.shift(-1) - 1
    result['label_end'] = pd.Series(frame.index, index=frame.index).shift(-2)
    return result


def training_before(data, cutoff):
    return data.loc[(data.index < cutoff) & (data.label_end < cutoff)].dropna(
        subset=RESEARCH_FEATURES + ['executable_return'])


def make_regressor(name):
    if name.startswith('ridge_'):
        return make_pipeline(StandardScaler(), Ridge(alpha=float(name.split('_')[1])))
    if name == 'forest':
        return RandomForestRegressor(n_estimators=200, max_depth=3, min_samples_leaf=50,
                                     random_state=42, n_jobs=1)
    raise ValueError('Unknown model')


def cost_aware_signals(expected, band):
    """Hysteresis: long above band, cash below -band, otherwise retain state.

    Starts long as a buy-and-hold prior; band is a turnover buffer, not a
    guarantee that predicted returns cover realized round-trip trading costs.
    """
    if band < 0 or not np.isfinite(expected).all():
        raise ValueError('Invalid expected returns or band')
    state = 1
    values = []
    for value in expected:
        if value > band:
            state = 1
        elif value < -band:
            state = 0
        values.append(state)
    return pd.Series(values, index=expected.index, dtype=int)
