"""Fixed baseline models and delayed close-to-close research strategy."""
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


def make_models():
    return {
        'logistic_regression': make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, random_state=42)),
        'random_forest': RandomForestClassifier(n_estimators=300, max_depth=5, min_samples_leaf=20, random_state=42, n_jobs=1),
    }


def long_or_cash(returns, signals, cost_bps=5.0):
    """Signal at close t executes at close t+1, earns return ending t+2.

    Starts in cash. Costs are per unit of portfolio turnover at each close,
    after that session's return. Liquidate at the final close. Cash earns zero.
    """
    if returns.empty or not returns.index.equals(signals.index) or not returns.index.is_unique or not returns.index.is_monotonic_increasing:
        raise ValueError('Returns and signals must share a nonempty chronological unique index')
    if not np.isfinite(returns).all() or (returns <= -1).any():
        raise ValueError('Invalid returns')
    if not signals.isin([0, 1]).all() or not np.isfinite(cost_bps) or not 0 <= cost_bps < 10000:
        raise ValueError('Invalid signals or cost')
    held = signals.shift(2, fill_value=0).astype(int)
    at_close = signals.shift(1, fill_value=0).astype(int)
    at_close.iloc[-1] = 0
    turnover = (at_close - held).abs()
    gross = held * returns
    net = (1 + gross) * (1 - turnover * cost_bps / 10000) - 1
    return pd.DataFrame({'signal': signals, 'held_position': held, 'position_after_close': at_close,
                         'turnover': turnover, 'gross_return': gross, 'net_return': net,
                         'equity': (1 + net).cumprod()})
