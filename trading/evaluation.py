"""Daily research performance metrics; cash/risk-free return assumed zero."""
import numpy as np
import pandas as pd


def performance(returns):
    if returns.empty or not np.isfinite(returns).all() or (returns <= -1).any():
        raise ValueError('Expected finite daily returns greater than -1')
    equity = (1 + returns).cumprod()
    # Include initial wealth so a loss on day one counts as a drawdown.
    peak = equity.cummax().clip(lower=1.0)
    volatility = returns.std(ddof=1)
    sharpe = None if pd.isna(volatility) or volatility <= 1e-15 else float(np.sqrt(252) * returns.mean() / volatility)
    return {'cumulative_return': float(equity.iloc[-1] - 1),
            'maximum_drawdown': float((equity / peak - 1).min()),
            'annualized_sharpe_rf_zero': sharpe}
