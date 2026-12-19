"""Paired circular-block uncertainty for a fixed equal-capital portfolio."""
import numpy as np


def paired_block_interval(ml, benchmark, block=20, replications=10000, seed=42):
    """Resample realized return vectors, preserving pairs and cross-asset dates.

    This is conditional inference under stationary, weak-dependence assumptions,
    not synthetic executable trading paths or a strategy-selection correction.
    Arrays are sessions by assets. Each asset starts with equal capital, with
    no rebalancing between assets. Return difference is in percentage points.
    """
    ml, benchmark = np.asarray(ml, dtype=float), np.asarray(benchmark, dtype=float)
    if ml.ndim != 2 or ml.shape != benchmark.shape or not len(ml):
        raise ValueError('Expected matching nonempty session-by-asset matrices')
    if ml.shape[1] == 0 or not np.isfinite(ml).all() or not np.isfinite(benchmark).all() or (ml <= -1).any() or (benchmark <= -1).any():
        raise ValueError('Invalid returns')
    if not 1 <= block <= len(ml) or replications < 100:
        raise ValueError('Invalid block length or replication count')
    n = len(ml)
    rng = np.random.default_rng(seed)
    samples = np.empty(replications)
    log_ml, log_benchmark = np.log1p(ml), np.log1p(benchmark)
    for first in range(0, replications, 100):
        count = min(100, replications - first)
        starts = rng.integers(0, n, size=(count, (n + block - 1) // block))
        indices = ((starts[:, :, None] + np.arange(block)) % n).reshape(count, -1)[:, :n]
        ml_wealth = np.exp(log_ml[indices].sum(axis=1)).mean(axis=1)
        benchmark_wealth = np.exp(log_benchmark[indices].sum(axis=1)).mean(axis=1)
        samples[first:first+count] = (ml_wealth - benchmark_wealth) * 100
    observed = (np.exp(log_ml.sum(axis=0)).mean() - np.exp(log_benchmark.sum(axis=0)).mean()) * 100
    lower, upper = np.quantile(samples, [.025, .975])
    return {'observed_difference_percentage_points': float(observed),
            'percentile_95_interval_percentage_points': [float(lower), float(upper)],
            'block_sessions': block, 'replications': replications,
            'interval_entirely_above_zero': bool(lower > 0)}
