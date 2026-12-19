import unittest
import pandas as pd
from trading.evaluation import performance
from trading.models import long_or_cash


class EvaluationTests(unittest.TestCase):
    def test_drawdown_includes_initial_wealth(self):
        result = performance(pd.Series([-.2, .1]))
        self.assertAlmostEqual(result['maximum_drawdown'], -.2)
        self.assertAlmostEqual(result['cumulative_return'], -.12)

    def test_flat_cash_has_undefined_sharpe(self):
        self.assertIsNone(performance(pd.Series([0., 0.]))['annualized_sharpe_rf_zero'])

    def test_benchmark_costs_both_sides(self):
        ledger = long_or_cash(pd.Series([.9, .8, .1, .2]), pd.Series([1, 1, 1, 1]), 5)
        self.assertEqual(ledger.held_position.tolist(), [0, 0, 1, 1])
        self.assertEqual(ledger.turnover.sum(), 2)
        self.assertAlmostEqual(ledger.equity.iloc[-1], 1.1 * 1.2 * .9995 ** 2)

    def test_future_signals_cannot_change_earlier_returns(self):
        r = pd.Series([.1] * 8)
        a = pd.Series([1] * 8)
        b = a.copy(); b.iloc[4:] = 0
        pd.testing.assert_series_equal(long_or_cash(r, a).net_return.iloc[:5], long_or_cash(r, b).net_return.iloc[:5])
