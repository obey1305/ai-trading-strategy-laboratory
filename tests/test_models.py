import unittest
import numpy as np
import pandas as pd
from trading.models import long_or_cash, make_models


class ModelTests(unittest.TestCase):
    def test_execution_lag_and_liquidation(self):
        dates = pd.date_range('2024-01-01', periods=4)
        result = long_or_cash(pd.Series([.9, .8, .1, .2], index=dates), pd.Series([1, 0, 1, 1], index=dates), 10)
        self.assertEqual(result.held_position.tolist(), [0, 0, 1, 0])
        self.assertEqual(result.turnover.tolist(), [0, 1, 1, 0])
        self.assertAlmostEqual(result.equity.iloc[-1], 1.1 * .999 ** 2)

    def test_cash_and_invalid_alignment(self):
        r = pd.Series([.1, -.2, .3])
        self.assertTrue((long_or_cash(r, pd.Series([0, 0, 0])).equity == 1).all())
        with self.assertRaises(ValueError):
            long_or_cash(r, pd.Series([1, 0]))

    def test_scaler_fits_only_supplied_training_rows(self):
        x = pd.DataFrame({'x': [0., 1., 2., 3.]})
        model = make_models()['logistic_regression']
        model.fit(x, [0, 0, 1, 1])
        model.predict(pd.DataFrame({'x': [1000.]}))
        np.testing.assert_allclose(model.named_steps['standardscaler'].mean_, [1.5])
