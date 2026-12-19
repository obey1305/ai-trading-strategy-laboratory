import unittest
import pandas as pd
import numpy as np
from trading.research import research_dataset, training_before, cost_aware_signals, RESEARCH_FEATURES


class ResearchTests(unittest.TestCase):
    def test_target_matches_executable_horizon_and_purge(self):
        index = pd.bdate_range('2018-01-01', periods=300)
        frame = pd.DataFrame({'Adj Close': np.arange(100., 400.)}, index=index)
        data = research_dataset(frame)
        self.assertAlmostEqual(data.executable_return.iloc[200], 302 / 301 - 1)
        train = training_before(data, index[250])
        self.assertEqual(train.index.max(), index[247])
        self.assertTrue((train.label_end < index[250]).all())
        changed = frame.copy(); changed.iloc[250:] = 9999
        pd.testing.assert_frame_equal(data.loc[:index[249], RESEARCH_FEATURES], research_dataset(changed).loc[:index[249], RESEARCH_FEATURES])

    def test_buffer_reduces_small_forecast_switches(self):
        expected = pd.Series([.0001, -.0001, .002, -.002, 0., .002])
        self.assertEqual(cost_aware_signals(expected, .001).tolist(), [1, 1, 1, 0, 0, 1])
