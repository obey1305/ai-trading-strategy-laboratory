import unittest
import numpy as np
import pandas as pd
from trading.features import build_dataset, chronological_split, FEATURES

class FeatureTests(unittest.TestCase):
 def frame(self):
  return pd.DataFrame({'Adj Close':np.arange(100.,180.)},index=pd.date_range('2020-01-01',periods=80,freq='B'))
 def test_features_do_not_change_when_future_prices_change(self):
  a=self.frame();b=a.copy();b.iloc[65:]=9999
  pd.testing.assert_frame_equal(build_dataset(a).loc[:a.index[64],FEATURES],build_dataset(b).loc[:a.index[64],FEATURES])
 def test_target_direction_zero_and_final_unknown(self):
  a=self.frame();a.iloc[-3:,0]=[200,200,100]
  d=build_dataset(a)
  self.assertTrue(pd.isna(d.iloc[-3]['target']))
  self.assertEqual(d.iloc[-2]['target'],0)
  self.assertTrue(pd.isna(d.iloc[-1]['target']))
 def test_split_purges_training_label_that_reaches_test(self):
  a=self.frame();d=build_dataset(a);train,test,purged=chronological_split(d,a.index[65])
  self.assertTrue((train['target_date']<test.index.min()).all())
  self.assertTrue((train.index<test.index.min()).all())
  self.assertEqual(purged,1)
 def test_known_momentum_and_warmup(self):
  d=build_dataset(self.frame())
  self.assertTrue(pd.isna(d.iloc[48]['sma_50']))
  self.assertAlmostEqual(d.iloc[49]['sma_50'],124.5)
  self.assertAlmostEqual(d.iloc[20]['momentum_20'],.2)
