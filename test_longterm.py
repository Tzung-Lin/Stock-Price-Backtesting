import unittest

import numpy as np
import pandas as pd

from longterm import breakout, dip, equity


def s(v):
    return pd.Series(v, index=pd.date_range("2020-01-01", periods=len(v)), dtype=float)


class T(unittest.TestCase):
    def test_dip_state(self):
        self.assertEqual(dip(s([100, 97, 98, 102, 103]), 3, 3).tolist(), [False, True, True, False, False])

    def test_trailing_state(self):
        self.assertEqual(dip(s([100, 97, 120, 107]), 3, 0, 10).tolist(), [False, True, True, False])

    def test_trade_happens_one_day_after_signal(self):
        # 第 1 日收盤出訊號,第 2 日收盤買進,只賺到第 3 日的漲幅
        eq = equity(s([100, 90, 99, 108.9]), np.array([0, 1, 1, 1], bool), 0, 0, cost=0.01)
        self.assertAlmostEqual(eq.iloc[-1], 1.09)

    def test_breakout(self):
        self.assertEqual(breakout(s([1, 1, 2, 2, 1, 1]), 2, 2).tolist(), [False, False, True, True, False, False])


if __name__ == "__main__":
    unittest.main()
