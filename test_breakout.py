import unittest

import numpy as np
import pandas as pd

import breakout as b
from backtest import FEE, TAX


def play(close, open_=None, rule=(2, 2), **kw):
    c = pd.DataFrame(close, index=pd.bdate_range("2026-02-02", periods=len(close)), dtype=float)
    o = pd.DataFrame(open_, index=c.index, dtype=float) if open_ is not None else c
    b.setup((o.to_numpy(), c.to_numpy(), c.index, {}), {rule: b.signals(c, *rule)}, c.pct_change().to_numpy())
    return b.run(rule, np.arange(c.shape[1]), np.arange(1, len(c)), 0, **kw)[0]


class T(unittest.TestCase):
    def test_enter_and_exit_next_open(self):
        # 第 2 列 10.5 創 2 日新高 -> 第 3 列開盤 11 買;第 4 列 10 跌破前 2 日低點 -> 第 5 列開盤 9.8 賣
        eq = play([[10], [10], [10.5], [11], [10], [9.5]], [[10], [10], [10], [11], [10.6], [9.8]])
        self.assertAlmostEqual(eq[-1], 9.8 / 11 / (1 + FEE) * (1 - FEE - TAX))

    def test_equal_high_is_not_a_breakout(self):
        self.assertEqual(play([[10], [10], [10 * (1 + 3e-7)], [11]])[-1], 1)

    def test_limit_up_open_cannot_buy(self):
        self.assertEqual(play([[10], [10], [10.5], [11.55]])[-1], 1)

    def test_slots_pick_strongest_and_share_cash(self):
        close = [[10, 10], [10, 10], [10.5, 10.8], [10.5, 10.8], [10.5, 11.8]]
        eq = play(close, slots=1)
        self.assertAlmostEqual(eq[-1], 11.8 / 10.8 / (1 + FEE))
        both = play(close)
        self.assertAlmostEqual(both[-1], (1 + 11.8 / 10.8) / 2 / (1 + FEE))


if __name__ == "__main__":
    unittest.main()
