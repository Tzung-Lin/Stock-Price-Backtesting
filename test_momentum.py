import unittest

import numpy as np
import pandas as pd

import momentum as m
from backtest import FEE, TAX


def prepare(close, open_=None, start="2026-01-29"):
    c = pd.DataFrame(close, index=pd.bdate_range(start, periods=len(close)), dtype=float)
    o = pd.DataFrame(open_, index=c.index, dtype=float) if open_ is not None else c
    m.setup(o.to_numpy(), c.to_numpy(), c.index, {})
    return m.O, m.C, m.F


class T(unittest.TestCase):
    # 2026-01-29、01-30 為 1 月,之後為 2 月:第 1 列買進,第 2 列 (2/2) 換股
    def test_switch_at_month_start_with_costs(self):
        args = prepare([[10, 10], [10, 10], [11, 10], [11, 10.5]])
        eq, _ = m.run(*args, np.array([1, 2, 3]), lambda t: [0] if t == 0 else [1], slip=0)
        self.assertAlmostEqual(eq[-1], 1 / (1 + FEE) * 1.1 * (1 - FEE - TAX) / (1 + FEE) * 1.05)

    def test_limit_down_delays_sale(self):
        args = prepare([[10, 10], [10, 10], [9, 10], [8.5, 10]])
        eq, _ = m.run(*args, np.array([1, 2, 3]), lambda t: [0] if t == 0 else [1], slip=0)
        self.assertAlmostEqual(eq[-1], 0.85 / (1 + FEE) * (1 - FEE - TAX))

    def test_limit_up_cannot_buy(self):
        args = prepare([[10], [11], [12]])
        eq, _ = m.run(*args, np.array([1]), lambda t: [0], slip=0)
        self.assertEqual(eq[-1], 1)

    def test_delisted_keeps_last_value(self):
        args = prepare([[10, 10], [10, 10], [np.nan, 10], [np.nan, 10]])
        eq, _ = m.run(*args, np.array([1, 2, 3]), lambda t: [0] if t == 0 else [1], slip=0)
        self.assertAlmostEqual(eq[-1], 1 / (1 + FEE) * (1 - FEE - TAX) / (1 + FEE))

    def test_daily_market_filter_goes_to_cash_and_back(self):
        args = prepare([[10], [10], [11], [10.5], [10], [10.5]], start="2026-02-02")
        risk = np.array([True, True, False, True, True, True])  # 第 2 列收盤轉弱,第 3 列轉強
        eq, _ = m.run(*args, np.arange(1, 6), lambda t: [0], slip=0, risk=risk, daily=True)
        self.assertAlmostEqual(eq[-1], 1.05 / (1 + FEE) * (1 - FEE - TAX) / (1 + FEE) * 1.05)

    def test_monthly_market_filter_waits_for_month_start(self):
        args = prepare([[10], [10], [9.8], [9.5]])
        risk = np.array([True, False, False, False])
        eq, _ = m.run(*args, np.arange(1, 4), lambda t: [0], slip=0, risk=risk)
        self.assertAlmostEqual(eq[-1], 0.98 / (1 + FEE) * (1 - FEE - TAX))

    def test_scores_use_only_past(self):
        c = pd.DataFrame({"a": np.arange(1.0, 101)})
        s = m.scores(c, 1, 1)
        self.assertAlmostEqual(s[60, 0], c.a[39] / c.a[18] - 1)

    def test_clean_capital_reduction(self):
        d = pd.DataFrame({"open": [10, 20, 21], "close": [10, 20, 22]}, index=pd.date_range("2026-01-01", periods=3), dtype=float)
        o, c = m.clean(d)
        self.assertEqual(c.round(6).tolist(), [10, 10, 11])
        self.assertAlmostEqual(o.iloc[2], 10.5)


if __name__ == "__main__":
    unittest.main()
