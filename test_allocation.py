import unittest

import pandas as pd

from allocation import ETF_TAX, irr, simulate, underwater
from backtest import FEE


def series(values, dates):
    return pd.Series(values, index=pd.to_datetime(dates), dtype=float)


class T(unittest.TestCase):
    def test_yearly_rebalance_sells_winner(self):
        p = series([10, 20, 10], ["2025-12-01", "2026-01-02", "2026-01-05"])
        v, _ = simulate(p, 0.5, lump=1, rate=0, slip=0)
        stock = 0.5 / (1 + FEE) * 2
        excess = stock - (stock + 0.5) / 2
        self.assertAlmostEqual(v.iloc[-1], (stock - excess) / 2 + 0.5 + excess * (1 - FEE - ETF_TAX))

    def test_cash_interest(self):
        v, _ = simulate(series([1, 1], ["2025-02-01", "2026-02-01"]), 0, lump=1, rate=2)
        self.assertAlmostEqual(v.iloc[-1], 1.02)

    def test_monthly_contributions_stop_at_limit(self):
        p = series([10] * 4, ["2026-01-02", "2026-01-05", "2026-02-02", "2026-03-02"])
        self.assertEqual(simulate(p, 1, monthly=1, months=2)[1].tolist(), [1, 1, 2, 2])

    def test_irr(self):
        self.assertAlmostEqual(irr(1, 24, sum(1.08 ** (k / 12) for k in range(1, 25))), 0.08, places=6)
        self.assertAlmostEqual(irr(1, 24, 24), 0, places=6)

    def test_underwater(self):
        eq = series([1, 2, 1, 2, 3], ["2020-01-01", "2021-01-01", "2022-01-01", "2023-01-01", "2024-01-01"])
        self.assertAlmostEqual(underwater(eq), 2, places=1)


if __name__ == "__main__":
    unittest.main()
