import unittest

import pandas as pd

from backtest import FEE, TAX, max_drawdown, simulate


def frame(closes, opens=None):
    df = pd.DataFrame({"close": closes, "open": opens or closes},
                      index=pd.date_range("2026-01-01", periods=len(closes)), dtype=float)
    return df.assign(chg=df["close"].pct_change() * 100)


class T(unittest.TestCase):
    def test_close_round_trip(self):
        # -3% 買 97;再跌不加碼;+3% 以上賣
        eq, tr = simulate(frame([100, 97, 90, 99]), 3, 3)
        self.assertEqual((tr[0]["buy"], tr[0]["sell"]), (97, 99))
        self.assertAlmostEqual(eq.iloc[-1], 99 / 97 * (1 - FEE - TAX) / (1 + FEE))

    def test_next_open_fill(self):
        _, tr = simulate(frame([100, 97, 97, 101, 102], [100, 99, 96, 98, 103]), 3, 3, "next_open")
        self.assertEqual((tr[0]["buy"], tr[0]["sell"]), (96, 103))

    def test_no_signal_and_open_position(self):
        self.assertEqual(simulate(frame([100, 98, 104]), 3, 3)[0].iloc[-1], 1)
        eq, tr = simulate(frame([100, 95, 96]), 3, 3)
        self.assertEqual(tr, [])
        self.assertAlmostEqual(eq.iloc[-1], 96 / 95 / (1 + FEE))

    def test_drawdown(self):
        self.assertAlmostEqual(max_drawdown(pd.Series([1.0, 2.0, 1.0, 3.0])), -0.5)


if __name__ == "__main__":
    unittest.main()
