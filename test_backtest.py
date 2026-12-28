import unittest
from functools import partial

import pandas as pd

from backtest import FEE, TAX, average, benchmark, drop_unfinished, limit_of, max_drawdown, window
from backtest import simulate as real_simulate

simulate = partial(real_simulate, fill="close", slip=0)


def frame(closes, opens=None):
    df = pd.DataFrame({"close": closes, "open": opens or closes},
                      index=pd.date_range("2026-01-01", periods=len(closes)), dtype=float)
    return df.assign(chg=df["close"].pct_change() * 100)


class T(unittest.TestCase):
    def test_close_round_trip(self):
        # -3% 買 97;再跌不加碼;+3% 以上賣
        eq, tr = simulate(frame([100, 97, 90, 99]), 3, 3)
        self.assertEqual([t["price"] for t in tr], [97, 99])
        self.assertAlmostEqual(eq.iloc[-1], 99 / 97 * (1 - FEE - TAX) / (1 + FEE))

    def test_next_open_fill(self):
        _, tr = simulate(frame([100, 97, 97, 101, 102], [100, 99, 96, 98, 103]), 3, 3, fill="next_open")
        self.assertEqual([t["price"] for t in tr], [96, 103])

    def test_no_signal_and_open_position(self):
        self.assertEqual(simulate(frame([100, 98, 104]), 3, 3)[0].iloc[-1], 1)
        eq, tr = simulate(frame([100, 95, 96]), 3, 3)
        self.assertEqual([t["side"] for t in tr], ["buy"])
        self.assertAlmostEqual(eq.iloc[-1], 96 / 95 / (1 + FEE))

    def test_partial_buy_and_sell(self):
        # 買 50% -> 再跌加碼 50% -> 漲時賣一半,ret 以平均成本計
        eq, fl = simulate(frame([100, 90, 80, 100]), 5, 5, buy_pct=50, sell_pct=50)
        self.assertEqual([f["side"] for f in fl], ["buy", "buy", "sell"])
        q1 = 0.5 / (90 * (1 + FEE))
        a2 = (0.5 + q1 * 80) * 0.5
        q2 = a2 / (80 * (1 + FEE))
        got = (q1 + q2) / 2 * 100 * (1 - FEE - TAX)
        self.assertAlmostEqual(fl[1]["amount"], a2)
        self.assertAlmostEqual(fl[2]["ret"], got / ((0.5 + a2) / 2) - 1)
        self.assertAlmostEqual(eq.iloc[-1], 0.5 - a2 + got + (q1 + q2) / 2 * 100)

    def test_buy_capped_by_cash(self):
        _, fl = simulate(frame([100, 90, 80, 70]), 5, 5, buy_pct=60)
        self.assertEqual(len(fl), 2)  # 第三次已無現金
        self.assertAlmostEqual(sum(f["amount"] for f in fl), 1)

    def test_window_days(self):
        w = window(frame([100, 97, 90, 99]).drop(columns="chg"), 2)
        self.assertEqual(len(w), 2)
        self.assertAlmostEqual(w["chg"].iloc[0], (90 / 97 - 1) * 100)

    def test_benchmark_fills_missing_day(self):
        df = frame([100, 110, 120])
        self.assertEqual(benchmark(df.drop(df.index[1]), df.index).tolist(), [1, 1, 1.2])

    def test_average(self):
        eq = average([frame([1, 2])["close"], frame([1, 4])["close"]])
        self.assertEqual(eq.tolist(), [1, 3])

    def test_drop_unfinished_day(self):
        df = frame([1, 2, 3])
        for clock, n in (("13:20", 2), ("14:30", 3)):
            self.assertEqual(len(drop_unfinished(df, pd.Timestamp(f"2026-01-03 {clock}", tz="Asia/Taipei"))), n)

    def test_trailing_stop(self):
        # 97 買進,漲到 120 不賣,從高點回落 10% (108) 以下才全部賣出
        _, fl = simulate(frame([100, 97, 110, 120, 109, 107]), 3, 3, sell_pct=50, trail=10)
        self.assertEqual([(f["side"], f["price"]) for f in fl], [("buy", 97), ("sell", 107)])
        self.assertAlmostEqual(fl[1]["shares"], fl[0]["shares"])

    def test_trailing_peak_resets_after_exit(self):
        _, fl = simulate(frame([200, 190, 160, 150, 149]), 5, 3, trail=10)
        # 160 停損;150 再買進後,高點要重新起算
        self.assertEqual([(f["side"], f["price"]) for f in fl],
                         [("buy", 190), ("sell", 160), ("buy", 150)])

    def test_trend_filter(self):
        up = window(frame([100, 110, 130, 125]).drop(columns="chg"), 2, ma=3)
        down = window(frame([130, 120, 110, 105]).drop(columns="chg"), 2, ma=3)
        self.assertEqual(len(simulate(up, 3, 3)[1]), 1)
        self.assertEqual(simulate(down, 3, 3)[1], [])

    def test_threshold_tolerates_price_noise(self):
        for noise in (1 - 3e-7, 1 + 3e-7):  # 剛好跌 3%、剛好從高點回落 10%
            _, fl = simulate(frame([100, 97 * noise, 100, 90 * noise]), 3, 3, trail=10)
            self.assertEqual([f["side"] for f in fl], ["buy", "sell"])

    def test_slippage(self):
        _, fl = simulate(frame([100, 97, 100.5]), 3, 3, slip=1)
        self.assertAlmostEqual(fl[0]["price"], 97 * 1.01)
        self.assertAlmostEqual(fl[1]["price"], 100.5 * 0.99)

    def test_limit_down_delays_sell(self):
        df = frame([100, 95, 99, 90, 88, 91], [100, 95, 95, 89.1, 87, 90])
        run = partial(simulate, df, 3, 4, fill="next_open")
        self.assertEqual([f["price"] for f in run()[1]][:2], [95, 89.1])
        # 89.1 為跌停開盤,順延到隔日 87 才賣出
        self.assertEqual([f["price"] for f in run(limit=9.5)[1]][:2], [95, 87])

    def test_limit_up_cancels_buy(self):
        df = frame([100, 95, 104.5, 105], [100, 95, 104.5, 105])
        self.assertEqual(simulate(df, 3, 20, fill="next_open", limit=9.5)[1], [])

    def test_close_limit_down_cannot_sell(self):
        _, fl = simulate(frame([100, 95, 85.5, 85]), 5, 5, trail=5, limit=9.5)
        self.assertEqual([f["price"] for f in fl], [95, 85])

    def test_limit_of(self):
        self.assertEqual([limit_of(c) for c in ("2330", "005930.KS", "300750.SZ", "AAPL")],
                         [9.5, 29.5, 19.5, None])

    def test_drawdown(self):
        self.assertAlmostEqual(max_drawdown(pd.Series([1.0, 2.0, 1.0, 3.0])), -0.5)


if __name__ == "__main__":
    unittest.main()
