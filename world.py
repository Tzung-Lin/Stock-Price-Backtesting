"""各國大型權值股回測比較 (當地貨幣計價)。用法: python world.py [--days 125 750] [--x 3 --y 3] [--refresh]"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import (add_common, limit_of, FEE, STOCKS, TAX, average, benchmark, buy_hold, load,
                      max_drawdown, simulate, window)
from compare import exposure

# 市場: (股票, 大盤, 買賣各收的費率, 賣出另收的稅率)。費率為概估,會因券商而異。
# 大盤為不含股利的指數,但德國 DAX 含股利;中國以滬深 300 ETF (含股利) 代替。
MARKETS = {
    "臺灣": (list(STOCKS), "^TWII", FEE, TAX),
    "美國": ("AAPL MSFT NVDA GOOGL AMZN META AVGO TSLA JPM LLY".split(), "^GSPC", 0.0, 0.0),
    "日本": ([f"{c}.T" for c in "7203 8306 6758 6861 9984 8035 6501 9432 8058 7974".split()],
           "^N225", 0.0, 0.0),
    "韓國": ([f"{c}.KS" for c in "005930 000660 373220 207940 005380 000270 068270 105560 005490 035420".split()],
           "^KS11", 0.00015, 0.002),
    "香港": ([f"{c}.HK" for c in "0700 9988 3690 1810 0939 1398 0005 1299 0941 0388".split()],
           "^HSI", 0.0015, 0.0),
    "中國": ("600519.SS 601318.SS 600036.SS 601398.SS 300750.SZ 601899.SS 000333.SZ 002594.SZ 600900.SS 601288.SS".split(),
           "510300.SS", 0.00025, 0.0005),
    "德國": ([f"{c}.DE" for c in "SAP SIE ALV DTE MBG BMW BAS MUV2 IFX DBK".split()],
           "^GDAXI", 0.001, 0.0),
    "印度": ([f"{c}.NS" for c in "RELIANCE HDFCBANK TCS BHARTIARTL ICICIBANK INFY SBIN HINDUNILVR ITC LT".split()],
           "^NSEI", 0.0011, 0.0),
}
GRID = [1, 2, 3, 4, 5, 6]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--days", type=int, nargs="+", default=[125, 750])
    p.add_argument("--x", type=float, default=3)
    p.add_argument("--y", type=float, default=3)
    p.add_argument("--trail", type=float, default=15)
    add_common(p)
    a = p.parse_args()

    jobs = {c: False for m in MARKETS.values() for c in m[0]}
    jobs |= {c: True for m in MARKETS.values() for c in m[1:2]}
    with ThreadPoolExecutor(4) as pool:
        raw = dict(zip(jobs, pool.map(lambda c: load(c, max(a.days), a.refresh, jobs[c], a.end), jobs)))

    rows = []
    for days in a.days:
        for name, (codes, index, fee, tax) in MARKETS.items():
            data = {c: window(raw[c], days) for c in codes}
            hold = {c: buy_hold(d, fee) for c, d in data.items()}
            dates = average(hold.values()).index

            def run(x, y, trail=None):
                curves, same, exps = [], [], []
                for c, d in data.items():
                    eq, fl = simulate(d, x, y, trail=trail, fee=fee, tax=tax, slip=a.slip, limit=limit_of(c))
                    e = exposure(d, eq, fl)
                    curves.append(eq)
                    exps.append(e)
                    same.append(e * (hold[c].iloc[-1] - 1))
                eq = average(curves)
                return eq.iloc[-1] - 1, max_drawdown(eq), np.mean(exps), np.mean(same)

            ret, mdd, exp, same = run(a.x, a.y)
            t_ret, t_mdd, t_exp, _ = run(a.x, a.y, a.trail)
            h = average(hold.values())
            h_ret = h.iloc[-1] - 1
            market = benchmark(raw[index], dates)
            m_ret = market.iloc[-1] - 1
            grid = [run(x, y)[0] for x in GRID for y in GRID]
            rows.append({"days": days, "市場": name, "起": dates[0].date(), "迄": dates[-1].date(),
                         "策略": ret, "移動停損": t_ret, "買進持有": h_ret, "大盤": m_ret,
                         "同持股比例": same,
                         "策略持股": exp, "策略MDD": mdd, "停損MDD": t_mdd,
                         "持有MDD": max_drawdown(h), "大盤MDD": max_drawdown(market),
                         "36組勝持有": sum(g > h_ret for g in grid), "36組勝大盤": sum(g > m_ret for g in grid)})
    out = pd.DataFrame(rows)
    show = out.copy()
    for c in show.columns[4:-2]:
        show[c] = (show[c] * 100).round(1)
    print(f"跌 {a.x:g}% 買、漲 {a.y:g}% 賣;移動停損 {a.trail:g}%;單位 %")
    print(show.to_string(index=False))
    path = Path(__file__).parent / "results" / f"world_x{a.x:g}_y{a.y:g}.csv"
    path.parent.mkdir(exist_ok=True)
    out.to_csv(path, index=False)


if __name__ == "__main__":
    main()
