"""比較原策略、移動停損、趨勢條件與大盤。用法: python compare.py [--days 125 750 1250] [--x 3 --y 3]"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import (add_common, limit_of, ETF, FEE, STOCKS, TAIEX, average, benchmark, buy_hold,
                      load, max_drawdown, simulate, window)


def exposure(df, equity, fills):
    """每日持股市值佔總資產比例的平均。"""
    qty = pd.Series(0.0, index=df.index)
    for f in fills:
        qty[f["date"]] += f["shares"] if f["side"] == "buy" else -f["shares"]
    return (qty.cumsum() * df["close"] / equity).mean()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--days", type=int, nargs="+", default=[125, 750, 1250])
    p.add_argument("--x", type=float, default=3)
    p.add_argument("--y", type=float, default=3)
    p.add_argument("--trails", type=float, nargs="+", default=[10, 15, 20])
    p.add_argument("--mas", type=int, nargs="+", default=[60, 120])
    add_common(p)
    a = p.parse_args()

    need = max(a.days) + max(a.mas)
    raw = {c: load(c, need, a.refresh, end=a.end) for c in [*STOCKS, TAIEX, ETF]}
    rows = []
    for days in a.days:
        plain = {c: window(raw[c], days) for c in STOCKS}
        hold = {c: buy_hold(d) for c, d in plain.items()}
        dates = average(hold.values()).index
        span = f"{dates[0].date()}~{dates[-1].date()}"

        def add(name, fill, eq, **extra):
            rows.append({"days": days, "span": span, "fill": fill, "strategy": name,
                         "ret%": (eq.iloc[-1] - 1) * 100, "mdd%": max_drawdown(eq) * 100, **extra})

        add("同股買進持有", "-", average(hold.values()))
        add("加權指數(不含息)", "-", benchmark(raw[TAIEX], dates))
        add("0050(含息)", "-", benchmark(raw[ETF], dates, FEE))
        for ma in [0, *a.mas]:
            data = {c: window(raw[c], days, ma) for c in STOCKS}
            for trail in [None, *a.trails]:
                name = (f"停損{trail:g}%" if trail else f"漲{a.y:g}%賣") + (f"+MA{ma}" if ma else "")
                for fill in ("close", "next_open"):
                    curves, exps, same, sells = [], [], [], 0
                    for c, d in data.items():
                        eq, fl = simulate(d, a.x, a.y, fill, trail=trail, slip=a.slip, limit=limit_of(c))
                        e = exposure(d, eq, fl)
                        curves.append(eq)
                        exps.append(e)
                        same.append(e * (hold[c].iloc[-1] - 1) * 100)
                        sells += sum(f["side"] == "sell" for f in fl)
                    # 同持股比例: 期初就買進相同比例的股票並一直持有,用來判斷擇時有沒有幫助
                    add(name, fill, average(curves), **{"持股%": np.mean(exps) * 100,
                        "同持股比例%": np.mean(same), "賣出筆數": sells})
    out = pd.DataFrame(rows)
    for (days, span), g in out.groupby(["days", "span"], sort=False):
        print(f"\n=== {days} 日 {span} (X={a.x:g}) ===")
        print(g.drop(columns=["days", "span"]).round(1).to_string(index=False, na_rep="-"))
    path = Path(__file__).parent / "results" / f"compare_x{a.x:g}_y{a.y:g}.csv"
    path.parent.mkdir(exist_ok=True)
    out.to_csv(path, index=False)


if __name__ == "__main__":
    main()
