"""依「期初當時」市值分組,比較跌買漲賣在大型股與小型股的表現。

universe_20231117.csv 為證交所 2023-11-17 全部上市普通股 (含後來下市者) 與發行股數;
從中隨機抽樣,用當日收盤價計算市值分組,避免用現在的名單回頭挑股票。
用法: python smallcap.py [--sample 400] [--x 3 --y 3] [--slip 0.3] [--end 2026-12-23]
"""
import argparse
import random
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import add_common, average, buy_hold, limit_of, load, max_drawdown, simulate, window
from compare import exposure

START, DAYS = pd.Timestamp("2023-11-17"), 745
HERE = Path(__file__).parent
GROUPS = [0, 20, 100, 1000, np.inf]  # 億元
LABELS = ["微型 <20億", "小型 20-100億", "中型 100-1000億", "大型 >1000億"]


def try_load(code, end=None, days=DAYS, refresh=False):
    try:
        return load(code, days, refresh, end=end)
    except (urllib.error.HTTPError, KeyError, TypeError, ValueError):
        return None  # 多為已下市,Yahoo 無資料


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sample", type=int, default=400)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--x", type=float, default=3)
    p.add_argument("--y", type=float, default=3)
    add_common(p, slip=0.3)
    a = p.parse_args()

    uni = pd.read_csv(HERE / "universe_20231117.csv", dtype={"code": str})
    uni = uni.iloc[sorted(random.Random(a.seed).sample(range(len(uni)), min(a.sample, len(uni))))]
    with ThreadPoolExecutor(4) as pool:
        raw = dict(zip(uni.code, pool.map(lambda c: try_load(c, a.end, refresh=a.refresh), uni.code)))
    missing = [c for c, d in raw.items() if d is None or START not in d.index]
    print(f"抽樣 {len(raw)} 檔,無完整資料 {len(missing)} 檔: {' '.join(missing)}")

    rows, curves = [], {}
    for r in uni.itertuples():
        if r.code in missing:
            continue
        d = window(raw[r.code], len(raw[r.code]))
        cap = r.shares * d.raw_close[START] / 1e8
        d = d[d.index >= START]
        real = {"slip": a.slip, "limit": limit_of(r.code)}
        eq, fl = simulate(d, a.x, a.y, **real)
        ideal, _ = simulate(d, a.x, a.y, fill="close", slip=0)
        trail, _ = simulate(d, a.x, a.y, trail=15, **real)
        h = buy_hold(d)
        e = exposure(d, eq, fl)
        rows.append({"code": r.code, "name": r.name, "cap": cap, "last": d.index[-1].date(),
                     "maxchg": d.chg.abs().max(), "turnover_days": len(d), "sells": sum(f["side"] == "sell" for f in fl),
                     "strat": eq.iloc[-1] - 1, "ideal": ideal.iloc[-1] - 1,
                     "trail": trail.iloc[-1] - 1, "hold": h.iloc[-1] - 1, "static": e * (h.iloc[-1] - 1), "exp": e})
        curves[r.code] = (eq, h)
    t = pd.DataFrame(rows)
    t["group"] = pd.cut(t.cap, GROUPS, labels=LABELS)
    out = []
    for g, d in t.groupby("group", observed=True):
        m = d[["strat", "ideal", "trail", "hold", "static", "exp"]].mean() * 100
        out.append({"組別": g, "檔數": len(d), "策略": m.strat, "收盤成交無滑價": m.ideal,
                    "移動停損15": m.trail, "買進持有": m.hold, "同持股比例": m.static, "持股": m.exp,
                    "策略中位": d.strat.median() * 100, "持有中位": d.hold.median() * 100,
                    "勝持有": (d.strat > d.hold).mean() * 100, "策略虧損": (d.strat < 0).mean() * 100,
                    "策略MDD": max_drawdown(average([curves[c][0] for c in d.code])) * 100,
                    "持有MDD": max_drawdown(average([curves[c][1] for c in d.code])) * 100,
                    "每檔賣出": d.sells.mean()})
    print(f"{START.date()} 起,跌 {a.x:g}% 買、漲 {a.y:g}% 賣,次日開盤成交、滑價 {a.slip:g}%,單位 %")
    print(pd.DataFrame(out).round(1).to_string(index=False))
    t.to_csv(HERE / "results" / f"smallcap_x{a.x:g}_y{a.y:g}.csv", index=False)
    return t


if __name__ == "__main__":
    main()
