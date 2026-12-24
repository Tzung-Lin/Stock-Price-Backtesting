"""臺股權值股「跌 X% 買、漲 Y% 賣」回測。

規則:當日漲跌幅 (相對前一日收盤) <= -X% 且空手 -> 全額買進;>= +Y% 且持股 -> 全數賣出。
每檔股票各自獨立、起始資金相同、可買零碎股數。期末未平倉部位以收盤價計值。

用法: python backtest.py [--fill close|next_open] [--x 3 --y 3] [--refresh]
"""
import argparse
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

STOCKS = {
    "2330": "台積電", "2454": "聯發科", "2317": "鴻海", "2308": "台達電",
    "2382": "廣達", "3711": "日月光投控", "2303": "聯電", "2412": "中華電",
    "2881": "富邦金", "2882": "國泰金", "2891": "中信金", "2886": "兆豐金",
}
FEE = 0.001425  # 手續費,買賣各收一次 (未計券商折扣)
TAX = 0.003     # 證交稅,賣出時收
DATA = Path(__file__).parent / "data"


def get_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def fetch(code):
    """Yahoo 日線;open/close 為還原股利後價格,raw_close 為未還原收盤價。"""
    res = get_json(f"https://query1.finance.yahoo.com/v8/finance/chart/{code}.TW"
                   "?range=1y&interval=1d&events=div,split")["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame({"open": q["open"], "raw_close": q["close"],
                       "close": res["indicators"]["adjclose"][0]["adjclose"]})
    # Yahoo 會在休市日補上成交量為 0 的假資料 (如 2026-10-23),須剔除
    df = df[pd.Series(q["volume"]).fillna(0) > 0].copy()
    df["open"] *= df["close"] / df["raw_close"]
    ts = pd.to_datetime(res["timestamp"], unit="s", utc=True)[df.index]
    df.index = pd.DatetimeIndex(ts.tz_convert("Asia/Taipei").date, name="date")
    df = df.dropna()
    return df[~df.index.duplicated(keep="last")]


def load(code, refresh=False):
    path = DATA / f"{code}.csv"
    if refresh or not path.exists():
        DATA.mkdir(exist_ok=True)
        fetch(code).to_csv(path)
        time.sleep(0.5)
    return pd.read_csv(path, index_col="date", parse_dates=True)


def window(df, months=6):
    """最近 months 個月,並附上每日漲跌幅 (第一天也用得到前一日收盤)。"""
    df = df.assign(chg=df["close"].pct_change() * 100)
    return df[df.index > df.index[-1] - pd.DateOffset(months=months)]


def simulate(df, x, y, fill="close"):
    """回傳 (每日權益 Series, 交易清單)。起始資金為 1。"""
    cash, shares, pending, entry = 1.0, 0.0, None, None
    equity, trades = [], []
    eps = 1e-9

    def execute(side, date, price):
        nonlocal cash, shares, entry
        if side == "buy":
            entry = (date, price, cash)
            shares, cash = cash / (price * (1 + FEE)), 0.0
        else:
            cash, shares = shares * price * (1 - FEE - TAX), 0.0
            trades.append({"buy_date": entry[0], "buy": entry[1], "sell_date": date,
                           "sell": price, "ret": cash / entry[2] - 1})

    for date, o, c, chg in zip(df.index, df["open"], df["close"], df["chg"]):
        if pending:
            execute(pending, date, o)
            pending = None
        side = ("buy" if shares == 0 and chg <= -x + eps
                else "sell" if shares > 0 and chg >= y - eps else None)
        if side and fill == "close":
            execute(side, date, c)
        elif side:
            pending = side
        equity.append(cash + shares * c)
    return pd.Series(equity, index=df.index), trades


def buy_hold(df):
    """第一天收盤買進抱到最後,只計買進手續費 (與未平倉部位計法一致)。"""
    return df["close"] / df["close"].iloc[0] / (1 + FEE)


def max_drawdown(eq):
    peak = np.maximum.accumulate(np.r_[1.0, eq.to_numpy()])
    return (np.r_[1.0, eq.to_numpy()] / peak - 1).min()


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fill", choices=["close", "next_open"], default="close")
    p.add_argument("--x", type=float, default=3)
    p.add_argument("--y", type=float, default=3)
    p.add_argument("--grid", type=float, nargs="+", default=[1, 2, 3, 4, 5, 6])
    p.add_argument("--refresh", action="store_true", help="重新下載股價")
    a = p.parse_args()

    data = {c: window(load(c, a.refresh)) for c in STOCKS}
    print(f"成交方式: {a.fill}")
    for c, d in data.items():
        print(f"  {c} {STOCKS[c]}: {d.index[0].date()} ~ {d.index[-1].date()}, {len(d)} 日")

    rows = []
    for x in a.grid:
        for y in a.grid:
            for c, d in data.items():
                eq, tr = simulate(d, x, y, a.fill)
                rows.append({"X": x, "Y": y, "code": c, "ret": eq.iloc[-1] - 1,
                             "closed": len(tr), "wins": sum(t["ret"] > 0 for t in tr)})
    grid = pd.DataFrame(rows)
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    grid.to_csv(out / f"grid_{a.fill}.csv", index=False)
    bh = {c: buy_hold(d) for c, d in data.items()}
    bh_avg = np.mean([e.iloc[-1] - 1 for e in bh.values()])
    print(f"\n各檔平均報酬 % (列=X 跌幅, 欄=Y 漲幅);買進持有 = {bh_avg:.2%}")
    print((grid.pivot_table(index="X", columns="Y", values="ret") * 100).round(2).to_string())
    print("\n已平倉交易總筆數")
    print(grid.pivot_table(index="X", columns="Y", values="closed", aggfunc="sum").to_string())

    detail, trades = [], []
    for c, d in data.items():
        eq, tr = simulate(d, a.x, a.y, a.fill)
        trades += [{"code": c, **t} for t in tr]
        detail.append({"code": c, "name": STOCKS[c], "策略%": (eq.iloc[-1] - 1) * 100,
                       "持有%": (bh[c].iloc[-1] - 1) * 100, "策略MDD%": max_drawdown(eq) * 100,
                       "持有MDD%": max_drawdown(bh[c]) * 100, "平倉筆數": len(tr),
                       "獲利筆數": sum(t["ret"] > 0 for t in tr)})
    print(f"\n個股明細 X={a.x:g} Y={a.y:g}")
    print(pd.DataFrame(detail).round(2).to_string(index=False))
    pd.DataFrame(trades).to_csv(out / f"trades_{a.fill}.csv", index=False)


if __name__ == "__main__":
    main()
