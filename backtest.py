"""臺股權值股「跌 X% 買、漲 Y% 賣」回測。

規則:當日漲跌幅 (相對前一日收盤) <= -X% 就買進,>= +Y% 就賣出。
  買進金額 = 當下總資產 (現金 + 持股市值) 的 buy-pct%,現金不足則買到用完;持股中再跌會加碼。
  賣出股數 = 當下持股的 sell-pct%。
每檔股票各自獨立、起始資金相同、可買零碎股數。期末未平倉部位以收盤價計值。

用法: python backtest.py [--days 125] [--x 3 --y 3] [--buy-pct 100] [--sell-pct 100]
                         [--fill close|next_open] [--refresh]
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


def fetch(code, days):
    """Yahoo 日線;open/close 為還原股利後價格,raw_close 為未還原收盤價。"""
    end = int(time.time())
    start = end - int(days * 1.6 + 30) * 86400  # 一年約 245 個交易日,多抓一些備用
    res = get_json(f"https://query1.finance.yahoo.com/v8/finance/chart/{code}.TW"
                   f"?period1={start}&period2={end}&interval=1d&events=div,split")["chart"]["result"][0]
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


def load(code, days, refresh=False):
    """讀取快取;沒有快取或天數不夠時重新下載。"""
    path = DATA / f"{code}.csv"
    if not refresh and path.exists():
        df = pd.read_csv(path, index_col="date", parse_dates=True)
        if len(df) > days:
            return df
    DATA.mkdir(exist_ok=True)
    fetch(code, days).to_csv(path)
    time.sleep(0.5)
    return pd.read_csv(path, index_col="date", parse_dates=True)


def window(df, days):
    """最近 days 個交易日,並附上每日漲跌幅 (第一天也用得到前一日收盤)。"""
    return df.assign(chg=df["close"].pct_change() * 100).iloc[1:].tail(days)


def simulate(df, x, y, fill="close", buy_pct=100, sell_pct=100):
    """回傳 (每日權益 Series, 成交紀錄)。起始資金為 1。

    賣出紀錄的 ret 是相對平均成本的報酬,已含買賣手續費與證交稅。
    """
    cash, shares, cost, pending = 1.0, 0.0, 0.0, None  # cost: 目前持股的總成本
    equity, fills = [], []
    eps = 1e-9

    def execute(side, date, price):
        nonlocal cash, shares, cost
        if side == "buy":
            amount = min((cash + shares * price) * buy_pct / 100, cash)
            qty, ret = amount / (price * (1 + FEE)), None
            cash, shares, cost = cash - amount, shares + qty, cost + amount
        else:
            qty = shares * sell_pct / 100
            amount, sold_cost = qty * price * (1 - FEE - TAX), cost * sell_pct / 100
            ret = amount / sold_cost - 1
            cash, shares, cost = cash + amount, shares - qty, cost - sold_cost
        fills.append({"date": date, "side": side, "price": price, "shares": qty,
                      "amount": amount, "ret": ret})

    for date, o, c, chg in zip(df.index, df["open"], df["close"], df["chg"]):
        if pending:
            execute(pending, date, o)
            pending = None
        side = ("buy" if cash > eps and chg <= -x + eps
                else "sell" if shares > eps and chg >= y - eps else None)
        if side and fill == "close":
            execute(side, date, c)
        elif side:
            pending = side
        equity.append(cash + shares * c)
    return pd.Series(equity, index=df.index), fills


def buy_hold(df):
    """第一天收盤買進抱到最後,只計買進手續費 (與未平倉部位計法一致)。"""
    return df["close"] / df["close"].iloc[0] / (1 + FEE)


def max_drawdown(eq):
    peak = np.maximum.accumulate(np.r_[1.0, eq.to_numpy()])
    return (np.r_[1.0, eq.to_numpy()] / peak - 1).min()


def percent(text):
    v = float(text)
    if not 0 < v <= 100:
        raise argparse.ArgumentTypeError("須大於 0 且不超過 100")
    return v


def day_count(text):
    v = int(text)
    if v < 1:
        raise argparse.ArgumentTypeError("須為正整數")
    return v


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fill", choices=["close", "next_open"], default="close")
    p.add_argument("--x", type=float, default=3)
    p.add_argument("--y", type=float, default=3)
    p.add_argument("--days", type=day_count, default=125, help="回測交易日數 (預設 125,約半年)")
    p.add_argument("--buy-pct", type=percent, default=100, help="每次買進佔當下總資產的 %%")
    p.add_argument("--sell-pct", type=percent, default=100, help="每次賣出佔當下持股的 %%")
    p.add_argument("--grid", type=float, nargs="+", default=[1, 2, 3, 4, 5, 6])
    p.add_argument("--refresh", action="store_true", help="重新下載股價")
    a = p.parse_args()

    data = {c: window(load(c, a.days, a.refresh), a.days) for c in STOCKS}
    args = (a.fill, a.buy_pct, a.sell_pct)
    tag = f"{a.fill}_d{a.days}_b{a.buy_pct:g}_s{a.sell_pct:g}"
    print(f"成交方式: {a.fill}, 每次買進 {a.buy_pct:g}%, 每次賣出 {a.sell_pct:g}%")
    for c, d in data.items():
        print(f"  {c} {STOCKS[c]}: {d.index[0].date()} ~ {d.index[-1].date()}, {len(d)} 日"
              + (f"  ** 資料不足 {a.days} 日" if len(d) < a.days else ""))

    rows = []
    for x in a.grid:
        for y in a.grid:
            for c, d in data.items():
                eq, fl = simulate(d, x, y, *args)
                sells = [f["ret"] for f in fl if f["side"] == "sell"]
                rows.append({"X": x, "Y": y, "code": c, "ret": eq.iloc[-1] - 1,
                             "buys": len(fl) - len(sells), "sells": len(sells),
                             "wins": sum(v > 0 for v in sells)})
    grid = pd.DataFrame(rows)
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    grid.to_csv(out / f"grid_{tag}.csv", index=False)
    bh = {c: buy_hold(d) for c, d in data.items()}
    bh_avg = np.mean([e.iloc[-1] - 1 for e in bh.values()])
    print(f"\n各檔平均報酬 % (列=X 跌幅, 欄=Y 漲幅);買進持有 = {bh_avg:.2%}")
    print((grid.pivot_table(index="X", columns="Y", values="ret") * 100).round(2).to_string())
    print("\n賣出總筆數")
    print(grid.pivot_table(index="X", columns="Y", values="sells", aggfunc="sum").to_string())

    detail, trades = [], []
    for c, d in data.items():
        eq, fl = simulate(d, a.x, a.y, *args)
        sells = [f["ret"] for f in fl if f["side"] == "sell"]
        trades += [{"code": c, **f} for f in fl]
        detail.append({"code": c, "name": STOCKS[c], "策略%": (eq.iloc[-1] - 1) * 100,
                       "持有%": (bh[c].iloc[-1] - 1) * 100, "策略MDD%": max_drawdown(eq) * 100,
                       "持有MDD%": max_drawdown(bh[c]) * 100, "買進筆數": len(fl) - len(sells),
                       "賣出筆數": len(sells),
                       "獲利筆數": sum(v > 0 for v in sells)})
    print(f"\n個股明細 X={a.x:g} Y={a.y:g}")
    print(pd.DataFrame(detail).round(2).to_string(index=False))
    pd.DataFrame(trades).to_csv(out / f"trades_{tag}_x{a.x:g}_y{a.y:g}.csv", index=False)


if __name__ == "__main__":
    main()
