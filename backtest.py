"""臺股權值股「跌 X% 買、漲 Y% 賣」回測。

規則:當日漲跌幅 (相對前一日收盤) <= -X% 就買進,>= +Y% 就賣出。
  買進金額 = 當下總資產 (現金 + 持股市值) 的 buy-pct%,現金不足則買到用完;持股中再跌會加碼。
  賣出股數 = 當下持股的 sell-pct%。
選用 --trail N: 不看 Y,改為收盤價從進場後最高收盤價回落 N% 時全部賣出 (移動停損)。
選用 --ma N: 收盤價高於 N 日均線 (含當日) 才買進 (趨勢條件)。
每檔股票各自獨立、起始資金相同、可買零碎股數。期末未平倉部位以收盤價計值。

用法: python backtest.py [--days 125] [--x 3 --y 3] [--buy-pct 100] [--sell-pct 100]
                         [--fill close|next_open] [--refresh]
"""
import argparse
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

STOCKS = {
    "2330": "台積電", "2454": "聯發科", "2317": "鴻海", "2308": "台達電",
    "2382": "廣達", "3711": "日月光投控", "2303": "聯電", "2412": "中華電",
    "2881": "富邦金", "2882": "國泰金", "2891": "中信金", "2886": "兆豐金",
}
TAIEX, ETF = "^TWII", "0050"  # 大盤基準:加權指數 (不含股利)、元大台灣50 (含股利)
FEE = 0.001425  # 手續費,買賣各收一次 (未計券商折扣)
TAX = 0.003     # 證交稅,賣出時收
DATA = Path(__file__).parent / "data"


def get_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def fetch(code, days, keep_no_volume=False):
    """Yahoo 日線;open/close 為還原股利後價格,raw_close 為未還原收盤價。"""
    symbol = urllib.parse.quote(f"{code}.TW" if code.isdigit() else code)  # 純數字視為臺股
    end = int(time.time())
    start = end - int(days * 1.6 + 30) * 86400  # 一年約 245 個交易日,多抓一些備用
    res = get_json(f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
                   f"?period1={start}&period2={end}&interval=1d&events=div,split")["chart"]["result"][0]
    tz = res["meta"]["exchangeTimezoneName"]
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame({"open": q["open"], "raw_close": q["close"],
                       "close": res["indicators"]["adjclose"][0]["adjclose"]})
    # Yahoo 會在休市日補上成交量為 0 的假資料 (如 2026-10-23),須剔除
    # 指數與 0050 偶有成交量漏值,改在 benchmark() 對齊個股交易日
    if code not in (TAIEX, ETF) and not keep_no_volume:
        df = df[pd.Series(q["volume"]).fillna(0) > 0].copy()
    df["open"] *= df["close"] / df["raw_close"]
    ts = pd.to_datetime(res["timestamp"], unit="s", utc=True)[df.index]
    df.index = pd.DatetimeIndex(ts.tz_convert(tz).date, name="date")
    if code == ETF:
        fill_from_twse(df, code)
    df = drop_unfinished(df.dropna(), pd.Timestamp.now(tz=tz))
    return df[~df.index.duplicated(keep="last")]


def fill_from_twse(df, code):
    """Yahoo 的 0050 偶有缺漏,以證交所收盤價補上 (還原係數沿用前一日)。"""
    gaps = df.index[df["raw_close"].isna()]
    factor = (df["close"] / df["raw_close"]).ffill()
    for month in sorted({d.strftime("%Y%m01") for d in gaps}):
        rows = get_json("https://www.twse.com.tw/exchangeReport/STOCK_DAY"
                        f"?response=json&date={month}&stockNo={code}").get("data", [])
        for row in rows:
            y, m, d = map(int, row[0].split("/"))
            date = pd.Timestamp(y + 1911, m, d)
            if date in gaps and row[6] != "--":
                price = float(row[6].replace(",", ""))
                df.loc[date, ["open", "raw_close", "close"]] = (
                    float(row[3].replace(",", "")) * factor[date], price, price * factor[date])
        time.sleep(1)


def drop_unfinished(df, now):
    """當日價格可能仍是盤中價,不納入;臺股 14:30 後 (13:30 收盤) 才納入。"""
    today = now.tz_localize(None).normalize()
    final = str(now.tz) == "Asia/Taipei" and now.hour * 60 + now.minute >= 14 * 60 + 30
    return df if final else df[df.index < today]


def load(code, days, refresh=False, keep_no_volume=False):
    """讀取快取;沒有快取或天數不夠時重新下載。"""
    path = DATA / f"{code}.csv"
    if not refresh and path.exists():
        df = pd.read_csv(path, index_col="date", parse_dates=True)
        if len(df) > days:
            return df
    DATA.mkdir(exist_ok=True)
    fetch(code, days, keep_no_volume).to_csv(path)
    time.sleep(0.5)
    return pd.read_csv(path, index_col="date", parse_dates=True)


def window(df, days, ma=0):
    """最近 days 個交易日,並附上每日漲跌幅 (第一天也用得到前一日收盤)。"""
    df = df.assign(chg=df["close"].pct_change() * 100)
    if ma:  # 先用較早的資料算好均線再截取期間
        df["ma"] = df["close"].rolling(ma).mean()
    return df.iloc[1:].tail(days)


def simulate(df, x, y, fill="close", buy_pct=100, sell_pct=100, trail=None,
             fee=FEE, tax=TAX):
    """回傳 (每日權益 Series, 成交紀錄)。起始資金為 1。

    df 有 ma 欄時套用趨勢條件;trail 有值時以移動停損取代漲 Y% 賣出。
    賣出紀錄的 ret 是相對平均成本的報酬,已含買賣手續費與證交稅。
    """
    cash, shares, cost, pending = 1.0, 0.0, 0.0, None  # cost: 目前持股的總成本
    peak = 0.0  # 進場後最高收盤價
    exit_pct = 100 if trail else sell_pct
    trend = df["close"] > df["ma"] if "ma" in df else pd.Series(True, index=df.index)
    equity, fills = [], []
    eps = 1e-9

    def execute(side, date, price):
        nonlocal cash, shares, cost
        if side == "buy":
            amount = min((cash + shares * price) * buy_pct / 100, cash)
            qty, ret = amount / (price * (1 + fee)), None
            cash, shares, cost = cash - amount, shares + qty, cost + amount
        else:
            qty = shares * exit_pct / 100
            amount, sold_cost = qty * price * (1 - fee - tax), cost * exit_pct / 100
            ret = amount / sold_cost - 1
            cash, shares, cost = cash + amount, shares - qty, cost - sold_cost
        fills.append({"date": date, "side": side, "price": price, "shares": qty,
                      "amount": amount, "ret": ret})

    for date, o, c, chg, up in zip(df.index, df["open"], df["close"], df["chg"], trend):
        if pending:
            execute(pending, date, o)
            pending = None
        peak = max(peak, c) if shares > eps else 0.0
        exit_now = c <= peak * (1 - trail / 100) + eps if trail else chg >= y - eps
        side = ("sell" if shares > eps and exit_now
                else "buy" if cash > eps and up and chg <= -x + eps else None)
        if side and fill == "close":
            execute(side, date, c)
            peak = max(peak, c) if shares > eps else 0.0
        elif side:
            pending = side
        equity.append(cash + shares * c)
    return pd.Series(equity, index=df.index), fills


def buy_hold(df, fee=FEE):
    """第一天收盤買進抱到最後,只計買進手續費 (與未平倉部位計法一致)。"""
    return df["close"] / df["close"].iloc[0] / (1 + fee)


def benchmark(df, dates, fee=0.0):
    """同期間買進持有的權益曲線,對齊個股交易日 (缺值沿用前一日)。"""
    if dates[-1] not in df.index:
        print(f"** 基準缺少期末 {dates[-1].date()} 的價格,改用前一日,比較會失真")
    close = df["close"].reindex(df.index.union(dates)).ffill()[dates]
    return close / close.iloc[0] / (1 + fee)


def average(curves):
    """各檔等額資金、不再平衡的組合權益曲線。"""
    return pd.concat(curves, axis=1, sort=True).ffill().fillna(1.0).mean(axis=1)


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
    p.add_argument("--trail", type=percent, help="移動停損 %%,取代漲 Y%% 賣出")
    p.add_argument("--ma", type=day_count, default=0, help="收盤價高於 N 日均線才買進")
    p.add_argument("--grid", type=float, nargs="+", default=[1, 2, 3, 4, 5, 6])
    p.add_argument("--refresh", action="store_true", help="重新下載股價")
    a = p.parse_args()

    data = {c: window(load(c, a.days + a.ma, a.refresh), a.days, a.ma) for c in STOCKS}
    args = (a.fill, a.buy_pct, a.sell_pct, a.trail)
    ys = [a.y] if a.trail else a.grid  # 移動停損不使用 Y
    tag = f"{a.fill}_d{a.days}_b{a.buy_pct:g}_s{a.sell_pct:g}"
    tag += (f"_t{a.trail:g}" if a.trail else "") + (f"_ma{a.ma}" if a.ma else "")
    print(f"成交方式: {a.fill}, 每次買進 {a.buy_pct:g}%, "
          + (f"移動停損 {a.trail:g}% 全部賣出 (不使用 Y)" if a.trail else f"每次賣出 {a.sell_pct:g}%")
          + (f", 站上 {a.ma} 日均線才買" if a.ma else ""))
    for c, d in data.items():
        print(f"  {c} {STOCKS[c]}: {d.index[0].date()} ~ {d.index[-1].date()}, {len(d)} 日"
              + (f"  ** 資料不足 {a.days} 日" if len(d) < a.days else ""))

    rows = []
    for x in a.grid:
        for y in ys:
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
    dates = average(bh.values()).index
    market = {"加權指數 (不含股利)": benchmark(load(TAIEX, a.days, a.refresh), dates),
              "0050 (含股利)": benchmark(load(ETF, a.days, a.refresh), dates, FEE)}
    print(f"\n各檔平均報酬 % (列=X 跌幅, 欄=Y 漲幅);買進持有 = {bh_avg:.2%}")
    print((grid.pivot_table(index="X", columns="Y", values="ret") * 100).round(2).to_string())
    print("\n賣出總筆數")
    print(grid.pivot_table(index="X", columns="Y", values="sells", aggfunc="sum").to_string())

    avg = grid.groupby(["X", "Y"])["ret"].mean()
    detail, trades, curves = [], [], []
    for c, d in data.items():
        eq, fl = simulate(d, a.x, a.y, *args)
        sells = [f["ret"] for f in fl if f["side"] == "sell"]
        curves.append(eq)
        trades += [{"code": c, **f} for f in fl]
        detail.append({"code": c, "name": STOCKS[c], "策略%": (eq.iloc[-1] - 1) * 100,
                       "持有%": (bh[c].iloc[-1] - 1) * 100, "策略MDD%": max_drawdown(eq) * 100,
                       "持有MDD%": max_drawdown(bh[c]) * 100, "買進筆數": len(fl) - len(sells),
                       "賣出筆數": len(sells),
                       "獲利筆數": sum(v > 0 for v in sells)})
    print(f"\n個股明細 X={a.x:g} Y={a.y:g}")
    print(pd.DataFrame(detail).round(2).to_string(index=False))
    summary = {f"策略 X={a.x:g} Y={a.y:g}": average(curves),
               f"同 {len(data)} 檔買進持有": average(bh.values()), **market}
    print(f"\n與大盤比較 {dates[0].date()} ~ {dates[-1].date()}")
    for name, eq in summary.items():
        print(f"  報酬 {eq.iloc[-1] - 1:8.2%}  最大回撤 {max_drawdown(eq):8.2%}  {name}")
    for name, eq in market.items():
        print(f"  {len(avg)} 組 X/Y 中有 {(avg > eq.iloc[-1] - 1).sum()} 組贏過 {name}")
    pd.DataFrame(summary).to_csv(out / f"equity_{tag}_x{a.x:g}_y{a.y:g}.csv", index_label="date")
    pd.DataFrame(trades).to_csv(out / f"trades_{tag}_x{a.x:g}_y{a.y:g}.csv", index=False)


if __name__ == "__main__":
    main()
