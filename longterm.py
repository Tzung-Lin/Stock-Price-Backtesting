"""用 10 個市場數十年的指數,檢驗進出場規則能否贏過買進持有 (涵蓋 1929、日本失落年代、2000、2008)。

指數本身可視為一檔大盤 ETF。t 日收盤的訊號於 t+1 日收盤成交 (早期指數沒有可靠開盤價),每次買或賣成本 0.15%。
指數多不含股利:持有時另加假設的年股利率,空手時計假設的現金利率;DAX 與 S&P 500 TR 已含股利。
用法: python longterm.py [--dividend 2.5] [--cash 2.5] [--end 2026-12-23] [--refresh]
"""
import argparse
import time
import urllib.parse
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import get_json

HERE = Path(__file__).parent
MARKETS = {"美國 S&P500": "^GSPC", "美國 含股利": "^SP500TR", "日本 日經": "^N225", "香港 恆生": "^HSI",
           "臺灣 加權": "^TWII", "德國 DAX": "^GDAXI", "英國 FTSE": "^FTSE", "韓國 KOSPI": "^KS11",
           "印度 Sensex": "^BSESN", "澳洲 普通股": "^AORD"}
WITH_DIVIDEND = {"^SP500TR", "^GDAXI"}
# 事先挑定的長期低迷期,起點接近歷史高點
SLUMPS = [("美國 S&P500", "1929-09", "1954-12"), ("美國 S&P500", "1966-01", "1982-08"), ("美國 S&P500", "2000-03", "2012-12"),
          ("日本 日經", "1989-12", "2012-12"), ("臺灣 加權", "2000-02", "2012-12"), ("香港 恆生", "2007-10", "2024-01")]
COST = 0.0015


def index_close(symbol, refresh=False):
    path = HERE / "data" / "long" / f"{symbol}.csv"
    if refresh or not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        start = int(pd.Timestamp("1927-01-01").timestamp())
        res = get_json(f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(symbol)}"
                       f"?period1={start}&period2={int(time.time())}&interval=1d")["chart"]["result"][0]
        tz = res["meta"]["exchangeTimezoneName"]
        stamp = pd.Timestamp("1970-01-01") + pd.to_timedelta(res["timestamp"], unit="s")
        s = pd.Series(res["indicators"]["quote"][0]["close"], index=stamp.tz_localize("UTC").tz_convert(tz).date, name="close")
        s = s.dropna()
        s[~s.index.duplicated(keep="last")].to_csv(path, index_label="date")
        time.sleep(0.5)
    return pd.read_csv(path, index_col="date", parse_dates=True)["close"]


def dip(price, x, y, trail=None):
    """跌 x% 買;漲 y% 賣,或 (trail) 從進場後高點回落賣。回傳每日收盤後想要的持有狀態。"""
    p, chg = price.to_numpy(), price.pct_change().to_numpy() * 100
    out, held, peak = np.zeros(len(p), bool), False, 0.0
    for i in range(1, len(p)):
        if held:
            peak = max(peak, p[i])
            if (p[i] <= peak * (1 - trail / 100)) if trail else chg[i] >= y:
                held = False
        elif chg[i] <= -x:
            held, peak = True, p[i]
        out[i] = held
    return out


def breakout(price, n, m):
    enter = (price > price.shift().rolling(n).max()).to_numpy()
    leave = (price < price.shift().rolling(m).min()).to_numpy()
    state = np.where(enter, 1.0, np.where(leave, 0.0, np.nan))
    return pd.Series(state).ffill().fillna(0).to_numpy(bool)


def monthly(price, good):
    """只在每月最後一個交易日決定下個月是否持有。"""
    month = price.index.to_period("M")
    end = np.r_[month[1:] != month[:-1], False]
    return pd.Series(np.where(end, good.to_numpy(float), np.nan)).ffill().fillna(1).to_numpy(bool)


def rules(price):
    ma = lambda n: price > price.rolling(n).mean()
    return {"跌3買漲3賣": dip(price, 3, 3), "跌3買停損15%": dip(price, 3, 0, 15), "突破20/10": breakout(price, 20, 10),
            "120日均線": monthly(price, ma(120)), "200日均線": monthly(price, ma(200))}


def equity(price, state, dividend, cash, cost=COST):
    """state 為 t 日收盤後的決定,t+1 收盤成交,故 t+2 起才有報酬。"""
    days = np.r_[0, np.diff(price.index.to_numpy()).astype("timedelta64[D]").astype(int)] / 365
    ret = price.pct_change().fillna(0).to_numpy() + dividend / 100 * days
    hold = np.r_[False, False, state[:-2]]
    switch = np.r_[False, hold[1:] != hold[:-1]]
    daily = np.where(hold, ret, cash / 100 * days) - switch * cost
    return pd.Series(np.cumprod(1 + daily), index=price.index)


def cagr(eq):
    return (eq.iloc[-1] / eq.iloc[0]) ** (365.25 / (eq.index[-1] - eq.index[0]).days) - 1


def drawdown(eq):
    return (eq / eq.cummax() - 1).min()


def rolling_wins(eq, hold, years=10):
    """每月為起點,持有 years 年後策略贏過買進持有的比例。"""
    r = (eq / hold).resample("ME").last()
    change = r.shift(-12 * years) / r
    return (change.dropna() > 1).mean()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dividend", type=float, default=2.5)
    p.add_argument("--cash", type=float, default=2.5)
    p.add_argument("--end", type=pd.Timestamp)
    p.add_argument("--refresh", action="store_true")
    a = p.parse_args()
    rows, grids, slumps = [], [], []
    for name, symbol in MARKETS.items():
        price = index_close(symbol, a.refresh).loc[:a.end]
        d = 0.0 if symbol in WITH_DIVIDEND else a.dividend
        warm = price.index[200]  # 均線暖身後才開始比較
        cut = lambda eq: eq.loc[warm:] / eq.loc[warm:].iloc[0]
        hold = cut(equity(price, np.ones(len(price), bool), d, a.cash))
        curves = {k: cut(equity(price, s, d, a.cash)) for k, s in rules(price).items()}
        rows.append({"市場": name, "起": warm.year, "規則": "買進持有", "年化": cagr(hold), "最大回撤": drawdown(hold)})
        for k, eq in curves.items():
            rows.append({"市場": name, "起": warm.year, "規則": k, "年化": cagr(eq), "最大回撤": drawdown(eq),
                         "滾動10年勝率": rolling_wins(eq, hold)})
        ends = [cagr(cut(equity(price, dip(price, x, y), d, a.cash))) for x in range(1, 7) for y in range(1, 7)]
        grids.append({"市場": name, "36組跌買漲賣贏過持有": sum(e > cagr(hold) for e in ends), "最好年化": max(ends), "持有年化": cagr(hold)})
        for m, s, e in SLUMPS:
            if m == name:
                row = {"低迷期": f"{m} {s}~{e}", "買進持有": cagr(hold.loc[s:e])}
                slumps.append(row | {k: cagr(eq.loc[s:e]) for k, eq in curves.items()})
    t = pd.DataFrame(rows)
    t.to_csv(HERE / "results" / "longterm.csv", index=False)
    for c in ("年化", "最大回撤", "滾動10年勝率"):
        w = t.pivot_table(index=["市場", "起"], columns="規則", values=c, sort=False).mul(100).round(1)
        print(f"\n{c} % (假設股利 {a.dividend:g}%、現金利率 {a.cash:g}%)\n{w.to_string()}")
    for r in (slumps, grids):
        print()
        r = pd.DataFrame(r)
        f = [c for c in r.columns[1:] if not c.startswith("36")]
        r[f] = (r[f] * 100).round(1)
        print(r.to_string(index=False))


if __name__ == "__main__":
    main()
