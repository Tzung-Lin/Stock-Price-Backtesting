"""股票 + 現金的固定比例配置,與定期定額。

每年第一個交易日調回目標比例;現金以固定年利率計息;以收盤價成交,計手續費、ETF 證交稅 0.1% 與滑價。
兩份資料:0050 (含股利,2015 起;Yahoo 更早的分割與股利還原有誤)、加權指數 (不含股利,2005 起,含 2008 年)。
用法: python allocation.py [--rate 1] [--slip 0.1] [--end 2026-12-23]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import ETF, FEE, TAIEX, add_common, load, max_drawdown

ETF_TAX = 0.001
OUT = Path(__file__).parent / "results"


def simulate(price, weight, lump=0.0, monthly=0.0, months=None, rate=1.0, slip=0.1):
    """回傳 (每日市值, 累計投入)。lump 於第一天投入;monthly 於每月第一個交易日投入,共 months 次。"""
    buy, sell = 1 + FEE + slip / 100, 1 - FEE - ETF_TAX - slip / 100
    dates, p = price.index, price.to_numpy()
    first = np.r_[True, dates.month[1:] != dates.month[:-1]]
    new_year = np.r_[False, dates.year[1:] != dates.year[:-1]]
    gaps = np.r_[0, np.diff(dates.to_numpy()).astype("timedelta64[D]").astype(int)]
    growth = (1 + rate / 100) ** (gaps / 365)
    shares = cash = paid = 0.0
    count, value, put = 0, np.empty(len(p)), np.empty(len(p))
    for i in range(len(p)):
        cash *= growth[i]
        add = lump if i == 0 else 0.0
        if first[i] and monthly and (months is None or count < months):
            add, count = add + monthly, count + 1
        if add:
            shares += add * weight / (p[i] * buy)
            cash += add * (1 - weight)
            paid += add
        if new_year[i]:
            diff = (shares * p[i] + cash) * weight - shares * p[i]
            if diff > 0:
                spend = min(diff, cash)
                shares, cash = shares + spend / (p[i] * buy), cash - spend
            else:
                shares, cash = shares + diff / p[i], cash - diff * sell
        value[i], put[i] = shares * p[i] + cash, paid
    return pd.Series(value, index=dates), pd.Series(put, index=dates)


def irr(monthly, months, final):
    """每月初投入 monthly、共 months 次,期末 (滿 months 個月) 為 final 的年化報酬。"""
    lo, hi = -0.99, 10.0
    for _ in range(80):
        r = (lo + hi) / 2
        worth = monthly * sum((1 + r) ** (k / 12) for k in range(1, months + 1))
        lo, hi = (r, hi) if worth < final else (lo, r)
    return r


def underwater(eq):
    """從前高跌落到重新創高最長花了幾年 (期末仍未創高也計入)。"""
    high, longest = eq.index[0], pd.Timedelta(0)
    for date, top in (eq >= eq.cummax()).items():
        longest = max(longest, date - high)
        high = date if top else high
    return longest.days / 365.25


def month_starts(price):
    m = price.index.to_period("M")
    return np.flatnonzero(np.r_[True, m[1:] != m[:-1]])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rate", type=float, default=1.0, help="現金年利率 %%")
    add_common(p)
    a = p.parse_args()
    kw = {"rate": a.rate, "slip": a.slip}
    data = {"0050": load(ETF, 2900, a.refresh, end=a.end)["close"].loc["2015":],
            "加權指數": load(TAIEX, 4950, a.refresh, end=a.end)["close"].loc["2005-07":]}
    mixes, plans, spread = [], [], []
    for name, price in data.items():
        jump = price.pct_change().abs().max()
        print(f"{name}: {price.index[0].date()} ~ {price.index[-1].date()},最大單日變動 {jump:.1%}")
        starts = month_starts(price)
        for w in np.arange(0, 1.01, 0.1).round(1):
            eq, _ = simulate(price, w, lump=1, **kw)
            yearly = eq.groupby(eq.index.year).last()
            yearly = yearly / yearly.shift(fill_value=1.0) - 1
            years = (eq.index[-1] - eq.index[0]).days / 365.25
            mixes.append({"資料": name, "股票%": w * 100, "總報酬": eq.iloc[-1] - 1, "年化": eq.iloc[-1] ** (1 / years) - 1,
                          "最大回撤": max_drawdown(eq), "最差年": yearly.min(), "最差年份": yearly.idxmin(),
                          "最長未創高(年)": underwater(eq)})
        # 定期定額:每個月為起點,投入滿 n 年
        for n in (3, 5, 10):
            for w in (1.0, 0.7, 0.5):
                rates, dips = [], []
                for s in starts[:-n * 12]:
                    stop = starts[np.searchsorted(starts, s) + n * 12]
                    v, c = simulate(price.iloc[s:stop + 1], w, monthly=1, months=n * 12, **kw)
                    rates.append(irr(1, n * 12, v.iloc[-1]))
                    dips.append((v / c).min() - 1)
                r = np.array(rates)
                plans.append({"資料": name, "年數": n, "股票%": w * 100, "起點數": len(r), "年化中位": np.median(r),
                              "最差": r.min(), "最好": r.max(), "虧損機率": (r < 0).mean(), "中途最大帳面虧損": min(dips)})
        # 一筆錢:立刻全投 vs 分 12 個月投入 (未投入部分計息),3 年後比較
        res = []
        for s in starts[:-36]:
            stop = starts[np.searchsorted(starts, s) + 36]
            seg = price.iloc[s:stop + 1]
            once = simulate(seg, 1.0, lump=1, **kw)[0]
            v, c = simulate(seg, 1.0, monthly=1 / 12, months=12, **kw)
            wait = pd.Series(1.0, index=seg.index) - c
            interest = (wait.shift(fill_value=0) * (pd.Series(seg.index, seg.index).diff().dt.days.fillna(0) / 365) * a.rate / 100).cumsum()
            split = v + wait + interest
            res.append((once.iloc[-1] - 1, split.iloc[-1] - 1, once.min() - 1, split.min() - 1))
        r = np.array(res)
        spread.append({"資料": name, "起點數": len(r), "一次投入較好": (r[:, 0] > r[:, 1]).mean(), "一次平均": r[:, 0].mean(), "分批平均": r[:, 1].mean(),
                       "一次最差": r[:, 0].min(), "分批最差": r[:, 1].min(), "一次中途最低": r[:, 2].min(), "分批中途最低": r[:, 3].min()})
    raw = {"股票%", "最差年份", "最長未創高(年)", "年數", "起點數"}
    for file, title, rows in (("mix", "一次投入,各種比例", mixes), ("dca", "定期定額,每個月為起點", plans),
                              ("lump", "一筆錢:立刻投入 vs 分 12 個月,3 年後", spread)):
        t = pd.DataFrame(rows)
        t.to_csv(OUT / f"allocation_{file}.csv", index=False)
        for c in t.columns[1:]:
            t[c] = t[c].round(1) if c in raw else (t[c] * 100).round(1)
        print(f"\n{title} (現金利率 {a.rate:g}%,單位 %)")
        print(t.to_string(index=False))


if __name__ == "__main__":
    main()
