"""突破 N 日新高策略的樣本外驗證。

收盤價高於前 N 日最高收盤價 -> 次日開盤買進;收盤價低於前 M 日最低收盤價 -> 次日開盤賣出。
開盤漲停買不到就放棄,開盤跌停賣不掉則順延。預設規則 N=20、M=10,事先固定。
  各自資金:每檔一份錢,取平均。 共用資金:最多 --slots 檔,訊號太多時優先買近 20 日漲幅較大者。
股票為 2016-12-30 當時全部上市普通股。2019 年起連續回測;另以前 2 年選 N、M,下一年驗證。
運氣檢定:把每檔的訊號隨機換給另一檔股票,看真實訊號贏過多少次。
用法: python breakout.py [--slip 0.2] [--shuffles 200] [--slots 20] [--end 2026-12-23]
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd

import momentum as m
from backtest import ETF, FEE, TAX, add_common, benchmark, load, max_drawdown

MAIN = (20, 10)
RULES = [(n, x) for n in (10, 20, 40, 60) for x in (5, 10, 20)]
FIRST = m.START.year + 1 + m.TRAIN
TOL = 1e-5  # 還原價每次下載約有 1e-7 誤差


def signals(closes, n, x):
    """第 t 列為 t 日收盤後可知的 (買進, 賣出) 訊號;停牌日沒有訊號。"""
    f = closes.ffill()
    enter = closes > f.shift().rolling(n).max() * (1 + TOL)
    leave = closes < f.shift().rolling(x).min() * (1 - TOL)
    return enter.to_numpy(), leave.to_numpy()


def setup(data, sig, strength):
    global SIG, STRENGTH
    m.setup(*data)
    SIG, STRENGTH = sig, strength


def run(rule, cols, days, slip, slots=None, perm=None, free=False):
    """slots 為 None 時每檔各自一份資金。回傳 (每日權益, 平均持股比例, 每年每單位資金賣出倍數)。"""
    enter, leave = SIG[rule]
    src = cols if perm is None else cols[perm]
    o_all, f_all = m.O[:, cols], m.F[:, cols]
    fee, tax, s = (0.0, 0.0, 0.0) if free else (FEE, TAX, slip / 100)
    n = len(cols)
    shares, selling = np.zeros(n), np.zeros(n, bool)
    cash = np.full(n, 1 / n) if slots is None else 1.0
    equity, used, sold = [], [], 0.0
    for t in days:
        o, prev, dead = o_all[t], f_all[t - 1], m.gone[t, cols]
        gap = (o / prev - 1) * 100 * m.scale[t]  # 停牌為 nan,不能交易
        held = shares > 0
        selling = held & (selling | leave[t - 1, src] | dead)
        out = selling & ((gap > -m.LIMIT) | dead)
        if out.any():
            got = np.where(out, shares * np.where(dead, prev, np.nan_to_num(o)), 0.0)
            sold += got.sum()
            net = got * (1 - s) * (1 - fee - tax)
            cash = cash + (net if slots is None else net.sum())
            shares[out], selling = 0.0, selling & ~out
        buy = enter[t - 1, src] & ~held & (gap < m.LIMIT) & ~dead
        if buy.any():
            price = np.nan_to_num(o, nan=1.0) * (1 + s) * (1 + fee)
            if slots is None:
                shares = np.where(buy, cash / price, shares)
                cash = np.where(buy, 0.0, cash)
            else:
                room = slots - np.count_nonzero(shares)
                order = np.flatnonzero(buy)
                order = order[np.argsort(-np.nan_to_num(STRENGTH[t - 1, src[order]], nan=-9.0), kind="stable")][:max(room, 0)]
                total = cash + (shares * np.nan_to_num(prev)).sum()
                for i in order:
                    spend = min(total / slots, cash)
                    shares[i], cash = spend / price[i], cash - spend
        stock = (shares * np.nan_to_num(f_all[t])).sum()
        value = stock + np.sum(cash)
        equity.append(value)
        used.append(stock / value)
    return np.array(equity), np.mean(used), sold / np.mean(equity) / (len(days) / 245)


def job(item):
    key, args, kw = item
    return key, run(*args, **kw)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shuffles", type=int, default=200)
    p.add_argument("--slots", type=int, default=20)
    add_common(p, slip=0.2)
    a = p.parse_args()
    data, groups, dates = m.prepare(a)
    m.setup(*data)
    closes = pd.DataFrame(data[1], index=dates)
    sig = {r: signals(closes, *r) for r in RULES}
    strength = m.scores(closes, 1, 0)
    last = dates[-1].year
    days = m.days_of(FIRST, last)
    etf = benchmark(load(ETF, 2420, a.refresh, end=a.end), dates[days[0] - 1:])
    rng = np.random.default_rng(0)

    jobs = []
    for g, c in groups.items():
        for k in (None, a.slots):
            for r in RULES:
                jobs.append(((g, k, "rule", r), (r, c, days, a.slip, k), {}))
                for y in range(FIRST, last + 1):
                    jobs.append(((g, k, "train", r, y), (r, c, m.days_of(y - m.TRAIN, y - 1), a.slip, k), {}))
                    jobs.append(((g, k, "test", r, y), (r, c, m.days_of(y, y), a.slip, k), {}))
            jobs.append(((g, k, "free"), (MAIN, c, days, 0, k), {"free": True}))
            jobs.append(((g, k, "slip5"), (MAIN, c, days, 0.5, k), {}))
        for i in range(a.shuffles):
            jobs.append(((g, a.slots, "luck", i), (MAIN, c, days, a.slip, a.slots, rng.permutation(len(c))), {}))
    with ProcessPoolExecutor(initializer=setup, initargs=(data, sig, strength)) as pool:
        res = dict(pool.map(job, jobs, chunksize=8))

    total, yearly, grid = [], [], []
    for g, c in groups.items():
        hold = pd.Series(m.hold_all(c, FIRST, last, a.slip))
        for k in (None, a.slots):
            eq, used, turn = res[g, k, "rule", MAIN]
            eq = pd.Series(eq)
            ends = {r: res[g, k, "rule", r][0][-1] - 1 for r in RULES}
            pick = 1.0
            for y in range(FIRST, last + 1):
                best = max(RULES, key=lambda r: res[g, k, "train", r, y][0][-1])
                pick *= res[g, k, "test", best, y][0][-1]
            row = {"組別": g, "資金": f"共用{k}檔" if k else "各自", "突破20/10": eq.iloc[-1] - 1, "最大回撤": max_drawdown(eq),
                   "無成本": res[g, k, "free"][0][-1] - 1, "滑價0.5%": res[g, k, "slip5"][0][-1] - 1,
                   "選參數(樣本外)": pick - 1, "12組最好": max(ends.values()), "12組中位": np.median(list(ends.values())),
                   "買進持有": hold.iloc[-1] - 1, "持有回撤": max_drawdown(hold), "0050": etf.iloc[-1] - 1,
                   "平均持股": used, "年換手": turn}
            if k:
                sims = np.array([res[g, k, "luck", i][0][-1] - 1 for i in range(a.shuffles)])
                row |= {"亂換中位": np.median(sims), "贏過亂換": (sims < eq.iloc[-1] - 1).mean()}
            total.append(row)
            level = eq.groupby(m.YEAR[days]).last()
            yearly.append({"組別": g, "資金": row["資金"], **(level / level.shift(fill_value=1.0) - 1).to_dict()})
            grid += [{"組別": g, "資金": row["資金"], "N": r[0], "M": r[1], "報酬": v} for r, v in ends.items()]
    level = etf.iloc[1:].groupby(m.YEAR[days]).last()
    yearly.append({"組別": "0050", "資金": "-", **(level / level.shift(fill_value=1.0) - 1).to_dict()})
    for file, rows in (("total", total), ("years", yearly), ("grid", grid)):
        t = pd.DataFrame(rows)
        t.to_csv(m.HERE / "results" / f"breakout_{file}.csv", index=False)
        if file == "grid":
            t = t.pivot_table(index=["組別", "資金", "N"], columns="M", values="報酬", sort=False).mul(100).round(0)
            print(t.to_string())
        else:
            num = [c for c in t.columns[2:] if c != "年換手"]
            t[num] = (t[num].astype(float) * 100).round(1)
            print(t.round(1).to_string(index=False, na_rep="-"))
        print()


if __name__ == "__main__":
    main()
