"""相對強弱 (動能) 策略的樣本外驗證。

每月最後一個交易日收盤後,依過去 L 個月報酬排名 (可略過最近 1 個月),次日開盤買進最強的
一部分股票、賣出掉出名單者;續留者不調整。共用一筆資金,計入手續費、證交稅、滑價與漲跌停。
驗證方式同 walkforward.py:前 2 年選參數,只在下一年驗證;每年由現金重新開始。
股票為 2016-12-30 當時全部上市普通股,依當時市值分組。
運氣檢定:把排名分數隨機對調給別的股票 (整年固定,換手率相近),看真實排名贏過多少次。
用法: python momentum.py [--slip 0.2] [--shuffles 200] [--end 2026-12-23] [--refresh]
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import ETF, FEE, TAIEX, TAX, add_common, benchmark, load, max_drawdown
from smallcap import try_load

HERE = Path(__file__).parent
START, TRAIN, MONTH = pd.Timestamp("2016-12-30"), 2, 21
PARAMS = list(product([3, 6, 9, 12], [0, 1], [0.05, 0.1, 0.2]))  # 回看月數、略過月數、持有比例
LIMIT, MIN_HOLD = 9.5, 5


def label(p):
    return f"{p[0]}月{'略1' if p[1] else ''} 前{p[2]:.0%}"


WIDER = pd.Timestamp("2015-06-01")  # 臺股漲跌幅上限由 7% 放寬為 10%


def clean(df):
    """單日變動超過漲跌幅上限 (10%,2015-06 前 7%) 不可能是真實漲跌 (多為減資未還原),視為當日平盤並往後接續。"""
    ratio = df["close"] / df["close"].shift()
    fix = (1 / ratio).where((ratio - 1).abs() > np.where(df.index < WIDER, 0.075, 0.106), 1.0).cumprod()
    return df["open"] * fix, df["close"] * fix


def build_panel(raw):
    pairs = {c: clean(d) for c, d in raw.items()}
    opens = pd.DataFrame({c: p[0] for c, p in pairs.items()}).sort_index()
    closes = pd.DataFrame({c: p[1] for c, p in pairs.items()}).sort_index()
    return opens, closes


def scores(closes, lookback, skip):
    """第 t 列為 t 日收盤後可知的動能分數。"""
    filled = closes.ffill()
    return (filled.shift(skip * MONTH) / filled.shift((lookback + skip) * MONTH) - 1).to_numpy()


def run(opens, closes, filled, days, pick, slip, rebalance=True, risk=None, daily=False, dead=None, tax=TAX, every=1):
    """risk[t] 為 t 日收盤時大盤是否偏強,偏弱則次日起抱現金;daily 為每天檢查,否則只在每月換股時檢查。
    days: 連續交易日的列號;pick(t) 回傳依 t 日收盤資料選出的欄位。回傳每日權益與換手率。"""
    n = opens.shape[1]
    shares, cash, leaving, traded = np.zeros(n), 1.0, np.zeros(n, bool), 0.0
    # every: 每幾個月換股一次 (1 = 每月,3 = 每季首月)
    dead = gone if dead is None else dead
    equity = []
    month = opens_month[days]
    for i, t in enumerate(days):
        o, prev = opens[t], filled[t - 1]
        gap = (o / prev - 1) * 100 * scale[t]  # 停牌日為 nan,不能交易
        new = i == 0 or (rebalance and month[i] != month[i - 1] and (month[i] - 1) % every == 0)
        new = new or (daily and risk[t - 1] != risk[t - 2])
        if new:
            want = np.zeros(n, bool)
            if risk is None or risk[t - 1]:
                want[pick(t - 1)] = True
            leaving = (shares > 0) & ~want
        out = leaving & ((gap > -LIMIT) | dead[t])
        if out.any():
            price = np.where(dead[t], prev, o)[out]  # 已下市者以最後收盤價出場
            got = (shares[out] * price).sum()
            cash += got * (1 - slip / 100) * (1 - FEE - tax)
            traded += got
            shares[out], leaving = 0.0, leaving & ~out
        if new:
            buy = np.flatnonzero(want & (shares == 0) & (gap < LIMIT))
            if len(buy):
                total = cash + (shares * prev).sum()
                each = min(cash / len(buy), 2 * total / want.sum())  # 單檔不超過平均的 2 倍
                shares[buy] = each / (o[buy] * (1 + slip / 100) * (1 + FEE))
                cash -= each * len(buy)
        equity.append(cash + (shares * np.nan_to_num(filled[t])).sum())
    return np.array(equity), traded / np.mean(equity)


def setup(*data):
    """子程序共用的矩陣。"""
    global O, C, F, SC, opens_month, gone, YEAR, scale
    O, C, dates, SC = data
    F = pd.DataFrame(C).ffill().to_numpy()
    scale = np.where(dates < WIDER, 10 / 7, 1.0)  # 換算成 10% 制的幅度
    opens_month, YEAR = dates.month.to_numpy(), dates.year.to_numpy()
    seen = ~np.isnan(C)
    lastday = len(C) - 1 - seen[::-1].argmax(axis=0)
    gone = np.arange(len(C))[:, None] > lastday[None, :]


def chooser(param, cols, perm=None):
    L, S, frac = param
    sc = SC[L, S]
    src = cols if perm is None else cols[perm]

    def pick(t):
        ok = ~np.isnan(C[t, cols]) & ~np.isnan(sc[t, src])
        use, val = cols[ok], sc[t, src][ok]
        k = max(MIN_HOLD, round(len(use) * frac))
        return use[np.argsort(-val, kind="stable")[:k]]
    return pick


def days_of(first, last):
    return np.flatnonzero((YEAR >= first) & (YEAR <= last))


def strategy(param, cols, first, last, slip, perm=None, **kw):
    return run(O, C, F, days_of(first, last), chooser(param, cols, perm), slip, **kw)


def hold_all(cols, first, last, slip):
    return run(O, C, F, days_of(first, last), lambda t: cols[~np.isnan(C[t, cols])], slip, rebalance=False)[0]


def grid_job(job, slip):
    g, cols, year = job
    train = [strategy(p, cols, year - TRAIN, year - 1, slip)[0][-1] - 1 for p in PARAMS]
    tests = [strategy(p, cols, year, year, slip) for p in PARAMS]
    best = int(np.argmax(train))
    return {"g": g, "year": year, "best": best, "train": train[best],
            "test": [e[-1] - 1 for e, _ in tests], "curve": tests[best][0],
            "turn": tests[best][1], "hold": hold_all(cols, year, year, slip)}


def shuffle_job(seed, chosen, slip):
    """chosen: {組別: (cols, [(年, 參數)])};回傳各組連乘報酬。"""
    rng, out = np.random.default_rng(seed), {}
    for g, (cols, picks) in chosen.items():
        out[g] = np.prod([strategy(PARAMS[b], cols, y, y, slip, rng.permutation(len(cols)))[0][-1]
                          for y, b in picks]) - 1
    return out


def prepare(a):
    """載入全部股票並分組;回傳 (setup 參數, {組別: 欄位}, 日期)。"""
    uni = pd.read_csv(HERE / "universe_20161230.csv", dtype={"code": str})
    # 2017 年初的 12+1 個月排名需要 2015 年底起的資料
    with ThreadPoolExecutor(4) as pool:
        raw = dict(zip(uni.code, pool.map(partial(try_load, end=a.end, days=2690, refresh=a.refresh), uni.code)))
    raw = {c: d for c, d in raw.items() if d is not None and START in d.index}
    missing = uni[~uni.code.isin(raw)]
    print(f"{len(uni)} 檔,有資料 {len(raw)} 檔,無資料 {len(missing)} 檔")
    cap = uni.set_index("code").shares * pd.Series({c: d.raw_close[START] / 1e8 for c, d in raw.items()})
    opens, closes = build_panel(raw)
    dates, cap = closes.index, cap[closes.columns].to_numpy()
    sc = {(L, S): scores(closes, L, S) for L, S, _ in PARAMS}
    data = (opens.to_numpy(), closes.to_numpy(), dates, sc)
    setup(*data)

    groups = {"全部": cap > 0, "大型 >500億": cap > 500, "中型 50-500億": (cap > 50) & (cap <= 500), "小型 <=50億": cap <= 50}
    groups = {g: np.flatnonzero(m) for g, m in groups.items()}
    return data, groups, dates


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shuffles", type=int, default=200)
    add_common(p, slip=0.2)
    a = p.parse_args()

    data, groups, dates = prepare(a)
    years = range(START.year + 1 + TRAIN, dates[-1].year + 1)
    market = {n: benchmark(load(c, 2420, a.refresh, end=a.end), dates[days_of(years[0], years[-1])[0] - 1:])
              for n, c in (("0050", ETF), ("加權指數", TAIEX))}
    with ProcessPoolExecutor(initializer=setup, initargs=data) as pool:
        res = list(pool.map(partial(grid_job, slip=a.slip), [(g, c, y) for g, c in groups.items() for y in years]))
        chosen = {g: (c, [(r["year"], r["best"]) for r in res if r["g"] == g]) for g, c in groups.items()}
        luck = pd.DataFrame(pool.map(partial(shuffle_job, chosen=chosen, slip=a.slip), range(a.shuffles), chunksize=5))
        dear = list(pool.map(partial(cost_job, slip=0.5), chosen.values()))

    rows = []
    for r in res:
        t = r["test"]
        rows.append({"組別": r["g"], "驗證年": r["year"], "選中參數": label(PARAMS[r["best"]]), "訓練報酬": r["train"],
                     "驗證報酬": t[r["best"]], "買進持有": r["hold"][-1] - 1, "24組平均": np.mean(t),
                     "驗證名次": int(sum(v > t[r["best"]] for v in t)) + 1, "換手倍數": r["turn"],
                     **{n: m[str(r["year"])].iloc[-1] / m[:str(r["year"] - 1)].iloc[-1] - 1 for n, m in market.items()}})
    out = pd.DataFrame(rows)
    show = out.copy()
    pct = ["訓練報酬", "驗證報酬", "買進持有", "24組平均", *market]
    show[pct] = (show[pct] * 100).round(1)
    print(f"資料到 {dates[-1].date()},滑價 {a.slip:g}%,單位 %;名次為 {len(PARAMS)} 組中的排名")
    print(show.round(1).to_string(index=False))

    def chain(curves):
        level, parts = 1.0, []
        for c in curves:
            parts.append(level * c)
            level *= c[-1]
        return pd.Series(np.concatenate(parts))

    total = []
    for (g, d), hi in zip(out.groupby("組別", sort=False), dear):
        mine = [r for r in res if r["g"] == g]
        eq, bh = chain([r["curve"] for r in mine]), chain([r["hold"] for r in mine])
        mult = lambda k: ((1 + d[k]).prod() - 1) * 100
        total.append({"組別": g, "檔數": len(groups[g]), "相對強弱": mult("驗證報酬"), "滑價0.5%": hi * 100, "24組平均": mult("24組平均"),
                      "買進持有": mult("買進持有"), "0050": mult("0050"), "加權指數": mult("加權指數"),
                      "MDD": max_drawdown(eq) * 100, "持有MDD": max_drawdown(bh) * 100,
                      "勝持有年數": (d["驗證報酬"] > d["買進持有"]).sum(), "勝0050年數": (d["驗證報酬"] > d["0050"]).sum(),
                      "亂選中位": luck[g].median() * 100, "亂選95%": luck[g].quantile(0.95) * 100,
                      "贏過亂選": (luck[g] < eq.iloc[-1] - 1).mean() * 100})
    print("\n各年驗證報酬連乘")
    print(pd.DataFrame(total).round(1).to_string(index=False))
    print("0050 同期最大回撤 %.1f%%" % (max_drawdown(market["0050"]) * 100))
    out.to_csv(HERE / "results" / "momentum_years.csv", index=False)
    pd.DataFrame(total).to_csv(HERE / "results" / "momentum_total.csv", index=False)


def cost_job(item, slip):
    cols, picks = item
    return np.prod([strategy(PARAMS[b], cols, y, y, slip)[0][-1] for y, b in picks]) - 1


if __name__ == "__main__":
    main()
