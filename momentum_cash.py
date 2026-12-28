"""相對強弱 + 大盤轉弱抱現金的樣本外驗證。

加權指數收盤低於 N 日均線時,次日開盤全部賣出抱現金,站回後再買;每月或每天檢查。
驗證方式同 momentum.py。0050 也套用同樣規則以求公平 (ETF 證交稅 0.1%)。
運氣檢定:把「抱現金」的時段整段隨機平移 (現金天數相同),看真實時機贏過多少次。
用法: python momentum_cash.py [--slip 0.2] [--shuffles 200] [--end 2026-12-23]
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd

import momentum as m
from backtest import ETF, TAIEX, add_common, load, max_drawdown

RULES = {"不避險": None, "120日均線 每月": (120, False), "120日均線 每天": (120, True),
         "200日均線 每月": (200, False), "200日均線 每天": (200, True)}
FIRST = m.START.year + 1 + m.TRAIN


def rule_args(rule, risks, shift=0):
    if RULES[rule] is None:
        return {}
    n, daily = RULES[rule]
    return {"risk": np.roll(risks[n], shift), "daily": daily}


def grid(job, risks, slip):
    g, cols, year, rule = job
    kw = rule_args(rule, risks)
    train = [m.strategy(p, cols, year - m.TRAIN, year - 1, slip, **kw)[0][-1] for p in m.PARAMS]
    best = int(np.argmax(train))
    curve, turn = m.strategy(m.PARAMS[best], cols, year, year, slip, **kw)
    return best, curve, turn


def chain(curves):
    level, parts = 1.0, []
    for c in curves:
        parts.append(level * c)
        level *= c[-1]
    return pd.Series(np.concatenate(parts))


def etf_curve(etf, days, slip, **kw):
    o, c = etf
    filled = pd.DataFrame(c).ffill().to_numpy()
    return m.run(o, c, filled, days, lambda t: [0], slip, rebalance=bool(kw),
                 dead=np.zeros((len(c), 1), bool), tax=0.001, **kw)[0]


def shifted(shift, picks, groups, etf, risks, days, slip):
    out = {}
    for (g, rule), best in picks.items():
        kw = rule_args(rule, risks, shift)
        if g == "0050":
            eq = pd.Series(etf_curve(etf, days, slip, **kw))
        else:
            eq = chain([m.strategy(m.PARAMS[b], groups[g], y, y, slip, **kw)[0] for y, b in best])
        out[g, rule] = (eq.iloc[-1] - 1, max_drawdown(eq))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shuffles", type=int, default=200)
    add_common(p, slip=0.2)
    a = p.parse_args()
    data, groups, dates = m.prepare(a)
    groups = {g: groups[g] for g in ("全部", "大型 >500億", "中型 50-500億")}  # 小型股動能無效,不再測
    index = load(TAIEX, 2690, a.refresh, end=a.end)["close"]
    risks = {n: (index > index.rolling(n).mean()).reindex(dates).ffill().fillna(False).to_numpy(bool) for n in (120, 200)}
    e = load(ETF, 2420, a.refresh, end=a.end).reindex(dates)
    etf = e[["open"]].to_numpy(), e[["close"]].to_numpy()
    years = range(FIRST, dates[-1].year + 1)
    days = m.days_of(FIRST, dates[-1].year)

    jobs = [(g, c, y, r) for r in RULES for g, c in groups.items() for y in years]
    rng = np.random.default_rng(0)
    # 平移至少 3 個月,且只在有均線的範圍內
    shifts = rng.integers(63, len(dates) - 63, a.shuffles).tolist()
    with ProcessPoolExecutor(initializer=m.setup, initargs=data) as pool:
        res = dict(zip([(j[0], j[2], j[3]) for j in jobs], pool.map(partial(grid, risks=risks, slip=a.slip), jobs, chunksize=2)))
        picks = {(g, r): [(y, res[g, y, r][0]) for y in years] for g in groups for r in RULES if RULES[r]}
        picks |= {("0050", r): None for r in RULES if RULES[r]}
        luck = list(pool.map(partial(shifted, picks=picks, groups=groups, etf=etf, risks=risks, days=days, slip=a.slip),
                             shifts, chunksize=4))
    rows, yearly = [], []
    for g in [*groups, "0050"]:
        for r in RULES:
            if g == "0050":
                eq = pd.Series(etf_curve(etf, days, a.slip, **rule_args(r, risks)))
            else:
                eq = chain([res[g, y, r][1] for y in years])
            ret, mdd = eq.iloc[-1] - 1, max_drawdown(eq)
            level = eq.groupby(m.YEAR[days]).last()
            yearly.append({"組別": g, "規則": r, **(level / level.shift(fill_value=1.0) - 1).to_dict()})
            row = {"組別": g, "規則": r, "報酬": ret, "年化": (1 + ret) ** (245 / len(eq)) - 1, "最大回撤": mdd}
            if RULES[r]:
                sims = np.array([x[g, r] for x in luck])
                row |= {"偏弱天數": 1 - risks[RULES[r][0]][days].mean(), "平移中位報酬": np.median(sims[:, 0]),
                        "報酬贏過平移": (sims[:, 0] < ret).mean(), "回撤贏過平移": (sims[:, 1] < mdd).mean()}
            rows.append(row)
    for name, t in (("total", rows), ("years", yearly)):
        t = pd.DataFrame(t)
        t.to_csv(m.HERE / "results" / f"momentum_cash_{name}.csv", index=False)
        num = t.columns[2:]
        t[num] = (t[num].astype(float) * 100).round(1)
        print(t.to_string(index=False, na_rep="-"))
    for n in risks:
        flips = np.flatnonzero(np.diff(risks[n][days].astype(int))).size
        print(f"{n} 日均線:樣本外期間強弱轉換 {flips} 次")


if __name__ == "__main__":
    main()
