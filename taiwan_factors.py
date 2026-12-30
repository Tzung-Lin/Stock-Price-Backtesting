"""臺股大型股的動能、價值、品質策略,2009~2026。規則全部事先固定。

股票池:當時市值前 150 大 (名單於 2009、2017、2023-11 更新,見 large_caps.csv)。每次買進分數最高的 20%,等額。
  動能 = 近 12 個月報酬 (略過最近 1 個月);價值 = 1/淨值比;品質 = ROE = 淨值比/本益比 (虧損者排最後)。
  三者各 1/3 = 三個獨立組合,每年初重新均分;綜合排名 = 三個名次平均後取前 20%。
本益比、淨值比為當日公告值,不含事後資料。次日開盤成交,計滑價、手續費、證交稅、漲跌停。
運氣檢定:把分數隨機換給池中別的股票。先執行 fetch_per.py 下載資料。
用法: python taiwan_factors.py [--slip 0.2] [--shuffles 200] [--end 2026-12-23]
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

import momentum as m
from backtest import DATA
from longterm import cagr, drawdown, rolling_wins

HERE = Path(__file__).parent
FIRST, FRACTION = pd.Timestamp("2009-03-02"), 0.2
NAMES = ["動能", "價值", "品質", "綜合排名"]
PERIODS = {"全期": (None, None), "2009-2016": (None, "2016"), "2017-2026": ("2017", None)}


def ranks(score, member):
    """每日在股票池內的百分位名次 (越高越好);缺值保持缺值。"""
    return pd.DataFrame(np.where(member, score, np.nan)).rank(axis=1, pct=True).to_numpy()


def build(end):
    lists = pd.read_csv(HERE / "large_caps.csv", dtype={"code": str}, parse_dates=["since"])
    codes = sorted(set(lists.code))
    raw = {c: pd.read_csv(DATA / "tw2007" / f"{c}.csv", index_col="date", parse_dates=True).loc[:end] for c in codes}
    opens, closes = m.build_panel(raw)
    dates = closes.index
    member = np.zeros(closes.shape, bool)
    changes = sorted(lists.since.unique())
    for start, stop in zip(changes, [*changes[1:], pd.Timestamp.max]):
        names = set(lists.code[lists.since == start])
        rows = (dates >= start) & (dates < stop)
        member[np.ix_(rows, [c in names for c in closes.columns])] = True
    per, pbr = {}, {}
    for c in codes:
        t = pd.read_csv(DATA / "per" / f"{c}.csv")
        if len(t):
            t.index = pd.to_datetime(t.date)
            per[c], pbr[c] = t.PER, t.PBR
    tidy = lambda d: pd.DataFrame(d).reindex(columns=closes.columns).reindex(dates).ffill(limit=5)
    per, pbr = tidy(per), tidy(pbr)
    pbr = pbr.where(pbr > 0)
    value = (1 / pbr).to_numpy()
    # 本益比為 0 表示虧損或無法計算:品質排最後
    roe = (pbr / per.where(per > 0)).fillna(-1.0).where(pbr.notna()).to_numpy()
    scores = {"動能": ranks(m.scores(closes, 12, 1), member), "價值": ranks(value, member), "品質": ranks(roe, member)}
    scores["綜合排名"] = sum(scores[n] for n in NAMES[:3]) / 3  # 任一缺值即不選
    ep = ranks((1 / per.where(per > 0)).fillna(0.0).where(pbr.notna()).to_numpy(), member)
    scores["價值(改用本益比)"] = ep
    return (opens.to_numpy(), closes.to_numpy(), dates, scores), member


def init(data, inside):
    global MEMBER
    m.setup(*data)
    MEMBER = inside


def picker(name, perm=None):
    score = m.SC[name] if perm is None else m.SC[name][:, perm]

    def pick(t):
        ok = np.flatnonzero(MEMBER[t] & ~np.isnan(m.C[t]))
        have = ok[~np.isnan(score[t, ok])]
        return have[np.argsort(-score[t, have], kind="stable")[:round(MEMBER[t].sum() * FRACTION)]]
    return pick


def pool_all(t):
    return np.flatnonzero(MEMBER[t] & ~np.isnan(m.C[t]))


def curve(name, days, slip, seed=None, every=1):
    perm = None if seed is None else np.random.default_rng(seed).permutation(m.C.shape[1])
    pick = pool_all if name == "同池等權" else picker(name, perm)
    return m.run(m.O, m.C, m.F, days, pick, slip, every=every)


def thirds(curves, years):
    """三個組合各 1/3,每年第一天重新均分。"""
    growth = np.vstack([np.r_[1.0, c[1:] / c[:-1]] for c in curves])
    growth[:, 0] = [c[0] for c in curves]
    level, part, out = 1.0, np.full(3, 1 / 3), []
    for i in range(growth.shape[1]):
        if i and years[i] != years[i - 1]:
            part = np.full(3, level / 3)
        part = part * growth[:, i]
        level = part.sum()
        out.append(level)
    return np.array(out)


def yearly_reset(name, days, slip):
    """每年第一個交易日全部重新均分 (上年底賣出、重新買入的成本照計);另回傳平均年換手。"""
    level, out, turns = 1.0, [], []
    for year in np.unique(m.YEAR[days]):
        part = days[m.YEAR[days] == year]
        c, turn = curve(name, part, slip)
        c = c.copy()
        c[-1] *= (1 - slip / 100) * (1 - m.FEE - m.TAX)
        out.append(level * c)
        level *= c[-1]
        turns.append(turn * 245 / len(part))
    return np.concatenate(out), np.mean(turns)


def luck(seed, days, slip):
    c = {n: curve(n, days, slip, seed)[0] for n in NAMES}
    c["三者各1/3"] = thirds([c[n] for n in NAMES[:3]], m.YEAR[days])
    return {k: v[-1] for k, v in c.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--slip", type=float, default=0.2)
    p.add_argument("--shuffles", type=int, default=200)
    p.add_argument("--end", type=pd.Timestamp)
    a = p.parse_args()
    data, inside = build(a.end)
    init(data, inside)
    dates = data[2]
    days = np.flatnonzero(dates >= FIRST)
    tr = pd.read_csv(DATA / "per" / "TAIEX_TR.csv")
    tr = pd.Series(tr.price.to_numpy(float), index=pd.to_datetime(tr.date)).reindex(dates).ffill().iloc[days]
    market = tr / tr.iloc[0]
    print(f"{dates[days[0]].date()} ~ {dates[-1].date()};池內平均 {inside[days].sum(1).mean():.0f} 檔,"
          f"三項分數齊全 {np.mean([(~np.isnan(m.SC['綜合排名'][t])).sum() for t in days]):.0f} 檔")
    curves, turns = {}, {}
    for name in [*NAMES, "價值(改用本益比)", "同池等權"]:
        curves[name] = curve(name, days, a.slip)[0]
    resets = {}
    for name in NAMES:
        resets[name], turns[name] = yearly_reset(name, days, a.slip)
        curves[f"{name} 每年均分"] = resets[name]
    curves["三者各1/3"] = thirds([curves[n] for n in NAMES[:3]], m.YEAR[days])
    quarter = {n: curve(n, days, a.slip, every=3)[0] for n in NAMES}
    curves["三者各1/3 每季換股"] = thirds([quarter[n] for n in NAMES[:3]], m.YEAR[days])
    curves["綜合排名 每季換股"] = quarter["綜合排名"]
    dear = {n: curve(n, days, 0.5)[0] for n in NAMES}
    dear["三者各1/3"] = thirds([dear[n] for n in NAMES[:3]], m.YEAR[days])
    with ProcessPoolExecutor(initializer=init, initargs=(data, inside)) as pool:
        sims = pd.DataFrame(pool.map(partial(luck, days=days, slip=a.slip), range(a.shuffles), chunksize=5))
    rows, yearly = [], {}
    for name, c in {**curves, "加權報酬指數": market.to_numpy()}.items():
        eq = pd.Series(c, index=dates[days])
        row = {"策略": name}
        for label, (s, e) in PERIODS.items():
            row[label] = cagr(eq.loc[s:e])
        row |= {"最大回撤": drawdown(eq), "滾動5年勝率": rolling_wins(eq, market, 5), "滾動10年勝率": rolling_wins(eq, market, 10),
                "滑價0.5%": cagr(pd.Series(dear[name], index=eq.index)) if name in dear else np.nan,
                "贏過亂選": (sims[name] < c[-1]).mean() if name in sims else np.nan, "年換手": turns.get(name, np.nan)}
        if name != "加權報酬指數":
            each = lambda s: s.groupby(s.index.year).last().pipe(lambda v: v / v.shift(fill_value=1.0) - 1)
            gap = each(eq) - each(market)
            row["超額t值"] = gap.mean() / gap.std() * len(gap) ** 0.5
        rows.append(row)
        level = eq.groupby(eq.index.year).last()
        yearly[name] = level / level.shift(fill_value=1.0) - 1
    t, y = pd.DataFrame(rows), pd.DataFrame(yearly)
    t.to_csv(HERE / "results" / "taiwan_factors.csv", index=False)
    y.to_csv(HERE / "results" / "taiwan_factors_years.csv", index_label="year")
    pct = [c for c in t.columns[1:] if c not in ("年換手", "超額t值")]
    t[pct] = (t[pct] * 100).round(1)
    print(t.round(1).to_string(index=False, na_rep="-"))
    print((y[["動能", "價值", "品質", "三者各1/3", "綜合排名", "同池等權", "加權報酬指數"]] * 100).round(1).to_string())


if __name__ == "__main__":
    main()
