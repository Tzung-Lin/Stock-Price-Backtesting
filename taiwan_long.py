"""臺股個股 2009~2026:用 2008-12-31 當時的全部上市股票,檢驗現有策略與兩個常見的長期策略。

規則與參數全部事先固定。次日開盤成交,滑價 0.2%,計手續費、證交稅、漲跌停 (2015-06 前 7%)。
大盤用加權指數;報酬指數 (含股利) 以證交所公布值比較期間總報酬。
用法: python taiwan_long.py [--slip 0.2] [--end 2026-12-23]
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import breakout as b
import momentum as m
from backtest import DATA, fetch
from longterm import cagr, drawdown, index_close

HERE = Path(__file__).parent
LISTED, FIRST = pd.Timestamp("2008-12-31"), pd.Timestamp("2009-03-02")
PERIODS = {"全期": ("2009", "2026"), "2009-2018": ("2009", "2018"), "2019-2026": ("2019", "2026")}


def stock(code):
    path = DATA / "long" / f"{code}.csv"
    if not path.exists():
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fetch(code, 4300).to_csv(path)
        except Exception as error:  # 多為已下市,Yahoo 無資料
            print(f"  {code}: {error!r}"[:80])
            return None
    return pd.read_csv(path, index_col="date", parse_dates=True)


def ranked(score, cols, frac):
    def pick(t):
        ok = ~np.isnan(m.C[t, cols]) & ~np.isnan(score[t, cols])
        use = cols[ok]
        return use[np.argsort(-score[t, use], kind="stable")[:max(m.MIN_HOLD, round(len(use) * frac))]]
    return pick


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--slip", type=float, default=0.2)
    p.add_argument("--end", type=pd.Timestamp)
    a = p.parse_args()
    uni = pd.read_csv(HERE / "universe_20081231.csv", dtype={"code": str}).set_index("code")
    with ThreadPoolExecutor(4) as pool:
        raw = dict(zip(uni.index, pool.map(stock, uni.index)))
    raw = {c: d.loc[:a.end] for c, d in raw.items() if d is not None and (d.index <= LISTED).any() and (d.index > LISTED).any()}
    print(f"{len(uni)} 檔,有資料 {len(raw)} 檔")
    opens, closes = m.build_panel(raw)
    size = pd.Series({c: uni.shares[c] * d.raw_close.loc[:LISTED].iloc[-1] / 1e8 for c, d in raw.items()})[closes.columns].to_numpy()
    f = closes.ffill()
    vol = -f.pct_change().rolling(252).std().where(closes.notna().rolling(252).sum() > 200).to_numpy()
    mom = m.scores(closes, 12, 1)
    chg = closes.pct_change(fill_method=None) * 100
    sig = {"dip": ((chg <= -3 + 1e-3).to_numpy(), (chg >= 3 - 1e-3).to_numpy()), "break": b.signals(closes, 20, 10)}
    b.setup((opens.to_numpy(), closes.to_numpy(), closes.index, {}), sig, m.scores(closes, 1, 0))
    days = np.flatnonzero(closes.index >= FIRST)
    dates = closes.index[days]
    index = index_close("^TWII").reindex(closes.index).ffill()

    out = []
    for g, cols in {"全部": np.arange(len(size)), "大型前100": np.sort(np.argsort(-size)[:100])}.items():
        run = lambda pick, **k: m.run(m.O, m.C, m.F, days, pick, a.slip, **k)[0]
        curves = {
            "跌3買漲3賣(各自資金)": b.run("dip", cols, days, a.slip)[0],
            "突破20/10(各自資金)": b.run("break", cols, days, a.slip)[0],
            "突破20/10(共用20檔)": b.run("break", cols, days, a.slip, slots=20)[0],
            "動能12-1 前10%": run(ranked(mom, cols, 0.1)),
            "低波動 前20%": run(ranked(vol, cols, 0.2)),
            "同股買進持有": run(lambda t: cols[~np.isnan(m.C[t, cols])], rebalance=False),
        }
        curves["加權指數(不含股利)"] = (index[dates] / index[dates].iloc[0]).to_numpy()
        for k, v in curves.items():
            eq = pd.Series(v, index=dates)
            row = {"股票": g, "策略": k}
            for name, (s, e) in PERIODS.items():
                row[f"{name} 年化"], row[f"{name} 回撤"] = cagr(eq.loc[s:e]) * 100, drawdown(eq.loc[s:e]) * 100
            out.append(row)
    t = pd.DataFrame(out)
    t.to_csv(HERE / "results" / "taiwan_long.csv", index=False)
    print(t.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
