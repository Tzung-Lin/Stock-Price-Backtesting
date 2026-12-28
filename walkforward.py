"""樣本外驗證 (walk-forward):用前 2 年挑出最好的參數,只在下一年驗證,逐年往後推。

股票為 2016-12-30 當時全部上市普通股的隨機抽樣 (含後來下市者;Yahoo 無資料者會列出),
依當時市值分組。每年重新開始,起始為現金。次日開盤成交,計入滑價與漲跌停。
候選參數:X、Y 各 1~6 共 36 組,加上移動停損 10/15/20% 搭配 X 1~6 共 18 組。
用法: python walkforward.py [--sample 300] [--slip 0.2] [--end 2026-12-23] [--refresh]
"""
import argparse
import random
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import add_common, buy_hold, limit_of, simulate, window
from smallcap import try_load

HERE = Path(__file__).parent
START, TRAIN = pd.Timestamp("2016-12-30"), 2
PARAMS = ([(x, y, None) for x in range(1, 7) for y in range(1, 7)]
          + [(x, 0, t) for x in range(1, 7) for t in (10, 15, 20)])


def label(p):
    return f"X{p[0]} 停損{p[2]}%" if p[2] else f"X{p[0]} Y{p[1]}"


def evaluate(df, code, slip, years):
    """{(驗證年, 階段): [各參數報酬..., 買進持有]};該段股價異常或資料不全則略過。"""
    out = {}
    for year in years:
        train = df.loc[str(year - TRAIN):str(year - 1)]
        test = df.loc[str(year)]
        if len(train) < 200 * TRAIN or len(test) < 20:
            continue
        if max(train.chg.abs().max(), test.chg.abs().max()) > 10.6:
            continue  # 超過漲跌停上限,多為減資等未正確還原
        for stage, d in (("train", train), ("test", test)):
            rets = [simulate(d, x, y, trail=t, slip=slip, limit=limit_of(code))[0].iloc[-1] - 1
                    for x, y, t in PARAMS]
            out[year, stage] = rets + [buy_hold(d).iloc[-1] - 1]
    return out


def job(item, slip, years):
    return item[0], evaluate(item[1], item[0], slip, years)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sample", type=int, default=300)
    p.add_argument("--seed", type=int, default=1)
    add_common(p, slip=0.2)
    a = p.parse_args()

    uni = pd.read_csv(HERE / "universe_20161230.csv", dtype={"code": str})
    uni = uni.iloc[sorted(random.Random(a.seed).sample(range(len(uni)), min(a.sample, len(uni))))]
    get = partial(try_load, end=a.end, days=2420, refresh=a.refresh)
    with ThreadPoolExecutor(4) as pool:
        raw = dict(zip(uni.code, pool.map(get, uni.code)))
    raw = {c: d for c, d in raw.items() if d is not None and START in d.index}
    missing = uni[~uni.code.isin(raw)]
    print(f"抽樣 {len(uni)} 檔,無資料 {len(missing)} 檔: {' '.join(missing.code)}")
    shares = uni.set_index("code").shares
    cap = pd.Series({c: shares[c] * d.raw_close[START] / 1e8 for c, d in raw.items()})
    last = max(d.index[-1] for d in raw.values())
    years = range(START.year + 1 + TRAIN, last.year + 1)

    items = [(c, window(d, len(d)).loc[START:]) for c, d in raw.items()]
    with ProcessPoolExecutor() as pool:
        res = dict(pool.map(partial(job, slip=a.slip, years=years), items, chunksize=4))

    groups = {"全部": cap.index, "大型 >500億": cap.index[cap > 500],
              "中型 50-500億": cap.index[(cap > 50) & (cap <= 500)], "小型 <=50億": cap.index[cap <= 50]}
    rows, fixed = [], PARAMS.index((3, 3, None))
    for g, codes in groups.items():
        for year in years:
            use = [c for c in codes if (year, "test") in res[c]]
            train = np.mean([res[c][year, "train"] for c in use], axis=0)
            test = np.mean([res[c][year, "test"] for c in use], axis=0)
            best = int(np.argmax(train[:-1]))
            rows.append({"組別": g, "驗證年": year, "檔數": len(use), "選中參數": label(PARAMS[best]),
                         "訓練報酬": train[best], "訓練持有": train[-1], "驗證報酬": test[best],
                         "驗證持有": test[-1], "固定X3Y3": test[fixed], "事後最佳": test[:-1].max(),
                         "驗證名次": int((test[:-1] > test[best]).sum()) + 1})
    out = pd.DataFrame(rows)
    show = out.copy()
    pct = ["訓練報酬", "訓練持有", "驗證報酬", "驗證持有", "固定X3Y3", "事後最佳"]
    show[pct] = (show[pct] * 100).round(1)
    print(f"資料到 {last.date()},滑價 {a.slip:g}%,單位 %;名次為 {len(PARAMS)} 組中的排名")
    print(show.to_string(index=False))
    print("\n各年驗證報酬連乘")
    for g, d in out.groupby("組別", sort=False):
        c = {k: ((1 + d[k]).prod() - 1) * 100 for k in ("驗證報酬", "固定X3Y3", "驗證持有")}
        print(f"  {g}: 選參數 {c['驗證報酬']:.1f}%  固定X3Y3 {c['固定X3Y3']:.1f}%  買進持有 {c['驗證持有']:.1f}%"
              f"  贏過持有 {(d['驗證報酬'] > d['驗證持有']).sum()}/{len(d)} 年")
    out.to_csv(HERE / "results" / "walkforward.csv", index=False)


if __name__ == "__main__":
    main()
