"""下載大型股的歷史本益比、淨值比 (FinMind) 與加權報酬指數,存到 data/per/。

股票池為 2008、2016、2023 年底各自「當時」市值前 150 大的聯集,名單寫入 large_caps.csv。
FinMind 有流量上限:每次間隔數秒,遇到上限就等待後再試。可中斷後重跑,已下載者會略過。
用法: python fetch_per.py [--top 150]
"""
import argparse
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from backtest import DATA, fetch, get_json

HERE = Path(__file__).parent
LISTS = {"2008-12-31": "universe_20081231.csv", "2016-12-30": "universe_20161230.csv", "2023-11-17": "universe_20231117.csv"}
API = "https://api.finmindtrade.com/api/v4/data?dataset={}&data_id={}&start_date=2005-01-01"


def prices(code, folder="long", days=4300):
    """2008 年起的日線;已知抓不到者 (多為下市) 留空檔,不再重試。"""
    path = DATA / folder / f"{code}.csv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fetch(code, days).to_csv(path)
            time.sleep(0.4)
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise
            path.write_text("date,open,raw_close,close\n")
        except (KeyError, TypeError, ValueError):
            path.write_text("date,open,raw_close,close\n")
    return pd.read_csv(path, index_col="date", parse_dates=True)


def finmind(dataset, code, path):
    if path.exists():
        return
    for _ in range(40):
        try:
            pd.DataFrame(get_json(API.format(dataset, code))["data"]).to_csv(path, index=False)
            time.sleep(3)
            return
        except urllib.error.HTTPError as error:
            if error.code != 402:
                raise
            time.sleep(120)  # 已達流量上限
    raise SystemExit("FinMind 流量上限未恢復,請稍後重跑")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--top", type=int, default=150)
    a = p.parse_args()
    (DATA / "per").mkdir(parents=True, exist_ok=True)
    rows = []
    for day, file in LISTS.items():
        uni = pd.read_csv(HERE / file, dtype={"code": str})
        with ThreadPoolExecutor(4) as pool:
            data = dict(zip(uni.code, pool.map(prices, uni.code)))
        recent = {c: d.loc[pd.Timestamp(day) - pd.Timedelta(days=15):day] for c, d in data.items()}
        uni["cap"] = [recent[c].raw_close.iloc[-1] * s / 1e8 if len(recent[c]) else float("nan") for c, s in zip(uni.code, uni.shares)]
        print(day, "無股價", int(uni.cap.isna().sum()), "檔", flush=True)
        rows.append(uni.nlargest(a.top, "cap")[["code", "name", "cap"]].assign(since=day))
    lists = pd.concat(rows)
    lists.round(1).to_csv(HERE / "large_caps.csv", index=False)
    finmind("TaiwanStockTotalReturnIndex", "TAIEX", DATA / "per" / "TAIEX_TR.csv")
    codes = sorted(set(lists.code))
    with ThreadPoolExecutor(4) as pool:  # 2009-03 的 12 個月動能需要 2008-02 以前的股價
        list(pool.map(lambda c: prices(c, "tw2007", 4900), codes))
    for i, code in enumerate(codes, 1):
        finmind("TaiwanStockPER", code, DATA / "per" / f"{code}.csv")
        if i % 20 == 0:
            print(f"{i}/{len(codes)}", flush=True)
    print("完成", len(codes))


if __name__ == "__main__":
    main()
