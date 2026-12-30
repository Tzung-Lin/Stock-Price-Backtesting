"""實際上市的策略型 ETF 與同市場大盤 ETF 比較 (含股利、已扣內扣費用)。

期間為兩者都有資料的全部期間。只能買到存活至今的 ETF,結果偏樂觀。
用法: python etfs.py [--end 2026-12-23] [--refresh]
"""
import argparse
import time
import urllib.parse
from pathlib import Path

import pandas as pd

from backtest import get_json
from longterm import cagr, drawdown, rolling_wins

HERE = Path(__file__).parent
FUNDS = {"SPY": [("MTUM", "動能"), ("QUAL", "品質"), ("USMV", "低波動"), ("VLUE", "價值"), ("RSP", "等權重"), ("IWM", "小型股"),
                 ("IWD", "大型價值"), ("IWF", "大型成長"), ("QQQ", "那斯達克100"), ("VIG", "股利成長"), ("SCHD", "高股息"), ("PDP", "動能(較早)"),
                 ("SPLV", "低波動(較早)"), ("PRF", "基本面加權"), ("IJR", "小型股S&P600"), ("COWZ", "現金流")],
         "0050.TW": [("0051.TW", "中型100"), ("0056.TW", "高股息"), ("00713.TW", "高息低波"), ("00701.TW", "低波動"),
                     ("00692.TW", "公司治理"), ("006208.TW", "同追蹤臺灣50")]}
SINCE = {"0050.TW": "2015-01-05"}  # Yahoo 更早的分割與股利還原有誤


def adjusted(symbol, refresh=False):
    path = HERE / "data" / "long" / f"{symbol}.csv"
    if refresh or not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        res = get_json(f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(symbol)}"
                       f"?period1=631152000&period2={int(time.time())}&interval=1d&events=div,split")["chart"]["result"][0]
        stamp = pd.Timestamp("1970-01-01") + pd.to_timedelta(res["timestamp"], unit="s")
        index = stamp.tz_localize("UTC").tz_convert(res["meta"]["exchangeTimezoneName"]).date
        s = pd.Series(res["indicators"]["adjclose"][0]["adjclose"], index=index, name="close").dropna()
        s[~s.index.duplicated(keep="last")].to_csv(path, index_label="date")
        time.sleep(0.4)
    return pd.read_csv(path, index_col="date", parse_dates=True)["close"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--end", type=pd.Timestamp)
    p.add_argument("--refresh", action="store_true")
    a = p.parse_args()
    rows = []
    for base, funds in FUNDS.items():
        market = adjusted(base, a.refresh).loc[SINCE.get(base):a.end]
        for symbol, kind in funds:
            both = pd.concat([adjusted(symbol, a.refresh).loc[:a.end], market], axis=1, keys=["f", "m"], join="inner").dropna()
            f, k = both.f / both.f.iloc[0], both.m / both.m.iloc[0]
            years = both.index.year
            ann = both.groupby(years).last().pct_change().dropna()
            rows.append({"大盤": base, "ETF": symbol, "類型": kind, "起": both.index[0].date(), "ETF年化": cagr(f) * 100, "大盤年化": cagr(k) * 100,
                         "差": (cagr(f) - cagr(k)) * 100, "ETF回撤": drawdown(f) * 100, "大盤回撤": drawdown(k) * 100,
                         "贏的年數": f"{(ann.f > ann.m).sum()}/{len(ann)}", "滾動5年勝率": rolling_wins(f, k, 5) * 100,
                         "最大單日": both.f.pct_change().abs().max() * 100})
    t = pd.DataFrame(rows)
    t.drop(columns="最大單日").to_csv(HERE / "results" / "etfs.csv", index=False)
    print(t.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
