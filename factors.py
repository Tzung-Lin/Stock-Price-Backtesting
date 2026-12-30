"""用 Ken French 資料庫的投資組合,檢驗知名選股策略長期是否優於大盤 (含下市公司、含股利)。

美國 1926 年起,日本、歐洲、亞太 (不含日本) 1990 年起;皆為美元計價、市值加權、只做多的組合。
原始資料不含交易成本;此處以「假設的年換手率 x 來回成本」估計扣除。
用法: python factors.py [--cost 0.5] [--end 2026-12] [--refresh]
"""
import argparse
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{}_CSV.zip"
# (策略, 檔案, 欄位, 假設年換手倍數, 論文發表年)
US = [("動能 (近12月最強10%)", "10_Portfolios_Prior_12_2", "Hi PRIOR", 4.0, 1993),
      ("短期反轉 (上月最弱10%)", "10_Portfolios_Prior_1_0", "Lo PRIOR", 10.8, 1990),
      ("低波動 (最低20%)", "Portfolios_Formed_on_VAR", "Lo 20", 2.0, 2006),
      ("價值 (最便宜20%)", "Portfolios_Formed_on_BE-ME", "Hi 20", 0.3, 1992),
      ("品質 (獲利最高20%)", "Portfolios_Formed_on_OP", "Hi 20", 0.3, 2013),
      ("小型股 (最小20%)", "Portfolios_Formed_on_ME", "Lo 20", 0.3, 1981)]
ABROAD = [("動能 (大型股最強30%)", "{}_6_Portfolios_ME_Prior_12_2", "BIG HiPRIOR", 3.0),
          ("價值 (大型股最便宜30%)", "{}_6_Portfolios_ME_BE-ME", "BIG HiBM", 0.3),
          ("品質 (大型股獲利最高30%)", "{}_6_Portfolios_ME_OP", "BIG HiOP", 0.3)]
REGIONS = {"日本": "Japan", "歐洲": "Europe", "亞太": "Asia_Pacific_ex_Japan"}


def parse(text):
    """取檔案中第一張月報酬表 (市值加權),缺值為 nan,單位為小數。"""
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith(",") and "," in l[1:])
    rows = [lines[start]]
    for line in lines[start + 1:]:
        if not line[:6].strip().isdigit() or len(line.split(",")[0].strip()) != 6:
            break
        rows.append(line)
    t = pd.read_csv(io.StringIO("\n".join(rows)), index_col=0, skipinitialspace=True)
    t.columns = t.columns.str.strip()
    t.index = pd.PeriodIndex(t.index.astype(str), freq="M")
    return t.astype(float).where(lambda v: v > -99) / 100


def table(name, refresh=False):
    path = HERE / "data" / "french" / f"{name}.zip"
    if refresh or not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL.format(name), timeout=60) as r:
            path.write_bytes(r.read())
    with zipfile.ZipFile(path) as z:
        return parse(z.read(z.namelist()[0]).decode("latin1"))


def annual(r):
    return (1 + r).prod() ** (12 / len(r)) - 1


def summary(r, market, rf):
    """r、market 為月報酬。alpha 為 CAPM 超額報酬 (年化) 與 t 值。"""
    eq, base = (1 + r).cumprod(), (1 + market).cumprod()
    ratio = np.r_[1.0, (eq / base).to_numpy()]
    x, y = (market - rf).to_numpy(), (r - rf).to_numpy()
    design = np.c_[np.ones(len(x)), x]
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    error = y - design @ coef
    var = error @ error / (len(x) - 2) * np.linalg.inv(design.T @ design)
    top = np.maximum.accumulate(np.r_[1.0, eq.to_numpy()])
    wins = lambda n: (ratio[n:] > ratio[:-n]).mean() if len(ratio) > n else np.nan
    return {"年化": annual(r), "大盤年化": annual(market), "差": annual(r) - annual(market),
            "最大回撤": (np.r_[1.0, eq.to_numpy()] / top - 1).min(), "滾動10年勝率": wins(120), "滾動20年勝率": wins(240),
            "夏普": y.mean() / y.std() * 12 ** 0.5, "大盤夏普": x.mean() / x.std() * 12 ** 0.5, "alpha t值": coef[0] / var[0, 0] ** 0.5}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cost", type=float, default=0.5, help="賣出再買進一次的來回成本 %%")
    p.add_argument("--end", default=None)
    p.add_argument("--refresh", action="store_true")
    a = p.parse_args()
    f = table("F-F_Research_Data_Factors", a.refresh).loc[:a.end]
    market, rf = f["Mkt-RF"] + f["RF"], f["RF"]
    rows, eras, us = [], [], {}

    def add(place, name, gross, turn, market, rf):
        gross = gross.loc[:a.end].dropna()
        idx = gross.index.intersection(market.index)
        net = gross[idx] - turn * a.cost / 100 / 12
        rows.append({"地區": place, "策略": name, "起": str(idx[0]), "未扣成本年化": annual(gross[idx]), **summary(net, market[idx], rf[idx])})
        return net

    for name, file, col, turn, year in US:
        us[name] = net = add("美國", name, table(file, a.refresh)[col], turn, market, rf)
        row = {"策略": name, "發表年": year}
        for s, e in (("1926", "1962"), ("1963", "1989"), ("1990", "2006"), ("2007", None)):
            n = net.loc[s:e]
            row[f"{s}~{e or '今'}"] = annual(n) - annual(market[n.index]) if len(n) > 60 else np.nan
        n = net.loc[str(year + 1):]
        row["發表後"] = annual(n) - annual(market[n.index])
        eras.append(row)
    trio = pd.concat([us[US[i][0]] for i in (0, 3, 4)], axis=1).dropna().mean(axis=1)
    rows.append({"地區": "美國", "策略": "動能+價值+品質 各1/3", "起": str(trio.index[0]), "未扣成本年化": np.nan, **summary(trio, market[trio.index], rf[trio.index])})
    for place, key in REGIONS.items():
        g = table(f"{key}_3_Factors", a.refresh).loc[:a.end]
        m, r = g["Mkt-RF"] + g["RF"], g["RF"]
        nets = [add(place, name, table(file.format(key), a.refresh)[col], turn, m, r) for name, file, col, turn in ABROAD]
        mix = pd.concat(nets, axis=1).dropna().mean(axis=1)
        rows.append({"地區": place, "策略": "三者各1/3", "起": str(mix.index[0]), "未扣成本年化": np.nan, **summary(mix, m[mix.index], r[mix.index])})
    for file, data in (("total", rows), ("eras", eras)):
        t = pd.DataFrame(data)
        t.to_csv(HERE / "results" / f"factors_{file}.csv", index=False)
        keep = {"夏普", "大盤夏普", "alpha t值", "發表年"}
        for c in t.select_dtypes("number").columns:
            t[c] = t[c].round(2) if c in keep else (t[c] * 100).round(1)
        print(t.to_string(index=False, na_rep="-"))
        print()
    print("資料至", market.index[-1])


if __name__ == "__main__":
    main()
