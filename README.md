# Stock-Price-Backtesting
Stock Price Backtesting


## 臺股權值股「跌 X% 買、漲 Y% 賣」回測

需要 Python 3 與 pandas、numpy,股價來自 Yahoo Finance (還原股利)。

```bash
python backtest.py --x 3 --y 3 --refresh          # 訊號次日開盤價成交 (預設)
python backtest.py --x 3 --y 3 --fill close --slip 0   # 當日收盤成交、無滑價 (理想化)
python backtest.py --days 250 --buy-pct 30 --sell-pct 50   # 250 個交易日,分批買賣
python backtest.py --trail 15 --ma 120            # 移動停損 15%,站上 120 日均線才買
python compare.py                                 # 各策略與大盤比較 (125/750/1250 日)
python world.py                                   # 臺美日韓港中德印大型股比較
python smallcap.py                                # 依 2023-11-17 當時市值分組,比較大型股與小型股
python walkforward.py --end 2026-12-23            # 樣本外驗證:前 2 年選參數,下一年驗證
python momentum.py --end 2026-12-23               # 相對強弱策略:每月買進近期最強的股票,同樣做樣本外驗證
python momentum_cash.py --end 2026-12-23          # 相對強弱 + 大盤跌破均線抱現金,0050 套用同規則對照
python breakout.py --end 2026-12-23               # 突破 20 日新高、跌破 10 日新低賣出
python longterm.py --end 2026-12-23               # 10 國指數數十年:進出場規則 vs 買進持有
python taiwan_long.py --end 2026-12-23            # 臺股個股 2009 年起,用 2008 年底名單
python fetch_per.py && python taiwan_factors.py --end 2026-12-23   # 臺股大型股的動能+價值+品質 (下載受 FinMind 流量限制)
python etfs.py --end 2026-12-23                   # 實際的策略型 ETF vs 大盤 ETF
python factors.py                                 # 學術資料 (美國 1926 起、日歐亞 1990 起) 的選股策略
python allocation.py --end 2026-12-23             # 0050 + 現金的不同比例、定期定額
python -m unittest                                # 測試
```

| 參數 | 預設 | 說明 |
|---|---|---|
| `--x` / `--y` | 3 / 3 | 當日跌 X% 買進、漲 Y% 賣出 |
| `--days` | 125 | 回測最近幾個交易日 |
| `--buy-pct` | 100 | 每次買進佔當下總資產 (現金 + 持股市值) 的 %,現金不足則買到用完 |
| `--sell-pct` | 100 | 每次賣出佔當下持股的 % |
| `--trail` | 無 | 移動停損:從進場後最高收盤價回落 N% 就全部賣出,取代「漲 Y% 賣」 |
| `--ma` | 無 | 趨勢條件:收盤價高於 N 日均線才買進 |
| `--fill` | next_open | `next_open` 隔日開盤成交、`close` 當日收盤成交 (實務上難以做到) |
| `--slip` | 0.1 | 滑價 %,買賣各一次 (`smallcap.py` 0.3、`walkforward.py` 0.2) |
| `--end` | 最新 | 資料截止日 (含),固定後結果可重現 |
| `--grid` | 1 2 3 4 5 6 | 掃描 X、Y 時使用的數值 |
| `--refresh` | | 重新下載股價 (否則使用 `data/` 快取) |

- 股票清單與手續費 (0.1425%)、證交稅 (0.3%) 在 `backtest.py` 開頭設定。
- 會與同期間的加權指數 (不含股利) 和 0050 (含股利) 買進持有比較;`results/equity_*.csv` 為每日權益曲線。
- `results/grid_*.csv`: 各檔在每組 X/Y 的報酬;`results/trades_*.csv`: 指定 X/Y 的逐筆成交。檔名含參數。

### 成交假設

- 開盤漲停視為買不到 (放棄),開盤跌停視為賣不掉 (順延到隔日);無法判斷盤中是否打開,採保守假設。
- 可買零碎股數,未計每筆最低手續費;閒置現金不計息。
- `universe_*.csv` 為證交所當日全部上市普通股與發行股數,用來依當時市值抽樣。
- `results/` 內的檔案皆以 `--end 2026-12-23` 產生。
