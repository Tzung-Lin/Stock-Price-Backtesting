# Stock-Price-Backtesting
Stock Price Backtesting


## 臺股權值股「跌 X% 買、漲 Y% 賣」回測

需要 Python 3 與 pandas、numpy,股價來自 Yahoo Finance (還原股利)。

```bash
python backtest.py --x 3 --y 3 --refresh          # 訊號當日收盤價成交
python backtest.py --x 3 --y 3 --fill next_open   # 隔日開盤價成交
python -m unittest                                # 測試
```

- 股票清單與手續費 (0.1425%)、證交稅 (0.3%) 在 `backtest.py` 開頭設定。
- `results/grid_*.csv`: 各檔在每組 X/Y 的報酬;`results/trades_*.csv`: 指定 X/Y 的逐筆交易。
