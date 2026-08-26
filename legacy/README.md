# legacy — original PPO prototype

The first pass at this project: a Deep-RL (PPO) crypto bot built on `ccxt` +
`yfinance` and a custom Gymnasium environment. Kept for reference; it is not
wired into the `quantlab` package.

| File | What it was |
|---|---|
| `data_feed.py` | ccxt/yfinance fetcher — superseded by `quantlab.providers` |
| `trading_env.py` | Gymnasium env with RSI/MACD — indicators now in `quantlab.indicators` |
| `main.py` | PPO train + backtest loop |
| `requirements.txt` | original deps (gym, stable-baselines3, shimmy, ta) |
| `README_original.md` | the original project README |

## Why it was set aside

Three things in the prototype make its results untrustworthy, all of which the
new engine fixes:

1. **Same-bar execution.** `_next_observation()` hands the agent bar *t*'s
   close, and `step()` fills the resulting action at that same
   `self.df.loc[current_step, 'close']`. You only know a bar's close once the
   bar has ended, so that fill is not reachable live — least of all on the
   1-minute bars `data_feed.py` requests. `quantlab.backtest` shifts positions
   by one bar, so a signal formed on bar *t* is held over bar *t+1*.
2. **No transaction costs.** Buys and sells are filled at the exact close with
   no fee or slippage, despite the README advertising fee simulation. The new
   engine charges `|Δposition| × (fee + slippage)`.
3. **`df.fillna(0)` on indicator warm-up.** A zero RSI is not a missing RSI —
   it is a maximally-oversold reading, so the agent trains on ~30 fabricated
   extreme-signal bars. `quantlab` keeps warm-up as NaN and holds the weight at
   flat until an indicator is genuinely defined.

## Reviving it

Point it at the new data layer and it works on clean bars:

```python
from quantlab.providers import CCXTProvider

bars = CCXTProvider().fetch_ohlcv("BTC", "USD", interval="1min", limit=1000)
env = CryptoTradingEnv(bars.reset_index(drop=True))
```

Install the extra deps first: `pip install -r legacy/requirements.txt`.
Any P&L it reports still carries problems 1 and 2 above.
