# high-frequency-crypto-bot

A crypto trading-algorithm lab: live market data, technical indicators, a
backtester that does not lie to you, and a paper-trading loop.

Data comes from **Alpha Vantage** (research history, daily bars) and **CCXT**
(live minute bars, no API key needed). Strategies are plain Python objects that
map an OHLCV frame to a target position weight.

```
providers  ->  indicators  ->  strategies  ->  backtest  ->  paper trading
```

---

## Read this before you build anything

**Alpha Vantage's free tier is 25 requests per day and 5 per minute.** That is
the single most important design constraint in this repo, and it rules out
high-frequency trading on that feed. Some arithmetic:

| Poll interval | Requests/day | Fits in 25/day? |
|---|---|---|
| every 1 s | 86,400 | no |
| every 1 min | 1,440 | no |
| every 15 min | 96 | no |
| **every 58 min** | **~25** | **yes, exactly** |

So the free Alpha Vantage tier supports roughly **one poll per hour**. This is
not a flaw in the library — it is what the plan is.

The repo handles that honestly rather than pretending otherwise:

- **Alpha Vantage** → research, backtests, daily/intraday history, quotes.
- **CCXT** → live polling and anything latency-sensitive. It reads public
  exchange endpoints, needs no key, and allows requests *per second*.

`quantlab live` checks your poll interval against the provider's daily budget
before it starts, and raises the interval rather than burning your whole day's
quota in 25 minutes.

If you genuinely want high-frequency execution, you need an exchange WebSocket
feed (`ccxt.pro`, or a native exchange SDK) and colocation-grade latency.
Alpha Vantage is the wrong tool for that, and no amount of code fixes it.

---

## Setup

```bash
git clone https://github.com/DAKSHPATELL/high-frequency-crypto-bot.git
cd high-frequency-crypto-bot
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"

cp .env.example .env
# Put your key in .env:  ALPHAVANTAGE_API_KEY=...
```

Get a free key at <https://www.alphavantage.co/support/#api-key>.

`.env` is gitignored. The key is never written to any tracked file, never
included in a cache key, and never logged.

Verify everything works — this costs 2 of your 25 daily requests:

```bash
python scripts/smoke_live.py
```

---

## Usage

```bash
quantlab quota                       # how much budget is left today
quantlab quote --symbol BTC          # realtime price          [1 request]
quantlab strategies                  # list strategies

# Pull history once, then iterate on it offline for free
quantlab fetch --interval daily --out data/btc.csv             # [1 request]

quantlab backtest --csv data/btc.csv --strategy ema_cross
quantlab backtest --csv data/btc.csv --strategy ema_cross --param fast=8 --param slow=21
quantlab compare  --csv data/btc.csv                           # all strategies

# Paper trade. Use ccxt for anything faster than hourly.
quantlab live --provider ccxt --interval 1min --poll 60 --strategy ema_cross
```

The `fetch`-then-`backtest --csv` pattern is the one to internalise: **one**
request buys you unlimited backtesting. Responses are also cached on disk
(5 min for intraday, 6 h for daily), so repeated calls do not re-spend budget.

### Python API

```python
from quantlab.providers import AlphaVantageProvider
from quantlab.strategies import build_strategy
from quantlab.backtest import run_backtest, buy_and_hold

bars = AlphaVantageProvider().fetch_ohlcv("BTC", "USD", interval="daily")
result = run_backtest(bars, build_strategy("ema_cross", fast=10, slow=30))

print(result.summary())
print(result.trades())
print(result.metrics.sharpe, result.metrics.max_drawdown)
```

---

## Why the backtest numbers are trustworthy

Most homemade backtesters are optimistic because of two bugs. Both are closed
here, and both are covered by tests that fail loudly if they regress.

**1. Execution lag.** A signal computed from bar *t*'s close cannot be filled at
bar *t*'s close. The engine enforces `position = target_weight.shift(1)`, so a
signal formed on bar *t* is held over bar *t+1*.

`tests/test_backtest.py::test_lag_strips_the_same_bar_edge` builds a strategy
that goes long whenever the current bar closed up — free money under same-bar
execution — and asserts the engine captures less than half of that impossible
P&L.

**2. Look-ahead in indicators.** Every indicator is causal: appending future
bars must never change a past value. `tests/test_indicators.py::TestCausality`
asserts this for all eight indicators by recomputing on a truncated frame,
and `tests/test_strategies.py::test_signals_are_causal` does the same for
every strategy. `indicators.donchian` is shifted a bar so a breakout is tested
against the *prior* range, not one containing the breakout itself.

**Costs are charged on traded notional**, `|Δposition| × (fee + slippage)`,
defaulting to 10 bps + 5 bps per side. A strategy that flips position every bar
pays for it — which is exactly the discipline a high-frequency idea needs
before it meets a real venue.

**Every backtest prints the edge over buy-and-hold.** In crypto, buy-and-hold
is a brutally strong benchmark and most strategies lose to it. That line is the
one worth reading.

### What is still *not* modelled

Be aware of these before trusting a result:

- **No order book.** Slippage is a flat rate, not a function of your size.
- **No funding, borrow, or liquidation** for shorts and leverage.
- **No partial fills or rejects.** Every order fills completely.
- **No survivorship or delisting handling** across multiple assets.
- **Backtests overfit.** Tuning `--param` until Sharpe looks good is how you
  build a strategy that works perfectly on the past and nowhere else. Hold out
  a period you never look at until the end.

---

## Layout

```
api/                   Vercel serverless functions (thin transport shims)
public/                dashboard: index.html, app.js, styles.css
src/quantlab/
  config.py            env-driven settings, key loading
  web.py               HTTP adapter: routing, payload shaping, error mapping
  ratelimit.py         persistent daily/minute quota (survives restarts)
  cache.py             TTL disk cache, keyed without the API key
  providers/
    base.py            provider protocol + canonical OHLCV contract
    alphavantage.py    AV client: parsing, error translation, caching
    kraken.py          public REST, no key, no ccxt dependency
    ccxt_feed.py       exchange public data, for live/HF polling
    sample.py          deterministic synthetic bars for offline work
  indicators.py        SMA, EMA, RSI, MACD, ATR, Bollinger, Donchian, z-score
  strategies/
    ema_cross.py         trend following, optional vol targeting
    rsi_reversion.py     mean reversion with a trend filter
    donchian_breakout.py breakout, asymmetric entry/exit windows
  backtest/
    engine.py          vectorised backtester with the execution lag
    metrics.py         Sharpe, Sortino, max DD, Calmar, profit factor, ...
  live/
    paper_broker.py    position + P&L accounting
    runner.py          quota-aware polling loop
  cli.py
```

## Writing a strategy

Subclass `Strategy` and return a target weight per bar: `+1` long, `0` flat,
`-1` short. The only rule is causality — bar *t*'s value may use data up to and
including bar *t*, never after.

```python
import pandas as pd
from quantlab.indicators import rsi
from quantlab.strategies import REGISTRY
from quantlab.strategies.base import Strategy

class MyStrategy(Strategy):
    warmup = 50   # bars needed before a non-zero weight

    def generate_signals(self, frame: pd.DataFrame) -> pd.Series:
        signal = rsi(frame["close"], 14) < 40
        return signal.astype(float)

REGISTRY["my_strategy"] = MyStrategy   # now visible to the CLI
```

`tests/test_strategies.py` runs its contract checks over everything in
`REGISTRY`, so a registered strategy is causality-tested automatically.

---

## Tests

```bash
pytest          # 209 tests, fully offline: no API key, no network
ruff check src tests
```

The suite replays captured Alpha Vantage responses from `tests/fixtures/`,
including the pre-2024 `DIGITAL_CURRENCY_DAILY` schema (`4b. close (USD)`) and
the post-2024 one (`4. close`) — the client parses both, so it keeps working
whichever the API returns.

---

## Going live with real money

This repo cannot place a real order. `PaperBroker` is the only execution path,
no exchange trading key is ever read, and that is deliberate.

Before wiring a real venue, you need at minimum: idempotent order submission,
reconciliation against exchange state on restart, a kill switch and position
limits, handling of partial fills and rejects, and a paper-trading record long
enough to be evidence rather than hope.

Trading crypto with leverage can lose more than you deposit. Nothing here is
financial advice.

## The `legacy/` directory

The original PPO / Deep-RL prototype (`main.py`, `data_feed.py`,
`trading_env.py`) is preserved under `legacy/`. It is not wired into
`quantlab`; `legacy/README.md` explains what it did, the three modelling
problems that made its results untrustworthy, and how to run it against the new
data layer.

## Spinning this out as its own repo

To publish the `quantlab` package as a standalone repository:

```bash
./scripts/create_repo.sh quant-alpha-lab --private
```

Needs the [GitHub CLI](https://cli.github.com) (`gh auth login`). Pass
`--public` instead if you want it world-readable.

## Licence

MIT
