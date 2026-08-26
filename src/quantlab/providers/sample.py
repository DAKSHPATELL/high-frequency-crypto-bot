"""Deterministic synthetic market data.

Not a market feed. It exists so the dashboard renders with no key, no network
and no quota spend -- for local development, CI, and the first load of a fresh
deployment. Every surface that displays it must say so; `Quote.source` and the
provider name both read "sample" precisely so that label is hard to lose.

The generator is a seeded geometric random walk with a mild drift and
volatility clustering, which is enough to exercise trend, reversion and
breakout logic. It is not calibrated to any real asset and must never be used
to judge a strategy.
"""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from quantlab.providers.base import Quote, normalize_ohlcv

_FREQ = {
    "1min": "1min", "5min": "5min", "15min": "15min", "30min": "30min",
    "60min": "1h", "hourly": "1h", "daily": "1D", "weekly": "1W", "monthly": "1ME",
}

# Rough starting levels so the numbers on screen are not absurd.
_ANCHOR = {"BTC": 64_000.0, "ETH": 3_100.0, "SOL": 145.0, "XRP": 0.62, "DOGE": 0.16}


class SampleProvider:
    """Synthetic OHLCV, reproducible from (symbol, market, interval)."""

    name = "sample"

    def __init__(self, bars: int = 900, seed: int | None = None) -> None:
        self.bars = bars
        self.seed = seed

    def _rng(self, symbol: str, market: str, interval: str) -> np.random.Generator:
        # Seed from the request so the same chart is stable across reloads.
        key = self.seed if self.seed is not None else abs(hash((symbol, market, interval))) % (2**32)
        return np.random.default_rng(key)

    def fetch_ohlcv(
        self, symbol: str = "BTC", market: str = "USD", interval: str = "daily", limit: int | None = None
    ) -> pd.DataFrame:
        symbol, market, interval = symbol.upper(), market.upper(), interval.lower()
        if interval not in _FREQ:
            raise ValueError(f"Unsupported interval {interval!r}. Use one of {', '.join(_FREQ)}.")

        n = limit or self.bars
        rng = self._rng(symbol, market, interval)

        # Volatility clusters: an AR(1) on log-vol, so calm and violent regimes
        # alternate the way real crypto does, instead of uniform noise.
        shocks = rng.normal(0, 1, n)
        log_vol = np.zeros(n)
        for i in range(1, n):
            log_vol[i] = 0.94 * log_vol[i - 1] + 0.15 * rng.normal()
        # Clipped: an unclipped AR(1) in log-space compounds into
        # implausible 10x excursions over a few hundred bars.
        vol = 0.016 * np.clip(np.exp(log_vol - log_vol.mean()), 0.45, 2.4)

        drift = rng.uniform(-0.00035, 0.00075)
        returns = drift + vol * shocks
        close = _ANCHOR.get(symbol, 100.0) * np.exp(np.cumsum(returns))

        spread = np.abs(rng.normal(0, 0.45, n)) * vol * close
        gap = rng.normal(0, 0.25, n) * vol * close
        open_ = np.concatenate([[close[0]], close[:-1]]) + gap

        end = pd.Timestamp.now(tz="UTC").floor("min")
        index = pd.date_range(end=end, periods=n, freq=_FREQ[interval], tz="UTC")

        frame = pd.DataFrame(
            {
                "open": open_,
                "high": np.maximum.reduce([close, open_, close + spread]),
                "low": np.minimum.reduce([close, open_, close - spread]),
                "close": close,
                "volume": rng.uniform(50, 5_000, n) * (1 + 3 * vol / vol.mean()),
            },
            index=index,
        )
        return normalize_ohlcv(frame, source="sample")

    def fetch_quote(self, symbol: str = "BTC", market: str = "USD") -> Quote:
        frame = self.fetch_ohlcv(symbol, market, "1min", limit=2)
        price = float(frame["close"].iloc[-1])
        return Quote(
            symbol=symbol.upper(), market=market.upper(), price=price,
            timestamp=datetime.now(timezone.utc), source="sample",
            bid=price * 0.9999, ask=price * 1.0001,
        )
