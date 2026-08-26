"""CCXT provider -- the high-frequency half of the data layer.

Alpha Vantage is excellent for research history but is capped at 25 calls/day
on the free tier and has no streaming endpoint, so it cannot drive a live loop
that polls every few seconds. CCXT talks to exchange public REST endpoints
(no API key required for market data) with per-exchange limits measured in
requests *per second*.

Rule of thumb used throughout this project:
    Alpha Vantage -> research, backtests, daily bars, cross-asset context
    CCXT          -> live polling, minute bars, anything latency-sensitive

``ccxt`` is an optional dependency; import errors are raised only when this
provider is actually constructed.
"""
from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from quantlab.errors import ProviderError
from quantlab.providers.base import Quote, normalize_ohlcv

_TIMEFRAME_ALIASES = {
    "1min": "1m", "5min": "5m", "15min": "15m", "30min": "30m",
    "60min": "1h", "hourly": "1h", "daily": "1d", "weekly": "1w",
}


class CCXTProvider:
    """Public market data from any CCXT-supported exchange."""

    name = "ccxt"

    def __init__(self, exchange_id: str = "binance", exchange=None) -> None:
        self.exchange_id = exchange_id
        if exchange is not None:
            self.exchange = exchange
            return
        try:
            import ccxt  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ProviderError(
                "ccxt is not installed. Run: pip install ccxt"
            ) from exc
        if not hasattr(ccxt, exchange_id):
            raise ProviderError(f"ccxt has no exchange {exchange_id!r}")
        self.exchange = getattr(ccxt, exchange_id)({"enableRateLimit": True})

    @staticmethod
    def _pair(symbol: str, market: str) -> str:
        """'BTC' + 'USD' -> 'BTC/USDT' (most exchanges quote in USDT)."""
        if "/" in symbol:
            return symbol.upper()
        quote = "USDT" if market.upper() == "USD" else market.upper()
        return f"{symbol.upper()}/{quote}"

    @classmethod
    def _timeframe(cls, interval: str) -> str:
        return _TIMEFRAME_ALIASES.get(interval.lower(), interval.lower())

    def fetch_ohlcv(
        self, symbol: str = "BTC", market: str = "USD", interval: str = "1min", limit: int | None = 500
    ) -> pd.DataFrame:
        pair = self._pair(symbol, market)
        try:
            rows = self.exchange.fetch_ohlcv(pair, timeframe=self._timeframe(interval), limit=limit or 500)
        except Exception as exc:  # ccxt raises a wide family of errors
            raise ProviderError(f"ccxt/{self.exchange_id}: fetch_ohlcv failed for {pair}: {exc}") from exc

        if not rows:
            raise ProviderError(f"ccxt/{self.exchange_id}: no bars returned for {pair}")

        frame = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
        frame.index = pd.to_datetime(frame.pop("timestamp"), unit="ms", utc=True)
        return normalize_ohlcv(frame, source=f"ccxt/{self.exchange_id}")

    def fetch_quote(self, symbol: str = "BTC", market: str = "USD") -> Quote:
        pair = self._pair(symbol, market)
        try:
            ticker = self.exchange.fetch_ticker(pair)
        except Exception as exc:
            raise ProviderError(f"ccxt/{self.exchange_id}: fetch_ticker failed for {pair}: {exc}") from exc

        price = ticker.get("last") or ticker.get("close")
        if price is None:
            raise ProviderError(f"ccxt/{self.exchange_id}: ticker for {pair} had no last price")

        stamp = ticker.get("timestamp")
        when = (
            datetime.fromtimestamp(stamp / 1000, tz=timezone.utc)
            if stamp
            else datetime.now(timezone.utc)
        )
        return Quote(
            symbol=symbol.upper(), market=market.upper(), price=float(price),
            timestamp=when, source=f"ccxt/{self.exchange_id}",
            bid=ticker.get("bid"), ask=ticker.get("ask"),
        )
