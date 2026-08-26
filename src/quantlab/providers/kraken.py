"""Kraken public market data over plain REST.

Deliberately not routed through ccxt. ccxt is excellent locally but adds ~80MB
to a serverless bundle for one exchange's public endpoints, so the deployed app
talks to Kraken directly with `requests` -- already a dependency -- and stays
small and quick to cold-start.

Kraken is the default live source for the web app because it needs no API key,
has no daily request cap, and (unlike Binance) does not block US datacentre IPs,
which is where the functions run.
"""
from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
import requests

from quantlab.errors import BadResponseError, ProviderError
from quantlab.providers.base import Quote, normalize_ohlcv

BASE_URL = "https://api.kraken.com/0/public"

# Kraken expresses candle size in minutes.
_INTERVAL_MINUTES = {
    "1min": 1, "5min": 5, "15min": 15, "30min": 30, "60min": 60,
    "hourly": 60, "4h": 240, "daily": 1440, "weekly": 10080,
}

# Kraken's own tickers for assets whose common name differs.
_ASSET_ALIASES = {"BTC": "XBT", "DOGE": "XDG"}


class KrakenProvider:
    """Public OHLC and ticker data from Kraken. No API key required."""

    name = "kraken"

    def __init__(self, session: requests.Session | None = None, timeout: float = 20.0) -> None:
        self.session = session or requests.Session()
        self.timeout = timeout

    @staticmethod
    def pair(symbol: str, market: str) -> str:
        base = _ASSET_ALIASES.get(symbol.upper(), symbol.upper())
        return f"{base}{market.upper()}"

    def _get(self, endpoint: str, params: dict) -> dict:
        try:
            response = self.session.get(f"{BASE_URL}/{endpoint}", params=params, timeout=self.timeout)
        except requests.RequestException as exc:
            raise ProviderError(f"kraken: request failed: {exc}") from exc

        if response.status_code != 200:
            raise ProviderError(f"kraken: HTTP {response.status_code}: {response.text[:200]}")
        try:
            payload = response.json()
        except ValueError as exc:
            raise BadResponseError(f"kraken: response was not JSON: {response.text[:200]}") from exc

        # Kraken reports problems in an "error" array alongside HTTP 200.
        errors = payload.get("error") or []
        if errors:
            message = "; ".join(str(e) for e in errors)
            if "Unknown asset pair" in message:
                raise ProviderError(
                    f"kraken: unknown pair {params.get('pair')!r}. "
                    f"Kraken uses XBT for Bitcoin; try another symbol or market."
                )
            raise ProviderError(f"kraken: {message}")

        result = payload.get("result")
        if not isinstance(result, dict):
            raise BadResponseError(f"kraken: unexpected payload keys: {list(payload)}")
        return result

    def fetch_ohlcv(
        self, symbol: str = "BTC", market: str = "USD", interval: str = "daily", limit: int | None = None
    ) -> pd.DataFrame:
        interval = interval.lower()
        if interval not in _INTERVAL_MINUTES:
            raise ValueError(
                f"Unsupported interval {interval!r} for Kraken. Use one of {', '.join(_INTERVAL_MINUTES)}."
            )

        pair = self.pair(symbol, market)
        result = self._get("OHLC", {"pair": pair, "interval": _INTERVAL_MINUTES[interval]})

        # The candle array sits under Kraken's canonical pair name (e.g.
        # "XXBTZUSD"), which is not the one we asked with -- take the only
        # non-"last" key rather than guessing the normalisation.
        candles = next((v for k, v in result.items() if k != "last" and isinstance(v, list)), None)
        if not candles:
            raise BadResponseError(f"kraken: no candles returned for {pair}")

        frame = pd.DataFrame(
            candles, columns=["time", "open", "high", "low", "close", "vwap", "volume", "count"]
        )
        frame.index = pd.to_datetime(frame.pop("time"), unit="s", utc=True)
        frame = normalize_ohlcv(frame, source="kraken")
        return frame.tail(limit) if limit else frame

    def fetch_quote(self, symbol: str = "BTC", market: str = "USD") -> Quote:
        pair = self.pair(symbol, market)
        result = self._get("Ticker", {"pair": pair})
        block = next((v for v in result.values() if isinstance(v, dict)), None)
        if not block:
            raise BadResponseError(f"kraken: no ticker returned for {pair}")

        def first(key: str) -> float | None:
            value = block.get(key)
            if isinstance(value, list) and value:
                value = value[0]
            try:
                return float(value)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                return None

        price = first("c")  # c = last trade closed [price, lot volume]
        if price is None:
            raise BadResponseError(f"kraken: ticker for {pair} had no last price")

        return Quote(
            symbol=symbol.upper(), market=market.upper(), price=price,
            timestamp=datetime.now(timezone.utc), source="kraken",
            bid=first("b"), ask=first("a"),
        )
