"""Alpha Vantage crypto client.

Covers the three endpoints that matter for crypto strategy work:

    CRYPTO_INTRADAY         1/5/15/30/60min bars
    DIGITAL_CURRENCY_DAILY  daily bars (also WEEKLY / MONTHLY)
    CURRENCY_EXCHANGE_RATE  realtime rate, with bid/ask when available

Alpha Vantage signals failure with HTTP 200 and a JSON body carrying an
"Error Message", "Note", or "Information" key, so status codes alone are not
enough -- the payload is always inspected.

The response schema for DIGITAL_CURRENCY_DAILY changed in 2024 (from
"1a. open (CNY)" / "4b. close (USD)" to a plain "1. open"). Both shapes are
parsed, so the client keeps working either way.
"""
from __future__ import annotations

import re
import time
from typing import Any

import pandas as pd
import requests

from quantlab.cache import DataFrameCache
from quantlab.config import Settings, get_settings
from quantlab.errors import BadResponseError, ProviderError, RateLimitError
from quantlab.providers.base import Quote, normalize_ohlcv
from quantlab.ratelimit import RateLimiter

VALID_INTERVALS = ("1min", "5min", "15min", "30min", "60min")

# Column labels arrive as "1. open", "1a. open (CNY)", "4b. close (USD)".
_COLUMN_RE = re.compile(r"^\s*\d+[a-z]?\.\s*(?P<name>[a-z ]+?)(?:\s*\([A-Z]{3}\))?\s*$", re.I)

# Payload keys Alpha Vantage uses to report problems instead of an HTTP error.
_MESSAGE_KEYS = ("Error Message", "Note", "Information")
_RATE_LIMIT_HINTS = ("call frequency", "rate limit", "requests per day", "premium", "thank you for using")


def _clean_column(label: str) -> str | None:
    """'4b. close (USD)' -> 'close'. Returns None for unrecognised labels."""
    match = _COLUMN_RE.match(label)
    if not match:
        return None
    return match.group("name").strip().lower().replace(" ", "_")


class AlphaVantageProvider:
    """Rate-limited, cached Alpha Vantage client returning canonical frames."""

    name = "alphavantage"

    def __init__(
        self,
        settings: Settings | None = None,
        session: requests.Session | None = None,
        limiter: RateLimiter | None = None,
        cache: DataFrameCache | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.settings.ensure_dirs()
        self.session = session or requests.Session()
        self.limiter = limiter or RateLimiter(
            state_path=self.settings.state_dir / "av_quota.json",
            daily_limit=self.settings.av_daily_limit,
            per_minute_limit=self.settings.av_per_minute_limit,
        )
        self.cache = cache or DataFrameCache(self.settings.cache_dir)

    # ------------------------------------------------------------ transport

    def _request(self, params: dict[str, Any]) -> dict:
        """One budgeted HTTP call, with retries on transport errors only."""
        query = dict(params, apikey=self.settings.require_key())
        self.limiter.acquire()

        last_error: Exception | None = None
        for attempt in range(self.settings.max_retries):
            try:
                response = self.session.get(
                    self.settings.av_base_url,
                    params=query,
                    timeout=self.settings.request_timeout,
                )
            except requests.RequestException as exc:
                last_error = exc
                if attempt < self.settings.max_retries - 1:
                    time.sleep(2**attempt)
                    continue
                self.limiter.refund()
                raise ProviderError(f"alphavantage: request failed: {exc}") from exc

            if response.status_code >= 500 and attempt < self.settings.max_retries - 1:
                time.sleep(2**attempt)
                continue
            if response.status_code != 200:
                raise ProviderError(
                    f"alphavantage: HTTP {response.status_code}: {response.text[:200]}"
                )

            try:
                payload = response.json()
            except ValueError as exc:
                raise BadResponseError(
                    f"alphavantage: response was not JSON: {response.text[:200]}"
                ) from exc

            self._raise_for_payload(payload)
            return payload

        raise ProviderError(f"alphavantage: exhausted retries: {last_error}")

    @staticmethod
    def _raise_for_payload(payload: Any) -> None:
        """Translate Alpha Vantage's 200-with-an-error-body into exceptions."""
        if not isinstance(payload, dict):
            raise BadResponseError(f"alphavantage: expected a JSON object, got {type(payload).__name__}")

        for key in _MESSAGE_KEYS:
            message = payload.get(key)
            if not message:
                continue
            text = str(message)
            if any(hint in text.lower() for hint in _RATE_LIMIT_HINTS):
                raise RateLimitError(f"alphavantage: {text}", retry_after=60.0)
            raise ProviderError(f"alphavantage: {text}")

        if not payload:
            raise BadResponseError("alphavantage: empty response body")

    # --------------------------------------------------------------- parsing

    @staticmethod
    def _find_series(payload: dict) -> dict:
        """Locate the time-series block, whose key name varies per endpoint."""
        for key, value in payload.items():
            if key.lower().startswith(("time series", "digital currency")) and isinstance(value, dict):
                return value
        available = ", ".join(payload.keys()) or "<none>"
        raise BadResponseError(f"alphavantage: no time-series block found. Keys: {available}")

    @classmethod
    def _to_frame(cls, payload: dict) -> pd.DataFrame:
        series = cls._find_series(payload)
        if not series:
            raise BadResponseError("alphavantage: time-series block is empty")

        rows: dict[Any, dict[str, Any]] = {}
        for stamp, values in series.items():
            if not isinstance(values, dict):
                continue
            row: dict[str, Any] = {}
            for label, value in values.items():
                column = _clean_column(label)
                # The pre-2024 schema repeats each field per currency
                # ("4a. close (CNY)", "4b. close (USD)"). Both clean to the
                # same name; the market-currency variant is listed second, so
                # keeping the last write lands on the requested market.
                if column in ("open", "high", "low", "close", "volume"):
                    row[column] = value
            if row:
                rows[stamp] = row

        if not rows:
            raise BadResponseError("alphavantage: no parseable OHLCV rows")

        frame = pd.DataFrame.from_dict(rows, orient="index")
        for column in ("open", "high", "low", "close", "volume"):
            if column not in frame.columns:
                frame[column] = float("nan")
        return normalize_ohlcv(frame, source="alphavantage")

    # ---------------------------------------------------------------- public

    def fetch_ohlcv(
        self,
        symbol: str = "BTC",
        market: str = "USD",
        interval: str = "1min",
        limit: int | None = None,
        outputsize: str = "compact",
        use_cache: bool = True,
    ) -> pd.DataFrame:
        """Fetch OHLCV bars.

        ``interval`` accepts the intraday values in ``VALID_INTERVALS`` plus
        ``daily``, ``weekly`` and ``monthly``. ``outputsize='full'`` returns the
        deep history and costs the same single request.
        """
        symbol, market, interval = symbol.upper(), market.upper(), interval.lower()

        if interval in VALID_INTERVALS:
            params = {
                "function": "CRYPTO_INTRADAY",
                "symbol": symbol,
                "market": market,
                "interval": interval,
                "outputsize": outputsize,
            }
            ttl = self.settings.cache_ttl_intraday
        elif interval in ("daily", "weekly", "monthly"):
            params = {
                "function": f"DIGITAL_CURRENCY_{interval.upper()}",
                "symbol": symbol,
                "market": market,
            }
            ttl = self.settings.cache_ttl_daily
        else:
            raise ValueError(
                f"Unsupported interval {interval!r}. "
                f"Use one of {VALID_INTERVALS + ('daily', 'weekly', 'monthly')}."
            )

        cache_key = DataFrameCache.key(**params)
        if use_cache:
            cached = self.cache.get(cache_key, ttl)
            if cached is not None:
                return cached.tail(limit) if limit else cached

        frame = self._to_frame(self._request(params))
        self.cache.put(cache_key, frame, meta={"params": params, "source": self.name})
        return frame.tail(limit) if limit else frame

    def fetch_quote(self, symbol: str = "BTC", market: str = "USD") -> Quote:
        """Realtime exchange rate. Costs one request and is never cached."""
        payload = self._request(
            {
                "function": "CURRENCY_EXCHANGE_RATE",
                "from_currency": symbol.upper(),
                "to_currency": market.upper(),
            }
        )
        block = payload.get("Realtime Currency Exchange Rate")
        if not isinstance(block, dict):
            raise BadResponseError(f"alphavantage: unexpected quote payload keys: {list(payload)}")

        flat = {_clean_column(k) or k.lower(): v for k, v in block.items()}

        def as_float(key: str) -> float | None:
            value = flat.get(key)
            try:
                return float(value)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                return None

        price = as_float("exchange_rate")
        if price is None:
            raise BadResponseError("alphavantage: quote payload had no exchange rate")

        raw_time = flat.get("last_refreshed")
        stamp = pd.to_datetime(raw_time, utc=True, errors="coerce")
        if pd.isna(stamp):
            stamp = pd.Timestamp.now(tz="UTC")

        return Quote(
            symbol=symbol.upper(),
            market=market.upper(),
            price=price,
            timestamp=stamp.to_pydatetime(),
            source=self.name,
            bid=as_float("bid_price"),
            ask=as_float("ask_price"),
        )

    def quota(self) -> dict:
        return self.limiter.snapshot()
