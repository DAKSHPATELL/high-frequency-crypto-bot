"""Provider interface and the canonical OHLCV contract.

Every provider returns the *same* frame shape so strategies and the backtester
never learn where the data came from:

    index   : tz-aware UTC DatetimeIndex, ascending, unique, named "timestamp"
    columns : open, high, low, close, volume  (float64)
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol, runtime_checkable

import pandas as pd

from quantlab.errors import BadResponseError

OHLCV_COLUMNS = ["open", "high", "low", "close", "volume"]


@dataclass(frozen=True)
class Quote:
    """A point-in-time price observation."""

    symbol: str
    market: str
    price: float
    timestamp: datetime
    source: str
    bid: float | None = None
    ask: float | None = None

    @property
    def spread(self) -> float | None:
        if self.bid is None or self.ask is None:
            return None
        return self.ask - self.bid


@runtime_checkable
class MarketDataProvider(Protocol):
    """Minimum surface a data source must implement."""

    name: str

    def fetch_ohlcv(
        self, symbol: str, market: str = "USD", interval: str = "1min", limit: int | None = None
    ) -> pd.DataFrame: ...

    def fetch_quote(self, symbol: str, market: str = "USD") -> Quote: ...


def normalize_ohlcv(frame: pd.DataFrame, source: str = "unknown") -> pd.DataFrame:
    """Coerce a raw frame into the canonical contract.

    Sorts, de-duplicates on timestamp (keeping the last observation), casts to
    float, and drops rows with no close. Raises if a required column is absent.
    """
    missing = [c for c in OHLCV_COLUMNS if c not in frame.columns]
    if missing:
        raise BadResponseError(f"{source}: OHLCV frame is missing columns {missing}")

    out = frame.loc[:, OHLCV_COLUMNS].copy()

    if not isinstance(out.index, pd.DatetimeIndex):
        out.index = pd.to_datetime(out.index, utc=True, errors="coerce")
    if out.index.tz is None:
        out.index = out.index.tz_localize("UTC")
    else:
        out.index = out.index.tz_convert("UTC")

    out = out[out.index.notna()]
    out.index.name = "timestamp"

    for column in OHLCV_COLUMNS:
        out[column] = pd.to_numeric(out[column], errors="coerce")

    out = out.dropna(subset=["close"])
    out = out[~out.index.duplicated(keep="last")].sort_index()

    if out.empty:
        raise BadResponseError(f"{source}: no usable rows after normalization")
    return out
