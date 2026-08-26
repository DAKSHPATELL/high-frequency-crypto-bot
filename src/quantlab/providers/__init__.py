"""Market data providers."""
from quantlab.providers.alphavantage import AlphaVantageProvider
from quantlab.providers.base import OHLCV_COLUMNS, MarketDataProvider, Quote, normalize_ohlcv
from quantlab.providers.ccxt_feed import CCXTProvider
from quantlab.providers.kraken import KrakenProvider
from quantlab.providers.sample import SampleProvider

__all__ = [
    "AlphaVantageProvider",
    "CCXTProvider",
    "KrakenProvider",
    "SampleProvider",
    "MarketDataProvider",
    "Quote",
    "OHLCV_COLUMNS",
    "normalize_ohlcv",
    "get_provider",
]


def get_provider(name: str = "alphavantage", **kwargs):
    """Build a provider by name.

    'alphavantage' | 'kraken' | 'ccxt[:exchange]' | 'sample'
    """
    key = name.lower().strip()
    if key in ("av", "alphavantage", "alpha_vantage"):
        return AlphaVantageProvider(**kwargs)
    if key.startswith("ccxt"):
        _, _, exchange = key.partition(":")
        return CCXTProvider(exchange_id=exchange or "binance", **kwargs)
    if key == "kraken":
        return KrakenProvider(**kwargs)
    if key == "sample":
        return SampleProvider(**kwargs)
    raise ValueError(
        f"Unknown provider {name!r}. "
        f"Use 'alphavantage', 'kraken', 'ccxt[:exchange]' or 'sample'."
    )
