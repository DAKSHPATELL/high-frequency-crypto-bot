"""Kraken REST client: pair mapping, parsing, and error translation."""
from __future__ import annotations

import pytest

from quantlab.errors import BadResponseError, ProviderError
from quantlab.providers import KrakenProvider, get_provider
from tests.conftest import FakeResponse, FakeSession

OHLC_OK = {
    "error": [],
    "result": {
        "XXBTZUSD": [
            [1756166400, "64100.0", "64900.0", "63500.0", "64275.3", "64200.0", "38211.4", 9120],
            [1756252800, "64275.3", "65120.0", "64010.0", "64980.1", "64700.0", "29105.2", 8410],
            [1756339200, "64980.1", "65400.0", "64300.0", "64510.7", "64850.0", "31022.8", 7733],
        ],
        "last": 1756339200,
    },
}

TICKER_OK = {
    "error": [],
    "result": {
        "XXBTZUSD": {
            "a": ["64520.10", "1", "1.000"],
            "b": ["64518.40", "2", "2.000"],
            "c": ["64519.20", "0.015"],
            "v": ["1200.5", "3100.9"],
        }
    },
}


def make(responses) -> KrakenProvider:
    return KrakenProvider(session=FakeSession(responses))


class TestPairMapping:
    @pytest.mark.parametrize(
        "symbol,market,expected",
        [("BTC", "USD", "XBTUSD"), ("btc", "usd", "XBTUSD"),
         ("ETH", "EUR", "ETHEUR"), ("DOGE", "USD", "XDGUSD"), ("SOL", "USD", "SOLUSD")],
    )
    def test_maps_common_names_to_kraken_tickers(self, symbol, market, expected):
        assert KrakenProvider.pair(symbol, market) == expected


class TestOhlc:
    def test_parses_candles_into_the_canonical_contract(self):
        frame = make([OHLC_OK]).fetch_ohlcv("BTC", "USD", "daily")
        assert list(frame.columns) == ["open", "high", "low", "close", "volume"]
        assert len(frame) == 3
        assert str(frame.index.tz) == "UTC"
        assert frame["close"].iloc[0] == pytest.approx(64275.3)
        assert frame["close"].iloc[-1] == pytest.approx(64510.7)

    def test_drops_the_vwap_and_count_columns(self):
        frame = make([OHLC_OK]).fetch_ohlcv("BTC", "USD", "daily")
        assert "vwap" not in frame.columns and "count" not in frame.columns

    def test_sends_the_interval_in_minutes(self):
        provider = make([OHLC_OK])
        provider.fetch_ohlcv("BTC", "USD", "60min")
        assert provider.session.calls[0]["params"] == {"pair": "XBTUSD", "interval": 60}

    def test_finds_candles_under_krakens_own_pair_name(self):
        """Kraken answers 'XBTUSD' with a key of 'XXBTZUSD'."""
        frame = make([OHLC_OK]).fetch_ohlcv("BTC", "USD", "daily")
        assert len(frame) == 3

    def test_limit_keeps_the_most_recent_bars(self):
        frame = make([OHLC_OK]).fetch_ohlcv("BTC", "USD", "daily", limit=2)
        assert len(frame) == 2
        assert frame["close"].iloc[-1] == pytest.approx(64510.7)

    def test_rejects_an_interval_kraken_does_not_offer(self):
        with pytest.raises(ValueError, match="Unsupported interval"):
            make([]).fetch_ohlcv("BTC", "USD", "3min")


class TestQuote:
    def test_reads_last_bid_and_ask(self):
        quote = make([TICKER_OK]).fetch_quote("BTC", "USD")
        assert quote.price == pytest.approx(64519.20)
        assert quote.bid == pytest.approx(64518.40)
        assert quote.ask == pytest.approx(64520.10)
        assert quote.source == "kraken"


class TestErrors:
    def test_error_array_becomes_a_provider_error(self):
        provider = make([{"error": ["EGeneral:Invalid arguments"], "result": {}}])
        with pytest.raises(ProviderError, match="Invalid arguments"):
            provider.fetch_ohlcv("BTC", "USD", "daily")

    def test_unknown_pair_explains_the_xbt_naming(self):
        provider = make([{"error": ["EQuery:Unknown asset pair"], "result": {}}])
        with pytest.raises(ProviderError, match="XBT for Bitcoin"):
            provider.fetch_ohlcv("NOPE", "USD", "daily")

    def test_http_error_is_reported(self):
        provider = make([FakeResponse({"x": 1}, status_code=520)])
        with pytest.raises(ProviderError, match="HTTP 520"):
            provider.fetch_ohlcv("BTC", "USD", "daily")

    def test_non_json_body_is_a_bad_response(self):
        provider = make([FakeResponse("<html>maintenance</html>")])
        with pytest.raises(BadResponseError, match="not JSON"):
            provider.fetch_ohlcv("BTC", "USD", "daily")

    def test_empty_candle_list_is_a_bad_response(self):
        provider = make([{"error": [], "result": {"XXBTZUSD": [], "last": 0}}])
        with pytest.raises(BadResponseError, match="no candles"):
            provider.fetch_ohlcv("BTC", "USD", "daily")


def test_registered_in_the_factory():
    assert isinstance(get_provider("kraken"), KrakenProvider)
