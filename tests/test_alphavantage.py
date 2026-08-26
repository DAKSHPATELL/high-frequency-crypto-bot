"""Alpha Vantage client: parsing, error translation, and caching."""
from __future__ import annotations

import pytest

from quantlab.errors import BadResponseError, ProviderError, RateLimitError
from quantlab.providers.alphavantage import _clean_column
from tests.conftest import FakeResponse, load_fixture


class TestColumnCleaning:
    @pytest.mark.parametrize(
        "label,expected",
        [
            ("1. open", "open"),
            ("4. close", "close"),
            ("5. volume", "volume"),
            ("1a. open (CNY)", "open"),
            ("4b. close (USD)", "close"),
            ("2. high", "high"),
            ("5. Exchange Rate", "exchange_rate"),
            ("6. Last Refreshed", "last_refreshed"),
        ],
    )
    def test_strips_index_and_currency(self, label, expected):
        assert _clean_column(label) == expected

    def test_unrecognised_label_returns_none(self):
        assert _clean_column("market cap") is None


class TestIntradayParsing:
    def test_returns_canonical_frame(self, make_provider):
        provider = make_provider([load_fixture("crypto_intraday.json")])
        frame = provider.fetch_ohlcv("BTC", "USD", "1min")

        assert list(frame.columns) == ["open", "high", "low", "close", "volume"]
        assert len(frame) == 5
        assert str(frame.index.tz) == "UTC"
        assert frame.index.is_monotonic_increasing
        assert frame["close"].iloc[-1] == pytest.approx(64275.30)
        assert frame.dtypes.eq("float64").all()

    def test_sends_expected_query(self, make_provider):
        provider = make_provider([load_fixture("crypto_intraday.json")])
        provider.fetch_ohlcv("eth", "eur", "5min")

        params = provider.session.calls[0]["params"]
        assert params["function"] == "CRYPTO_INTRADAY"
        assert params["symbol"] == "ETH"
        assert params["market"] == "EUR"
        assert params["interval"] == "5min"
        assert params["apikey"] == "TEST_KEY_NOT_REAL"

    def test_limit_keeps_the_most_recent_bars(self, make_provider):
        provider = make_provider([load_fixture("crypto_intraday.json")])
        frame = provider.fetch_ohlcv("BTC", limit=2)
        assert len(frame) == 2
        assert frame["close"].iloc[-1] == pytest.approx(64275.30)

    def test_rejects_unknown_interval(self, make_provider):
        provider = make_provider([])
        with pytest.raises(ValueError, match="Unsupported interval"):
            provider.fetch_ohlcv("BTC", interval="7min")


class TestLegacyDailySchema:
    def test_picks_the_market_currency_not_cny(self, make_provider):
        """The pre-2024 schema lists CNY then USD; USD is the requested market."""
        provider = make_provider([load_fixture("digital_currency_daily_legacy.json")])
        frame = provider.fetch_ohlcv("BTC", "USD", "daily")

        assert len(frame) == 3
        assert frame["close"].iloc[-1] == pytest.approx(64275.30)
        assert frame["open"].iloc[-1] == pytest.approx(64100.00)
        # A CNY value leaking through would be an order of magnitude larger.
        assert frame["close"].max() < 100_000

    def test_uses_the_daily_function(self, make_provider):
        provider = make_provider([load_fixture("digital_currency_daily_legacy.json")])
        provider.fetch_ohlcv("BTC", "USD", "daily")
        assert provider.session.calls[0]["params"]["function"] == "DIGITAL_CURRENCY_DAILY"


class TestQuote:
    def test_parses_price_and_spread(self, make_provider):
        provider = make_provider([load_fixture("exchange_rate.json")])
        quote = provider.fetch_quote("BTC", "USD")

        assert quote.price == pytest.approx(64275.30)
        assert quote.bid == pytest.approx(64274.10)
        assert quote.ask == pytest.approx(64276.50)
        assert quote.spread == pytest.approx(2.40, abs=1e-6)
        assert quote.source == "alphavantage"
        assert quote.timestamp.tzinfo is not None


class TestErrorTranslation:
    def test_error_message_becomes_provider_error(self, make_provider):
        provider = make_provider([{"Error Message": "Invalid API call."}])
        with pytest.raises(ProviderError, match="Invalid API call"):
            provider.fetch_ohlcv("NOPE")

    def test_note_about_call_frequency_becomes_rate_limit(self, make_provider):
        provider = make_provider(
            [{"Note": "Thank you for using Alpha Vantage! Our standard API call frequency is 5 calls per minute."}]
        )
        with pytest.raises(RateLimitError):
            provider.fetch_ohlcv("BTC")

    def test_information_about_daily_cap_becomes_rate_limit(self, make_provider):
        provider = make_provider(
            [{"Information": "We have detected your API key and our standard API rate limit is 25 requests per day."}]
        )
        with pytest.raises(RateLimitError):
            provider.fetch_ohlcv("BTC")

    def test_empty_body_is_a_bad_response(self, make_provider):
        provider = make_provider([{}])
        with pytest.raises(BadResponseError, match="empty response"):
            provider.fetch_ohlcv("BTC")

    def test_missing_series_block_is_a_bad_response(self, make_provider):
        provider = make_provider([{"Meta Data": {"1. Information": "nope"}}])
        with pytest.raises(BadResponseError, match="no time-series block"):
            provider.fetch_ohlcv("BTC")

    def test_non_json_body_is_a_bad_response(self, make_provider):
        provider = make_provider([FakeResponse("<html>rate limited</html>")])
        with pytest.raises(BadResponseError, match="not JSON"):
            provider.fetch_ohlcv("BTC")

    def test_http_error_is_reported(self, make_provider):
        provider = make_provider([FakeResponse({"x": 1}, status_code=403)])
        with pytest.raises(ProviderError, match="HTTP 403"):
            provider.fetch_ohlcv("BTC")


class TestCaching:
    def test_second_call_is_served_from_disk(self, make_provider):
        provider = make_provider([load_fixture("crypto_intraday.json")])
        first = provider.fetch_ohlcv("BTC", "USD", "1min")
        second = provider.fetch_ohlcv("BTC", "USD", "1min")

        # One queued response; a second HTTP call would raise.
        assert len(provider.session.calls) == 1
        assert first["close"].iloc[-1] == pytest.approx(second["close"].iloc[-1])
        assert len(first) == len(second)

    def test_expired_cache_refetches(self, make_provider, settings):
        provider = make_provider([load_fixture("crypto_intraday.json")] * 2)
        provider.settings = settings.__class__(**{**settings.__dict__, "cache_ttl_intraday": -1})
        provider.fetch_ohlcv("BTC", "USD", "1min")
        provider.fetch_ohlcv("BTC", "USD", "1min")
        assert len(provider.session.calls) == 2

    def test_use_cache_false_always_hits_the_network(self, make_provider):
        provider = make_provider([load_fixture("crypto_intraday.json")] * 2)
        provider.fetch_ohlcv("BTC", use_cache=False)
        provider.fetch_ohlcv("BTC", use_cache=False)
        assert len(provider.session.calls) == 2

    def test_cache_key_excludes_the_api_key(self):
        from quantlab.cache import DataFrameCache

        a = DataFrameCache.key(function="X", symbol="BTC", apikey="secret-one")
        b = DataFrameCache.key(function="X", symbol="BTC", apikey="secret-two")
        assert a == b
