"""The synthetic provider: determinism and OHLC sanity."""
from __future__ import annotations

import numpy as np
import pytest

from quantlab.providers import SampleProvider, get_provider


@pytest.fixture
def provider() -> SampleProvider:
    return SampleProvider()


class TestShape:
    def test_returns_the_canonical_contract(self, provider):
        frame = provider.fetch_ohlcv("BTC", "USD", "daily", limit=300)
        assert list(frame.columns) == ["open", "high", "low", "close", "volume"]
        assert len(frame) == 300
        assert str(frame.index.tz) == "UTC"
        assert frame.index.is_monotonic_increasing
        assert frame.notna().all().all()

    @pytest.mark.parametrize("interval", ["1min", "5min", "60min", "daily", "weekly"])
    def test_every_supported_interval(self, provider, interval):
        assert len(provider.fetch_ohlcv("ETH", "USD", interval, limit=120)) == 120

    def test_rejects_an_unknown_interval(self, provider):
        with pytest.raises(ValueError, match="Unsupported interval"):
            provider.fetch_ohlcv("BTC", "USD", "3min")


class TestInvariants:
    def test_high_is_the_highest_and_low_the_lowest(self, provider):
        f = provider.fetch_ohlcv("BTC", "USD", "daily", limit=500)
        assert (f["high"] >= f["low"]).all()
        assert (f["high"] >= f[["open", "close"]].max(axis=1)).all()
        assert (f["low"] <= f[["open", "close"]].min(axis=1)).all()

    def test_prices_and_volume_stay_positive(self, provider):
        f = provider.fetch_ohlcv("BTC", "USD", "daily", limit=500)
        assert (f[["open", "high", "low", "close"]] > 0).all().all()
        assert (f["volume"] > 0).all()

    def test_volatility_lands_in_a_plausible_crypto_range(self, provider):
        """Guards the generator against drifting into a silly regime."""
        for symbol in ("BTC", "ETH", "SOL"):
            f = provider.fetch_ohlcv(symbol, "USD", "daily", limit=730)
            annualised = float(np.log(f["close"] / f["close"].shift(1)).std() * np.sqrt(365))
            assert 0.15 < annualised < 1.2, f"{symbol}: {annualised:.2f} annualised vol"

    def test_two_years_does_not_compound_into_an_absurd_multiple(self, provider):
        for symbol in ("BTC", "ETH", "SOL", "XRP"):
            f = provider.fetch_ohlcv(symbol, "USD", "daily", limit=730)
            multiple = float(f["close"].iloc[-1] / f["close"].iloc[0])
            assert 0.1 < multiple < 12, f"{symbol} moved {multiple:.1f}x"


class TestDeterminism:
    def test_same_request_gives_the_same_series(self):
        a = SampleProvider().fetch_ohlcv("BTC", "USD", "daily", limit=200)
        b = SampleProvider().fetch_ohlcv("BTC", "USD", "daily", limit=200)
        assert np.allclose(a["close"].to_numpy(), b["close"].to_numpy())

    def test_different_symbols_give_different_series(self):
        a = SampleProvider().fetch_ohlcv("BTC", "USD", "daily", limit=200)
        b = SampleProvider().fetch_ohlcv("ETH", "USD", "daily", limit=200)
        assert not np.allclose(a["close"].to_numpy(), b["close"].to_numpy())

    def test_explicit_seed_overrides_the_request_hash(self):
        """A fixed seed fixes the *return path*; the price level still comes
        from the symbol's anchor, so the two series are proportional."""
        a = SampleProvider(seed=7).fetch_ohlcv("BTC", "USD", "daily", limit=100)
        b = SampleProvider(seed=7).fetch_ohlcv("ETH", "EUR", "daily", limit=100)

        norm_a = a["close"].to_numpy() / a["close"].to_numpy()[0]
        norm_b = b["close"].to_numpy() / b["close"].to_numpy()[0]
        assert np.allclose(norm_a, norm_b)
        # ...and the anchors really are different, or the check above is vacuous.
        assert not np.isclose(a["close"].iloc[0], b["close"].iloc[0])


def test_quote_is_labelled_as_sample():
    """The 'sample' label is what stops synthetic data being mistaken for real."""
    quote = SampleProvider().fetch_quote("BTC", "USD")
    assert quote.source == "sample"
    assert quote.price > 0
    assert quote.bid < quote.price < quote.ask


def test_registered_in_the_factory():
    assert isinstance(get_provider("sample"), SampleProvider)
