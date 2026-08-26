"""Indicator correctness, with a hard causality check on every one."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantlab import indicators as ind


@pytest.fixture
def prices() -> pd.Series:
    rng = np.random.default_rng(7)
    index = pd.date_range("2025-01-01", periods=200, freq="D", tz="UTC")
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.02, 200))), index=index)


class TestMovingAverages:
    def test_sma_matches_the_definition(self, prices):
        assert ind.sma(prices, 5).iloc[9] == pytest.approx(prices.iloc[5:10].mean())

    def test_sma_warms_up_as_nan(self, prices):
        result = ind.sma(prices, 10)
        assert result.iloc[:9].isna().all()
        assert result.iloc[9:].notna().all()

    def test_ema_of_a_constant_is_that_constant(self):
        flat = pd.Series([50.0] * 60)
        assert ind.ema(flat, 10).dropna().eq(50.0).all()


class TestRsi:
    def test_stays_in_range(self, prices):
        values = ind.rsi(prices, 14).dropna()
        assert values.between(0, 100).all()

    def test_monotonic_rise_is_maximally_overbought(self):
        rising = pd.Series(np.arange(1, 80, dtype=float))
        assert ind.rsi(rising, 14).dropna().iloc[-1] == pytest.approx(100.0)

    def test_monotonic_fall_is_maximally_oversold(self):
        falling = pd.Series(np.arange(80, 1, -1, dtype=float))
        assert ind.rsi(falling, 14).dropna().iloc[-1] == pytest.approx(0.0, abs=1e-9)


class TestMacd:
    def test_histogram_is_the_difference(self, prices):
        frame = ind.macd(prices)
        computed = (frame["macd"] - frame["signal"]).dropna()
        pd.testing.assert_series_equal(
            frame["histogram"].dropna(), computed, check_names=False
        )


class TestAtrAndChannels:
    def test_atr_is_never_negative(self, prices):
        high, low = prices * 1.01, prices * 0.99
        assert (ind.atr(high, low, prices, 14).dropna() >= 0).all()

    def test_donchian_excludes_the_current_bar(self):
        """A new high must not be inside the channel it is breaking out of."""
        high = pd.Series([10.0] * 20 + [99.0])
        low = pd.Series([5.0] * 21)
        channel = ind.donchian(high, low, 20)
        # The last bar's own 99.0 must not have raised the upper band.
        assert channel["upper"].iloc[-1] == pytest.approx(10.0)

    def test_bollinger_bands_bracket_the_middle(self, prices):
        bands = ind.bollinger(prices, 20).dropna()
        assert (bands["upper"] >= bands["middle"]).all()
        assert (bands["lower"] <= bands["middle"]).all()


class TestCausality:
    """No indicator may change a past value when a future bar appears.

    This is the property that makes the backtester's results meaningful; if it
    fails, every performance number in the project is fiction.
    """

    @pytest.mark.parametrize(
        "fn",
        [
            lambda f: ind.sma(f["close"], 10),
            lambda f: ind.ema(f["close"], 12),
            lambda f: ind.rsi(f["close"], 14),
            lambda f: ind.macd(f["close"])["macd"],
            lambda f: ind.atr(f["high"], f["low"], f["close"], 14),
            lambda f: ind.donchian(f["high"], f["low"], 20)["upper"],
            lambda f: ind.zscore(f["close"], 20),
            lambda f: ind.realized_volatility(f["close"], 20),
        ],
    )
    def test_truncating_the_future_leaves_the_past_identical(self, trending_frame, fn):
        cutoff = 250
        full = fn(trending_frame).iloc[:cutoff]
        partial = fn(trending_frame.iloc[:cutoff])
        pd.testing.assert_series_equal(full, partial, check_names=False)


def test_add_default_indicators_attaches_expected_columns(trending_frame):
    out = ind.add_default_indicators(trending_frame)
    for column in ["ema_fast", "ema_slow", "rsi_14", "macd", "macd_signal", "atr_14", "vol_20"]:
        assert column in out.columns
    assert len(out) == len(trending_frame)
