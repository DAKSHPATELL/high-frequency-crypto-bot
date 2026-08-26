"""Strategy behaviour and the causality contract they must all honour."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantlab.errors import InsufficientDataError
from quantlab.strategies import REGISTRY, build_strategy


def frame_from_closes(closes: list[float]) -> pd.DataFrame:
    series = pd.Series(closes, dtype=float)
    index = pd.date_range("2025-01-01", periods=len(closes), freq="D", tz="UTC")
    return pd.DataFrame(
        {
            "open": series.values, "high": series.values * 1.005,
            "low": series.values * 0.995, "close": series.values,
            "volume": 100.0,
        },
        index=index,
    )


class TestContract:
    @pytest.mark.parametrize("name", sorted(REGISTRY))
    def test_weights_are_bounded_and_aligned(self, name, trending_frame):
        weights = build_strategy(name)(trending_frame)
        assert len(weights) == len(trending_frame)
        assert weights.index.equals(trending_frame.index)
        assert weights.between(-1.0, 1.0).all()
        assert weights.notna().all()

    @pytest.mark.parametrize("name", sorted(REGISTRY))
    def test_signals_are_causal(self, name, trending_frame):
        """Adding future bars must not rewrite an earlier signal."""
        cutoff = 300
        full = build_strategy(name)(trending_frame).iloc[:cutoff]
        partial = build_strategy(name)(trending_frame.iloc[:cutoff])
        pd.testing.assert_series_equal(full, partial, check_names=False)

    @pytest.mark.parametrize("name", sorted(REGISTRY))
    def test_flat_during_warmup(self, name, trending_frame):
        strategy = build_strategy(name)
        assert (strategy(trending_frame).iloc[: strategy.warmup - 1] == 0.0).all()

    @pytest.mark.parametrize("name", sorted(REGISTRY))
    def test_too_little_data_raises(self, name):
        strategy = build_strategy(name)
        tiny = frame_from_closes([100.0] * max(2, strategy.warmup - 1))
        with pytest.raises(InsufficientDataError):
            strategy(tiny)

    @pytest.mark.parametrize("name", sorted(REGISTRY))
    def test_long_only_by_default(self, name, trending_frame):
        assert (build_strategy(name)(trending_frame) >= 0).all()


class TestEmaCross:
    def test_goes_long_in_a_sustained_uptrend(self):
        weights = build_strategy("ema_cross", fast=3, slow=8)(
            frame_from_closes(list(np.linspace(100, 200, 60)))
        )
        assert weights.iloc[-1] == pytest.approx(1.0)

    def test_stays_flat_in_a_sustained_downtrend(self):
        weights = build_strategy("ema_cross", fast=3, slow=8)(
            frame_from_closes(list(np.linspace(200, 100, 60)))
        )
        assert weights.iloc[-1] == pytest.approx(0.0)

    def test_shorts_the_downtrend_when_enabled(self):
        weights = build_strategy("ema_cross", fast=3, slow=8, allow_short=True)(
            frame_from_closes(list(np.linspace(200, 100, 60)))
        )
        assert weights.iloc[-1] == pytest.approx(-1.0)

    def test_rejects_inverted_windows(self):
        with pytest.raises(ValueError, match="must be shorter"):
            build_strategy("ema_cross", fast=30, slow=10)

    def test_vol_targeting_shrinks_the_weight(self, trending_frame):
        plain = build_strategy("ema_cross", fast=5, slow=15)(trending_frame)
        scaled = build_strategy("ema_cross", fast=5, slow=15, vol_target=0.005)(trending_frame)
        assert scaled.abs().max() <= plain.abs().max() + 1e-12
        assert scaled.abs().sum() < plain.abs().sum()


class TestRsiReversion:
    def test_holds_the_position_until_the_exit_level(self):
        """Entry at RSI<30 must persist past the bars where RSI<30 is true."""
        closes = list(np.linspace(200, 120, 40)) + list(np.linspace(120, 190, 40))
        weights = build_strategy(
            "rsi_reversion", period=5, oversold=35, exit_level=55, trend_filter=None
        )(frame_from_closes(closes))

        holding = weights[weights > 0]
        assert len(holding) > 1, "a one-bar-only position means state is not carried"

    def test_trend_filter_blocks_longs_in_a_downtrend(self):
        closes = list(np.linspace(300, 100, 260))
        with_filter = build_strategy("rsi_reversion", period=14, trend_filter=200)(
            frame_from_closes(closes)
        )
        assert (with_filter == 0.0).all()


class TestDonchianBreakout:
    def test_enters_on_a_new_high(self):
        closes = [100.0] * 25 + [130.0]
        weights = build_strategy("donchian_breakout", entry_window=20, exit_window=10)(
            frame_from_closes(closes)
        )
        assert weights.iloc[-1] == pytest.approx(1.0)

    def test_no_entry_without_a_breakout(self):
        weights = build_strategy("donchian_breakout", entry_window=20, exit_window=10)(
            frame_from_closes([100.0] * 40)
        )
        assert (weights == 0.0).all()

    def test_rejects_an_exit_window_longer_than_entry(self):
        with pytest.raises(ValueError, match="should not exceed"):
            build_strategy("donchian_breakout", entry_window=10, exit_window=20)


def test_unknown_strategy_name_is_helpful():
    with pytest.raises(ValueError, match="Unknown strategy"):
        build_strategy("moon_phase")
